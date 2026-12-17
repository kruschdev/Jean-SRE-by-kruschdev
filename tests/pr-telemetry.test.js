import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { openReviewStateDb, SECRET_ADDITION_RE } from '../src/pr-reviewer.js';
import {
    parseProjectMap,
    recordPrReviewMemory,
    formatRepoLessonsForPrompt,
} from '../src/pr-memory.js';
import {
    modelSlugForSymwal,
    recordSymwalPrGuardrail,
    readSymwalPrGuardrails,
} from '../src/pr-symwal.js';
import {
    parseHumanFeedbackDirective,
    recordReviewTelemetry,
    recordFixerTelemetry,
    pollPrFeedbackAndOutcomes,
    buildCalibrationReport,
    exportLocalTrainingDatasets,
    runDailyPrTrainingExport,
} from '../src/pr-telemetry.js';

function jsonResponse(status, body) {
    const raw = typeof body === 'string' ? body : JSON.stringify(body);
    return {
        status,
        ok: status >= 200 && status < 300,
        headers: { get: () => 'application/json' },
        async text() {
            return raw;
        },
        async json() {
            return JSON.parse(raw);
        },
    };
}

test('pr-symwal normalizes model slugs, filters out sweep-only rules, prioritizes repo scope, and rejects secrets', (t) => {
    const storeDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-symwal-test-'));
    t.after(() => fs.rmSync(storeDir, { recursive: true, force: true }));

    assert.equal(modelSlugForSymwal('qwen4-35b-a3b:arete-wave82'), 'qwen4-35b-a3b_arete-wave82');
    assert.equal(modelSlugForSymwal('../escape'), null);

    // Record a sweep-only category that must NOT leak into PR prompt injection
    const sweepRes = recordSymwalPrGuardrail({
        modelId: 'qwen4-35b-a3b:arete-wave82',
        patternKey: 'sweep_only_rule',
        category: 'phase_budget',
        ruleText: 'Do not repeat sweep tool calls.',
        wsScope: '*',
        storeDir,
        secretRe: SECRET_ADDITION_RE,
    });
    assert.equal(sweepRes.ok, true);

    // Secret text rejected
    const fakeSecret = ['ghp_', 'B'.repeat(28)].join('');
    const secretRes = recordSymwalPrGuardrail({
        modelId: 'qwen4-35b-a3b:arete-wave82',
        repo: 'Acme/Platform',
        patternKey: 'bad_secret',
        category: 'pr_false_positive',
        ruleText: `Token ${fakeSecret}`,
        storeDir,
        secretRe: SECRET_ADDITION_RE,
    });
    assert.equal(secretRes.ok, false);

    // Record global + repo-scoped PR guardrails
    recordSymwalPrGuardrail({
        modelId: 'qwen4-35b-a3b:arete-wave82',
        patternKey: 'global_pr_rule',
        category: 'pr_review_guard',
        ruleText: 'Always check callers before assuming missing validation.',
        wsScope: '*',
        storeDir,
        secretRe: SECRET_ADDITION_RE,
    });
    recordSymwalPrGuardrail({
        modelId: 'qwen4-35b-a3b:arete-wave82',
        repo: 'Acme/Platform',
        patternKey: 'repo_fp_rule',
        category: 'pr_false_positive',
        ruleText: 'Middleware enforceAuth validates tokens before routes.',
        storeDir,
        secretRe: SECRET_ADDITION_RE,
    });

    const formatted = readSymwalPrGuardrails({
        modelId: 'qwen4-35b-a3b:arete-wave82',
        repo: 'Acme/Platform',
        storeDir,
    });
    assert.match(formatted, /Model Procedural Guardrails \(SymWAL\)/);
    assert.match(formatted, /Middleware enforceAuth/);
    assert.match(formatted, /Always check callers/);
    assert.doesNotMatch(formatted, /Do not repeat sweep tool calls/);
    assert.ok(formatted.indexOf('Middleware enforceAuth') < formatted.indexOf('Always check callers'));
});

test('parseHumanFeedbackDirective parses @jean fp and @jean tp directives', () => {
    assert.deepEqual(parseHumanFeedbackDirective('@jean fp: Already guarded by caller'), {
        label: 'false_positive',
        reason: 'Already guarded by caller',
    });
    assert.deepEqual(parseHumanFeedbackDirective('Looks safe — @jean false-positive'), {
        label: 'false_positive',
        reason: '',
    });
    assert.deepEqual(parseHumanFeedbackDirective('@jean tp: real null deref'), {
        label: 'true_positive',
        reason: 'real null deref',
    });
    assert.equal(parseHumanFeedbackDirective('Regular discussion comment'), null);
});

test('recordReviewTelemetry stores auto-labeled FP pairs, pending confirmed rows with probs, and skips secrets', () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const fakeSecret = ['ghp_', 'C'.repeat(28)].join('');
        const res = recordReviewTelemetry({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 41,
            headSha: '1111111111111111111111111111111111111111',
            primaryPrompt: 'Review this change',
            candidates: [
                {
                    kind: 'primary_dismissed',
                    file: 'src/a.js',
                    line: 10,
                    rule: 'NULL-GUARD',
                    additionText: 'return foo(x);',
                    windowPrompt: 'File src/a.js\n+10 return foo(x);',
                    finding: { severity: 'WARNING', file: 'src/a.js', line: 10, rule: 'NULL-GUARD', description: 'Bad', reason: 'Caller guards x' },
                    refereeVerdict: 'dismissed',
                    probs: { confirmed: 0.12, dismissed: 0.85, failure: 0.15, guards: 0.8 },
                },
                {
                    kind: 'primary_arithmetic_contradiction',
                    file: 'src/b.js',
                    line: 20,
                    rule: 'BOUNDS',
                    additionText: 'const w = Math.max(4, n);',
                    windowPrompt: 'File src/b.js\n+20 const w = Math.max(4, n);',
                    finding: { severity: 'ADVISORY', file: 'src/b.js', line: 20, rule: 'BOUNDS', description: 'Underflow', reason: 'Arithmetic contradiction' },
                    refereeVerdict: 'confirmed',
                    probs: { confirmed: 0.72, dismissed: 0.2, failure: 0.7, guards: 0.15 },
                },
                {
                    kind: 'primary_confirmed',
                    file: 'src/c.js',
                    line: 30,
                    rule: 'SQL-INJECT',
                    additionText: 'db.query(raw);',
                    windowPrompt: 'File src/c.js\n+30 db.query(raw);',
                    finding: { severity: 'CRITICAL', file: 'src/c.js', line: 30, rule: 'SQL-INJECT', description: 'Unsanitized query' },
                    refereeVerdict: 'confirmed',
                    probs: { confirmed: 0.96, dismissed: 0.02, failure: 0.91, guards: 0.01 },
                },
                {
                    kind: 'primary_confirmed',
                    file: 'src/secret.js',
                    line: 5,
                    rule: 'LEAK',
                    additionText: `const t = "${fakeSecret}";`,
                    windowPrompt: `const t = "${fakeSecret}";`,
                    finding: { severity: 'CRITICAL', file: 'src/secret.js', line: 5, rule: 'LEAK', description: 'Secret' },
                    refereeVerdict: 'confirmed',
                    probs: { confirmed: 0.99, dismissed: 0.01, failure: 0.99, guards: 0.01 },
                },
            ],
            secretRe: SECRET_ADDITION_RE,
        });

        assert.equal(res.recorded, 3);
        assert.equal(res.autoLabeledFp, 2);
        assert.equal(res.pending, 1);

        // Idempotent duplicate call
        const dup = recordReviewTelemetry({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 41,
            headSha: '1111111111111111111111111111111111111111',
            primaryPrompt: 'Review this change',
            candidates: [
                {
                    kind: 'primary_confirmed',
                    file: 'src/c.js',
                    line: 30,
                    rule: 'SQL-INJECT',
                    additionText: 'db.query(raw);',
                    windowPrompt: 'File src/c.js',
                    finding: { severity: 'CRITICAL', file: 'src/c.js', line: 30, rule: 'SQL-INJECT', description: 'Unsanitized query' },
                },
            ],
            secretRe: SECRET_ADDITION_RE,
        });
        assert.equal(dup.recorded, 0);
    } finally {
        stateDb.close();
    }
});

test('pollPrFeedbackAndOutcomes guards against untrusted authors, applies @jean fp, reactions, and merge outcomes', async (t) => {
    const stateDb = openReviewStateDb(':memory:');
    const storeDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-symwal-poll-'));
    t.after(() => {
        stateDb.close();
        fs.rmSync(storeDir, { recursive: true, force: true });
    });

    const invalidated = [];
    const contextEngine = {
        async addMemory(args) {
            return { id: args.content.includes('routes.js') ? 201 : 202 };
        },
        async invalidateMemory(args) {
            invalidated.push(args);
            return { ok: true };
        },
    };
    const projectMap = parseProjectMap('Acme/Platform=acme-platform');

    // Seed PR #50 (human @jean fp + reaction) and PR #51 (merged unchanged vs merged changed)
    await recordPrReviewMemory({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 50,
        headSha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        audit: {
            verdict: 'CHANGES_REQUESTED',
            findings: [
                { severity: 'WARNING', file: 'src/routes.js', line: 12, rule: 'AUTH-BYPASS', description: 'Missing auth check', trigger: 'GET /admin' },
                { severity: 'WARNING', file: 'src/calc.js', line: 8, rule: 'ROUNDING', description: 'Float drift', trigger: 'calc(0.1)' },
            ],
        },
        projectMap,
        contextEngine,
    });

    recordReviewTelemetry({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 50,
        headSha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
        primaryPrompt: 'Review prompt',
        candidates: [
            {
                kind: 'primary_confirmed',
                file: 'src/routes.js',
                line: 12,
                rule: 'AUTH-BYPASS',
                additionText: 'app.get("/admin", handler);',
                windowPrompt: 'File src/routes.js\n+12 app.get("/admin", handler);',
                finding: { severity: 'WARNING', file: 'src/routes.js', line: 12, rule: 'AUTH-BYPASS', description: 'Missing auth check' },
                refereeVerdict: 'confirmed',
                probs: { confirmed: 0.7, dismissed: 0.15, failure: 0.65, guards: 0.2 },
            },
            {
                kind: 'primary_confirmed',
                file: 'src/calc.js',
                line: 8,
                rule: 'ROUNDING',
                additionText: 'return a * 0.1;',
                windowPrompt: 'File src/calc.js\n+8 return a * 0.1;',
                finding: { severity: 'WARNING', file: 'src/calc.js', line: 8, rule: 'ROUNDING', description: 'Float drift' },
                refereeVerdict: 'confirmed',
                probs: { confirmed: 0.9, dismissed: 0.05, failure: 0.85, guards: 0.05 },
            },
        ],
        secretRe: SECRET_ADDITION_RE,
    });

    const poll50 = await pollPrFeedbackAndOutcomes({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 50,
        token: 'tok',
        contextEngine,
        projectMap,
        symwalStoreDir: storeDir,
        secretRe: SECRET_ADDITION_RE,
        fetchImpl: async (url) => {
            if (url.includes('/issues/50/comments')) {
                return jsonResponse(200, [
                    { author_association: 'NONE', body: '@jean fp: untrusted user attempting to poison ROUNDING' },
                    { author_association: 'OWNER', body: '@jean fp: router middleware in server.js enforces auth on src/routes.js' },
                ]);
            }
            if (url.includes('/pulls/50/comments')) {
                return jsonResponse(200, [
                    {
                        path: 'src/calc.js',
                        line: 8,
                        body: '**[WARNING]** `ROUNDING` — fix',
                        reactions: { '+1': 1, '-1': 0 },
                    },
                ]);
            }
            if (url.endsWith('/pulls/50')) {
                return jsonResponse(200, { number: 50, merged: false });
            }
            return jsonResponse(404, {});
        },
    });

    assert.equal(poll50.labeledFp, 1);
    assert.equal(poll50.labeledTp, 1);
    assert.equal(poll50.guardsRecorded, 1);
    assert.equal(invalidated.length, 1);
    assert.equal(invalidated[0].id, 201);

    const lessonsPrompt = formatRepoLessonsForPrompt(stateDb, 'Acme/Platform');
    assert.match(lessonsPrompt, /\[human_fp_guard\]/);
    assert.match(lessonsPrompt, /server\.js enforces auth/);

    const symwalPrompt = readSymwalPrGuardrails({
        modelId: 'qwen4-35b-a3b:arete-wave82',
        repo: 'Acme/Platform',
        storeDir,
    });
    assert.match(symwalPrompt, /\[pr_false_positive\]/);
    assert.match(symwalPrompt, /AUTH-BYPASS/);

    // PR #51 merge ground truth: one unchanged line (FP) and one modified line (TP)
    recordReviewTelemetry({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 51,
        headSha: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
        primaryPrompt: 'Review prompt',
        candidates: [
            {
                kind: 'primary_confirmed',
                file: 'src/keep.js',
                line: 4,
                rule: 'FALSE-ALARM',
                additionText: 'const safe = init();',
                windowPrompt: 'File src/keep.js',
                finding: { severity: 'WARNING', file: 'src/keep.js', line: 4, rule: 'FALSE-ALARM', description: 'Unchecked' },
                probs: { confirmed: 0.68, dismissed: 0.2, failure: 0.65, guards: 0.2 },
            },
            {
                kind: 'primary_confirmed',
                file: 'src/fixed.js',
                line: 9,
                rule: 'REAL-BUG',
                additionText: 'return x.id;',
                windowPrompt: 'File src/fixed.js',
                finding: { severity: 'CRITICAL', file: 'src/fixed.js', line: 9, rule: 'REAL-BUG', description: 'Null deref' },
                probs: { confirmed: 0.97, dismissed: 0.01, failure: 0.95, guards: 0.01 },
            },
        ],
        secretRe: SECRET_ADDITION_RE,
    });

    const poll51 = await pollPrFeedbackAndOutcomes({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 51,
        token: 'tok',
        symwalStoreDir: storeDir,
        secretRe: SECRET_ADDITION_RE,
        fetchImpl: async (url) => {
            if (url.includes('/comments')) return jsonResponse(200, []);
            if (url.endsWith('/pulls/51')) {
                return jsonResponse(200, { number: 51, merged: true, merge_commit_sha: 'cccccccccccccccccccccccccccccccccccccccc' });
            }
            if (url.includes('/contents/src/keep.js')) {
                return new Response('export function a() {\n  const safe = init();\n}\n', { status: 200 });
            }
            if (url.includes('/contents/src/fixed.js')) {
                return new Response('export function b(x) {\n  return x?.id ?? null;\n}\n', { status: 200 });
            }
            return jsonResponse(404, {});
        },
    });
    assert.equal(poll51.labeledFp, 1);
    assert.equal(poll51.labeledTp, 1);

    // Fixer telemetry + calibration + export
    const fx = recordFixerTelemetry({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 51,
        headSha: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
        file: 'src/fixed.js',
        rule: 'REAL-BUG',
        systemPrompt: 'Fix system prompt',
        userPrompt: 'Fix user prompt',
        failedOutput: '{"canFix":true,"edits":[{"file":"src/fixed.js","search":"a","replace":"bad"}]}',
        verifiedOutput: '{"canFix":true,"edits":[{"file":"src/fixed.js","search":"return x.id;","replace":"return x?.id ?? null;"}]}',
        secretRe: SECRET_ADDITION_RE,
    });
    assert.equal(fx.recorded, 1);

    const report = buildCalibrationReport(stateDb, { repo: 'Acme/Platform' });
    assert.equal(report.totalExamples, 5);
    assert.equal(report.exportableSft, 3);
    assert.equal(report.exportableDpo, 3);
    const b65 = report.confidenceBuckets.find((b) => b.bucket === '0.65-0.75');
    const b95 = report.confidenceBuckets.find((b) => b.bucket === '0.95-1.00');
    assert.equal(b65.falsePositives, 2);
    assert.equal(b65.precision, 0);
    assert.equal(b95.truePositives, 1);
    assert.equal(b95.precision, 1);

    const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-export-'));
    t.after(() => fs.rmSync(outDir, { recursive: true, force: true }));
    const exported = exportLocalTrainingDatasets(stateDb, {
        repo: 'Acme/Platform',
        outDir,
        secretRe: SECRET_ADDITION_RE,
    });
    assert.equal(exported.sftCount, 3);
    assert.equal(exported.dpoCount, 3);
    assert.equal(exported.skippedSecrets, 0);

    const sftRows = fs.readFileSync(exported.sftPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    assert.equal(sftRows.length, 3);
    assert.equal(sftRows[0].messages.length, 3);
    assert.deepEqual(sftRows[0].messages.map((m) => m.role), ['system', 'user', 'assistant']);

    const dpoRows = fs.readFileSync(exported.dpoPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    assert.equal(dpoRows.length, 3);
    assert.equal(dpoRows[0].prompt.length, 2);
    assert.equal(dpoRows[0].chosen.length, 1);
    assert.equal(dpoRows[0].rejected.length, 1);
    assert.ok(dpoRows.some((r) => r.mode === 'fixer_dpo'));
    assert.ok(dpoRows.some((r) => r.mode === 'precision_dpo'));
});

test('primary_uncertain telemetry is tracked in uncertainBoundary and excluded from SFT/DPO exports', (t) => {
    const stateDb = openReviewStateDb(':memory:');
    t.after(() => stateDb.close());

    const rec = recordReviewTelemetry({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 77,
        headSha: 'dddddddddddddddddddddddddddddddddddddddd',
        primaryPrompt: 'Primary system prompt',
        primaryModel: 'qwen4-35b-a3b:arete-wave82',
        candidates: [
            {
                kind: 'primary_uncertain',
                file: 'src/edge.js',
                line: 14,
                rule: 'BORDERLINE-GUARD',
                additionText: 'return cfg?.mode ?? "auto";',
                windowPrompt: 'File src/edge.js',
                finding: {
                    severity: 'WARNING',
                    file: 'src/edge.js',
                    line: 14,
                    rule: 'BORDERLINE-GUARD',
                    description: 'Possible fallback edge case',
                    reason: 'System-1 (vllm-d3:q4_k_m): confirmed 58%, dismissed 30%, failure 52%, guards 25%',
                },
                refereeVerdict: 'uncertain',
                probs: { confirmed: 0.58, dismissed: 0.30, failure: 0.52, guards: 0.25 },
            },
        ],
        secretRe: SECRET_ADDITION_RE,
    });
    assert.equal(rec.recorded, 1);
    assert.equal(rec.uncertain, 1);
    assert.equal(rec.pending, 0);
    assert.equal(rec.autoLabeledFp, 0);

    const row = stateDb.queryOne('SELECT outcome, outcome_source, prob_confirmed FROM pr_training_examples WHERE pr_number = 77');
    assert.equal(row.outcome, 'uncertain');
    assert.equal(row.outcome_source, 'referee_uncertain');
    assert.equal(row.prob_confirmed, 0.58);

    const report = buildCalibrationReport(stateDb, { repo: 'Acme/Platform' });
    assert.equal(report.totalExamples, 1);
    assert.equal(report.exportableSft, 0);
    assert.equal(report.exportableDpo, 0);
    assert.equal(report.uncertainBoundary.total, 1);
    const b55 = report.uncertainBoundary.buckets.find((b) => b.bucket === '0.55-0.65');
    assert.equal(b55.count, 1);
    assert.equal(b55.avgConfirmedProb, 0.58);
    assert.equal(b55.avgFailureProb, 0.52);
    assert.equal(b55.avgGuardsProb, 0.25);

    const outDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-uncertain-export-'));
    t.after(() => fs.rmSync(outDir, { recursive: true, force: true }));
    const exported = exportLocalTrainingDatasets(stateDb, { repo: 'Acme/Platform', outDir, secretRe: SECRET_ADDITION_RE });
    assert.equal(exported.sftCount, 0);
    assert.equal(exported.dpoCount, 0);
});

test('runDailyPrTrainingExport handles missing DB, read-only dryRun, and live JSONL export safely', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-daily-export-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    const missing = runDailyPrTrainingExport({ dbPath: path.join(tmpDir, 'nonexistent.sqlite'), outDir: tmpDir });
    assert.equal(missing.ok, true);
    assert.equal(missing.skipped, true);

    const dbPath = path.join(tmpDir, 'pr-reviewer.sqlite');
    const outDir = path.join(tmpDir, 'distillation');
    const stateDb = openReviewStateDb(dbPath);
    try {
        recordReviewTelemetry({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 88,
            headSha: 'eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee',
            primaryPrompt: 'Primary system',
            candidates: [
                {
                    kind: 'primary_dismissed',
                    file: 'src/noise.js',
                    line: 3,
                    rule: 'NOISE-RULE',
                    additionText: 'const v = 1;',
                    windowPrompt: 'File src/noise.js',
                    finding: { severity: 'WARNING', file: 'src/noise.js', line: 3, rule: 'NOISE-RULE', description: 'FP', reason: 'Dismissed' },
                    refereeVerdict: 'dismissed',
                    probs: { confirmed: 0.2, dismissed: 0.75, failure: 0.2, guards: 0.5 },
                },
                {
                    kind: 'primary_uncertain',
                    file: 'src/border.js',
                    line: 7,
                    rule: 'BORDER-RULE',
                    additionText: 'const w = 2;',
                    windowPrompt: 'File src/border.js',
                    finding: { severity: 'WARNING', file: 'src/border.js', line: 7, rule: 'BORDER-RULE', description: 'Edge', reason: 'Uncertain' },
                    refereeVerdict: 'uncertain',
                    probs: { confirmed: 0.59, dismissed: 0.25, failure: 0.55, guards: 0.3 },
                },
            ],
            secretRe: SECRET_ADDITION_RE,
        });
    } finally {
        stateDb.close();
    }

    const dry = runDailyPrTrainingExport({ dbPath, outDir, dryRun: true });
    assert.equal(dry.ok, true);
    assert.equal(dry.skipped, false);
    assert.equal(dry.dryRun, true);
    assert.equal(dry.totalExamples, 2);
    assert.equal(dry.uncertainTotal, 1);
    assert.equal(dry.exportableDpo, 1);
    assert.equal(fs.existsSync(path.join(outDir, 'pr_review_dpo_local.jsonl')), false);

    const live = runDailyPrTrainingExport({ dbPath, outDir, dryRun: false });
    assert.equal(live.ok, true);
    assert.equal(live.skipped, false);
    assert.equal(live.dpoCount, 1);
    assert.equal(live.sftCount, 0);
    assert.equal(fs.existsSync(live.dpoPath), true);
    assert.equal(fs.existsSync(live.sftPath), true);
});

test('uncertainBoundary includes 0.65-0.75 and 0.75-0.85 buckets for downgraded System-1 advisories', (t) => {
    const stateDb = openReviewStateDb(':memory:');
    t.after(() => stateDb.close());

    recordReviewTelemetry({
        stateDb,
        repo: 'Acme/Platform',
        prNumber: 90,
        headSha: 'ffffffffffffffffffffffffffffffffffffffff',
        primaryPrompt: 'Primary system',
        candidates: [
            {
                kind: 'primary_uncertain',
                file: 'src/a.js',
                line: 4,
                rule: 'BORDER-69',
                additionText: 'const x = 1;',
                windowPrompt: 'File src/a.js',
                finding: { severity: 'WARNING', file: 'src/a.js', line: 4, rule: 'BORDER-69', description: 'Border 69', reason: 'Below blocking threshold' },
                refereeVerdict: 'uncertain',
                probs: { confirmed: 0.69, dismissed: 0.20, failure: 0.64, guards: 0.15 },
            },
            {
                kind: 'primary_uncertain',
                file: 'src/b.js',
                line: 8,
                rule: 'BORDER-78',
                additionText: 'const y = 2;',
                windowPrompt: 'File src/b.js',
                finding: { severity: 'WARNING', file: 'src/b.js', line: 8, rule: 'BORDER-78', description: 'Border 78', reason: 'Below blocking threshold' },
                refereeVerdict: 'uncertain',
                probs: { confirmed: 0.78, dismissed: 0.09, failure: 0.79, guards: 0.03 },
            },
        ],
        secretRe: SECRET_ADDITION_RE,
    });

    const report = buildCalibrationReport(stateDb, { repo: 'Acme/Platform' });
    assert.equal(report.uncertainBoundary.total, 2);
    const b65 = report.uncertainBoundary.buckets.find((b) => b.bucket === '0.65-0.75');
    const b75 = report.uncertainBoundary.buckets.find((b) => b.bucket === '0.75-0.85');
    assert.equal(b65.count, 1);
    assert.equal(b65.avgConfirmedProb, 0.69);
    assert.equal(b65.avgFailureProb, 0.64);
    assert.equal(b75.count, 1);
    assert.equal(b75.avgConfirmedProb, 0.78);
    assert.equal(b75.avgFailureProb, 0.79);
});
