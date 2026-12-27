import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { scanTextForLeaks } from '../../../lib/scripts/verify-zero-leaks.js';

const srcRequire = createRequire(new URL('../src/harness.js', import.meta.url));
const express = srcRequire('express');
import {
    commitJeanStateTransition,
    fuseJeanStateRecall,
    mergeJeanConclusionBranches,
    MERGE_CONFLICT_REASONS,
    registerJeanStateRoutes,
    TOOL_OUTPUT_DEFECT_CODES,
    validateJeanToolOutput,
} from '../src/state-graph.js';
import {
    runHostCommand,
    runJeanModularRsiPass,
} from '../scripts/optimize_jean_daily.js';

test('Jean SRE QM + EchoMERIT + Stage-1 Radar bricks: secret-masked transitions, tool output gate, recall fusion, 3-way KG merge & peer-wake HTTP routes', async (t) => {
    const prevTestMode = process.env.JEAN_STATE_TEST_MODE;
    process.env.JEAN_STATE_TEST_MODE = '1';
    t.after(() => {
        if (prevTestMode === undefined) delete process.env.JEAN_STATE_TEST_MODE;
        else process.env.JEAN_STATE_TEST_MODE = prevTestMode;
    });

    const mockSecret = 'mock-sre-credential-val-99887766';

    // 1. commitJeanStateTransition scrubs ambient secret values before persisting state conclusions
    const committed = await commitJeanStateTransition({
        targetProject: 'demo-service',
        phase: '2_SECURITY',
        routedModel: 'qwen3-coder-30b-moe:latest',
        complexityScore: 0.55,
        secretEnv: { JEAN_API_KEY: mockSecret },
        reply: [
            '**FOCUS**: Investigated auth header leak with ' + mockSecret,
            '**LESSON**: Scrubbed ' + mockSecret + ' before persisting conclusion.',
            '**NEXT GOAL**: Verify clean pass',
        ].join('\n'),
    });
    assert.equal(committed.ok, true);
    assert.ok(!committed.data.summary.includes(mockSecret));
    assert.ok(!committed.data.focus.includes(mockSecret));
    assert.ok(committed.data.summary.includes('<redacted:JEAN_API_KEY>'));

    // 2. Direct helper checks: validateJeanToolOutput, fuseJeanStateRecall, mergeJeanConclusionBranches
    const badOut = validateJeanToolOutput(
        { cpuPct: 145, unit: 'ms', citations: [] },
        {
            numericRanges: { cpuPct: { min: 0, max: 100 } },
            expectedUnits: { unit: '%' },
            requireCitations: true,
        }
    );
    assert.equal(badOut.valid, false);
    assert.ok(badOut.defects.some((d) => d.code === TOOL_OUTPUT_DEFECT_CODES.NUMERIC_OUT_OF_RANGE));
    assert.ok(badOut.defects.some((d) => d.code === TOOL_OUTPUT_DEFECT_CODES.UNIT_MISMATCH));
    assert.ok(badOut.defects.some((d) => d.code === TOOL_OUTPUT_DEFECT_CODES.MISSING_EVIDENCE_CITATION));

    const recall = fuseJeanStateRecall({
        channels: {
            graph: [{ id: 'ppr-1', text: 'HydraDB PPR conclusion for demo-service', score: 0.92 }],
            memory: [{ id: 'mem-1', text: 'Tier-1 invariant on OS drive mounts', score: 0.85 }],
        },
        previousSnapshot: [{ id: 'ppr-0', text: 'Older state conclusion' }],
    });
    assert.equal(recall.selected.length, 2);
    assert.ok(recall.delta);
    assert.equal(recall.delta.addedCount, 2);

    const kgMerge = mergeJeanConclusionBranches({
        base: [
            { subject: 'projecttarget:demo', predicate: 'ACTIVE_CONCLUSION_FOR', object: 'c0' },
        ],
        ours: [
            { subject: 'projecttarget:demo', predicate: 'ACTIVE_CONCLUSION_FOR', object: 'c1' },
            { subject: 'c1', predicate: 'USES_GOLDEN_BRICK', object: 'goldenbrick:http' },
        ],
        theirs: [
            { subject: 'projecttarget:demo', predicate: 'ACTIVE_CONCLUSION_FOR', object: 'c2' },
            { subject: 'c2', predicate: 'USES_GOLDEN_BRICK', object: 'goldenbrick:sqlite' },
        ],
    });
    assert.equal(kgMerge.clean, false);
    assert.equal(kgMerge.conflicts.length, 1);
    assert.equal(kgMerge.conflicts[0].reason, MERGE_CONFLICT_REASONS.MAX_COUNT_CONTENDED_SLOT);
    assert.ok(
        kgMerge.mergedTriples.some((tr) => tr.object === 'goldenbrick:http')
        && kgMerge.mergedTriples.some((tr) => tr.object === 'goldenbrick:sqlite'),
        'Additive USES_GOLDEN_BRICK edges must union losslessly'
    );

    // 3. Express HTTP routes via registerJeanStateRoutes (zero harness.js line shifts)
    const app = express();
    app.use(express.json());
    registerJeanStateRoutes(app, (_req, _res, next) => next(), {
        maxConsecutiveWakes: 2,
        secretEnv: { JEAN_API_KEY: mockSecret },
    });

    const server = await new Promise((resolve) => {
        const srv = app.listen(0, '127.0.0.1', () => resolve(srv));
    });
    t.after(async () => {
        await new Promise((resolve) => server.close(resolve));
    });
    const { port } = server.address();
    const baseUrl = `http://127.0.0.1:${port}`;

    const valRes = await (
        await fetch(`${baseUrl}/state/validate-tool-output`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                payload: { partsA: 40, partsB: 60, total: 100, unit: '%', citations: ['[LOG-1]'] },
                contract: {
                    expectedUnits: { unit: '%' },
                    requireCitations: true,
                    sumConsistency: [{ parts: ['partsA', 'partsB'], total: 'total' }],
                },
            }),
        })
    ).json();
    assert.equal(valRes.ok, true);
    assert.equal(valRes.data.valid, true);

    const wake1 = await fetch(`${baseUrl}/state/peer-wake`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            peerId: 'jean-sweep',
            summary: `Completed sweep using ${mockSecret}`,
        }),
    });
    assert.equal(wake1.status, 200);
    const wake1Json = await wake1.json();
    assert.equal(wake1Json.data.allowed, true);
    assert.ok(!wake1Json.data.redactedSummary.text.includes(mockSecret));
    assert.ok(wake1Json.data.redactedSummary.text.includes('<redacted:JEAN_API_KEY>'));

    const wake2 = await fetch(`${baseUrl}/state/peer-wake`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ peerId: 'jean-sweep' }),
    });
    assert.equal(wake2.status, 200);

    const wake3Blocked = await fetch(`${baseUrl}/state/peer-wake`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ peerId: 'jean-sweep' }),
    });
    assert.equal(wake3Blocked.status, 429);
    const wake3Json = await wake3Blocked.json();
    assert.equal(wake3Json.ok, false);
    assert.equal(wake3Json.data.allowed, false);
    assert.equal(wake3Json.data.code, 'PEER_WAKE_LIMIT_EXCEEDED');

    const resetHuman = await fetch(`${baseUrl}/state/peer-wake`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ peerId: 'jean-sweep', humanTurn: true }),
    });
    assert.equal(resetHuman.status, 200);
    const resetJson = await resetHuman.json();
    assert.equal(resetJson.data.count, 0);
});

test('Daily Optimizer QM + Radar bricks: load-probed secret-masked runHostCommand, DetourBench cohort metrics, SPLICE all-fail grouping & lesson pruning', async () => {
    const mockSecret = 'mock-opt-secret-token-44556677';

    const hostOk = await runHostCommand('local', `echo "status ok ${mockSecret}"`, 10_000, {
        probeLoad: true,
        secretEnv: { DB_PASS: mockSecret },
    });
    assert.ok(!hostOk.stdout.includes(mockSecret));
    assert.ok(hostOk.stdout.includes('<redacted:DB_PASS>'));
    if (process.platform === 'linux') {
        assert.ok(hostOk.loadSample && typeof hostOk.loadSample.load1 === 'number');
    }

    await assert.rejects(
        () =>
            runHostCommand('local', `echo "auth failed ${mockSecret}" >&2; exit 3`, 10_000, {
                secretEnv: { DB_PASS: mockSecret },
            }),
        (err) => {
            assert.ok(!err.message.includes(mockSecret));
            assert.ok(err.message.includes('<redacted:DB_PASS>'));
            return true;
        }
    );

    const r1 = runJeanModularRsiPass({
        round: 1,
        trajectories: [
            { taskId: 't-clean', success: true, actionCount: 3, minActionBound: 3 },
            { taskId: 't-allfail', success: false, actionCount: 12, maxActions: 12, minActionBound: 4, malformedToolCalls: 2 },
            { taskId: 't-allfail', success: false, actionCount: 2, maxActions: 12, minActionBound: 4, malformedToolCalls: 1 },
        ],
    });
    assert.equal(r1.detourCohort.totalTasks, 3);
    assert.equal(r1.detourCohort.solvedCount, 1);
    assert.deepEqual(r1.allFailRolloutGroups.allFailTaskIds, ['t-allfail']);

    const r4 = runJeanModularRsiPass({
        round: 4,
        initialSimState: r1.updatedSim,
        initialRsiSpecs: r1.updatedSpecs,
        pruneIdleLessonRounds: 2,
        trajectories: [{ taskId: 't-clean', success: true, actionCount: 3, minActionBound: 3 }],
    });
    assert.ok(r4.lessonPruning);
    assert.ok(r4.lessonPruning.prunedCount >= 1);

    // CSO Zero-Leak verification on full daily optimizer + test file, and all new state-graph additions
    for (const rel of ['../scripts/optimize_jean_daily.js', './qm-radar-bricks.test.js']) {
        const abs = fileURLToPath(new URL(rel, import.meta.url));
        assert.deepEqual(scanTextForLeaks(fs.readFileSync(abs, 'utf8'), rel), []);
    }
    const stateGraphAbs = fileURLToPath(new URL('../src/state-graph.js', import.meta.url));
    const stateGraphSrc = fs.readFileSync(stateGraphAbs, 'utf8');
    const tailIdx = stateGraphSrc.indexOf('export function validateJeanToolOutput');
    assert.ok(tailIdx > 0);
    assert.deepEqual(scanTextForLeaks(stateGraphSrc.slice(tailIdx), 'src/state-graph.js#tail'), []);
});
