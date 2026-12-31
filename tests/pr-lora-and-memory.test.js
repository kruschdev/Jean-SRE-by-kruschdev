import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {
    adjudicateFindingWithSystemOne,
    resolveSystemOneLoraScale,
} from '../src/pr-reviewer.js';
import {
    buildBlockerProvenance,
    ensurePrMemorySchema,
    parseProjectMap,
    recordPrReviewMemory,
} from '../src/pr-memory.js';
import { openSqliteDb } from '@krusch/toolkit/sqlite';

function sampleSystemOneOk() {
    return {
        ok: true,
        model: 'vllm-d3:q4_k_m',
        answers: {
            verdict: {
                choice: 'dismissed',
                probabilities: { confirmed: 0.05, dismissed: 0.90, uncertain: 0.05 },
                confidence: 0.90,
            },
            has_concrete_failure: { noul: 0.08 },
            guards_prevent_failure: { noul: 0.85 },
            severity: { choice: 'WARNING', probabilities: { CRITICAL: 0.05, WARNING: 0.85, NIT: 0.10 } },
        },
    };
}

test('adjudicateFindingWithSystemOne passes loraScale=0 by default and respects JEAN_PR_SYSTEMONE_LORA_SCALE', async () => {
    const prev = process.env.JEAN_PR_SYSTEMONE_LORA_SCALE;
    try {
        delete process.env.JEAN_PR_SYSTEMONE_LORA_SCALE;
        assert.equal(resolveSystemOneLoraScale(), 0);

        const seen = [];
        await adjudicateFindingWithSystemOne({
            finding: {
                severity: 'WARNING',
                file: 'lib/example.js',
                line: 42,
                rule: 'TEST-RULE',
                description: 'Example candidate defect',
                trigger: 'Call foo(null)',
            },
            addition: 'const x = foo(bar);',
            context: '42: const x = foo(bar);',
            endpoint: 'http://127.0.0.1:18080',
            systemOneFn: async (opts) => {
                seen.push(opts);
                return sampleSystemOneOk();
            },
        });
        assert.equal(seen.length, 1);
        assert.equal(seen[0].loraScale, 0);

        process.env.JEAN_PR_SYSTEMONE_LORA_SCALE = '0.25';
        assert.equal(resolveSystemOneLoraScale(), 0.25);
        await adjudicateFindingWithSystemOne({
            finding: {
                severity: 'WARNING',
                file: 'lib/example.js',
                line: 42,
                rule: 'TEST-RULE',
                description: 'Example candidate defect',
                trigger: 'Call foo(null)',
            },
            addition: 'const x = foo(bar);',
            context: '42: const x = foo(bar);',
            endpoint: 'http://127.0.0.1:18080',
            systemOneFn: async (opts) => {
                seen.push(opts);
                return sampleSystemOneOk();
            },
        });
        assert.equal(seen[1].loraScale, 0.25);

        process.env.JEAN_PR_SYSTEMONE_LORA_SCALE = 'none';
        assert.equal(resolveSystemOneLoraScale(), null);
        await adjudicateFindingWithSystemOne({
            finding: {
                severity: 'WARNING',
                file: 'lib/example.js',
                line: 42,
                rule: 'TEST-RULE',
                description: 'Example candidate defect',
                trigger: 'Call foo(null)',
            },
            addition: 'const x = foo(bar);',
            context: '42: const x = foo(bar);',
            endpoint: 'http://127.0.0.1:18080',
            systemOneFn: async (opts) => {
                seen.push(opts);
                return sampleSystemOneOk();
            },
        });
        assert.equal('loraScale' in seen[2], false);
    } finally {
        if (prev === undefined) delete process.env.JEAN_PR_SYSTEMONE_LORA_SCALE;
        else process.env.JEAN_PR_SYSTEMONE_LORA_SCALE = prev;
    }
});

test('buildBlockerProvenance and persistReviewMemory omit missing local files and emit canonical coordinates', async () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-pr-mem-'));
    const existingRel = 'lib/present.js';
    const missingRel = 'lib/pr-only-new-file.js';
    fs.mkdirSync(path.join(tmpRoot, 'lib'), { recursive: true });
    fs.writeFileSync(path.join(tmpRoot, existingRel), 'export const ok = true;\n', 'utf8');

    const dbPath = path.join(tmpRoot, 'pr-reviewer.sqlite');
    const stateDb = openSqliteDb(dbPath);
    try {
        ensurePrMemorySchema(stateDb);
        const headSha = 'abcdef1234567890abcdef1234567890abcdef12';

        // 1. Direct helper check: missing file omitted from `file`, retained in `locator` & `citation`
        const missingProv = buildBlockerProvenance({
            repo: 'Acme/Platform',
            prNum: 137,
            headSha,
            row: { file: missingRel, line: 2006, symbol: 'validateBudget' },
            contextProject: 'acme-platform',
            resolveProjectPath: () => tmpRoot,
        });
        assert.equal('file' in missingProv, false);
        assert.equal(missingProv.commit, 'abcdef123456');
        assert.equal(missingProv.pr, 'Acme/Platform#137');
        assert.equal(missingProv.author, 'jean-pr-reviewer');
        assert.equal(missingProv.locator, 'lib/pr-only-new-file.js:2006 (validateBudget)');
        assert.equal(missingProv.citation, 'Acme/Platform#137@abcdef1:lib/pr-only-new-file.js#L2006');
        assert.equal(missingProv.start_line, 2006);
        assert.equal(missingProv.end_line, 2006);

        // 2. Direct helper check: existing file is anchored
        const presentProv = buildBlockerProvenance({
            repo: 'Acme/Platform',
            prNum: 137,
            headSha,
            row: { file: existingRel, line: 1, symbol: 'ok' },
            contextProject: 'acme-platform',
            resolveProjectPath: () => tmpRoot,
        });
        assert.equal(presentProv.file, existingRel);

        // 3. Mock engine without resolveProjectPath preserves backwards-compatible `file`
        const mockProv = buildBlockerProvenance({
            repo: 'Acme/Platform',
            prNum: 137,
            headSha,
            row: { file: missingRel, line: 12, symbol: null },
            contextProject: 'acme-platform',
            resolveProjectPath: null,
        });
        assert.equal(mockProv.file, missingRel);

        // 4. End-to-end recordPrReviewMemory omits missing `file` when engine exposes resolveProjectPath
        const added = [];
        const contextEngine = {
            resolveProjectPath: () => tmpRoot,
            async addMemory(args) {
                const id = added.length + 1;
                added.push({ id, ...args });
                return { id };
            },
            async invalidateMemory() {
                return { ok: true };
            },
        };
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 137,
            headSha,
            audit: {
                findings: [
                    {
                        severity: 'WARNING',
                        file: missingRel,
                        line: 99,
                        rule: 'NEW-FILE-BUG',
                        description: 'Missing validation on PR-added file',
                        trigger: 'Pass empty object',
                    },
                    {
                        severity: 'WARNING',
                        file: existingRel,
                        line: 1,
                        rule: 'EXISTING-FILE-BUG',
                        description: 'Existing file defect',
                        trigger: 'Import ok',
                    },
                ],
            },
            dismissed: [],
            projectMap: parseProjectMap('Acme/Platform=acme-platform'),
            contextEngine,
        });
        assert.equal(added.length, 2);
        const byRule = new Map(added.map((m) => [m.tags[3], m]));
        assert.equal('file' in byRule.get('NEW-FILE-BUG').provenance, false);
        assert.equal(byRule.get('NEW-FILE-BUG').provenance.locator, 'lib/pr-only-new-file.js:99');
        assert.equal(byRule.get('EXISTING-FILE-BUG').provenance.file, existingRel);
    } finally {
        stateDb.close();
        fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
});
