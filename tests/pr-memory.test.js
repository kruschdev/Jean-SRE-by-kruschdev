import assert from 'node:assert/strict';
import test from 'node:test';

import { openReviewStateDb } from '../src/pr-reviewer.js';
import {
    parseProjectMap,
    resolveProjectForRepo,
    computeFindingFingerprint,
    recordPrReviewMemory,
    reconcileClosedPrMemory,
    getPrDossier,
} from '../src/pr-memory.js';

function createMockContextEngine() {
    let nextId = 100;
    const added = [];
    const invalidated = [];
    return {
        added,
        invalidated,
        async addMemory(args) {
            const id = nextId++;
            added.push({ id, ...args });
            return { id };
        },
        async invalidateMemory(args) {
            invalidated.push(args);
            return { ok: true };
        },
    };
}

test('parseProjectMap & resolveProjectForRepo handle valid mappings and reject traversal/malformed slugs', () => {
    const map = parseProjectMap('Acme/Platform=acme-platform, Bad/../Repo=foo, Ok/Repo=../escape, Good/App=good_app.v2, missingEquals');
    assert.equal(map.size, 2);
    assert.equal(resolveProjectForRepo('acme/platform', map), 'acme-platform');
    assert.equal(resolveProjectForRepo('GOOD/APP', map), 'good_app.v2');
    assert.equal(resolveProjectForRepo('unknown/repo', map), null);
});

test('computeFindingFingerprint stays stable across line-number shifts', () => {
    const f1 = { file: 'src/calc.js', line: 12, rule: 'NULL-GUARD', description: 'Missing null guard for input payload' };
    const f2 = { file: 'src/calc.js', line: 47, rule: 'NULL-GUARD', description: 'Missing null guard for input payload!' };
    const f3 = { file: 'src/other.js', line: 12, rule: 'NULL-GUARD', description: 'Missing null guard for input payload' };

    assert.equal(computeFindingFingerprint(f1, 'computeWall'), computeFindingFingerprint(f2, 'computeWall'));
    assert.notEqual(computeFindingFingerprint(f1, 'computeWall'), computeFindingFingerprint(f3, 'computeWall'));
    assert.notEqual(computeFindingFingerprint(f1, 'computeWall'), computeFindingFingerprint(f1, 'otherSymbol'));
});

test('recordPrReviewMemory stores dossier, carries forward persistent blockers, and resolves + invalidates when fixed', async () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const engine = createMockContextEngine();
        const projectMap = parseProjectMap('Acme/Platform=acme-platform');
        const finding = {
            severity: 'WARNING',
            file: 'src/calc.js',
            line: 14,
            rule: 'NULL-GUARD',
            description: 'Missing check when wall array is empty',
            trigger: 'Call buildWalls([])',
            reason: 'Confirmed reachable in caller',
        };
        const meta = new Map([
            ['src/calc.js:14', { symbol: 'buildWalls', relatedFiles: ['src/caller.js', 'src/types.js'] }],
        ]);
        const suggestions = [
            {
                file: 'src/calc.js',
                line: 14,
                severity: 'WARNING',
                rule: 'NULL-GUARD',
                valid: true,
                startLine: 14,
                endLine: 14,
                replacement: 'if (!walls?.length) return [];',
                fixHint: 'Guard against empty walls input.',
            },
        ];

        const first = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 10,
            headSha: '1111111111111111111111111111111111111111',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [finding], coverage: { skipped: [], unlistedFiles: 0 } },
            findingMeta: meta,
            suggestions,
            projectMap,
            contextEngine: engine,
            nowMs: 1000,
        });

        assert.equal(first.recorded, 1);
        assert.equal(first.memoryWrites, 1);
        assert.equal(engine.added.length, 1);
        assert.equal(engine.added[0].category, 'blocker');
        assert.equal(engine.added[0].project, 'acme-platform');
        assert.match(engine.added[0].content, /buildWalls/);
        assert.match(engine.added[0].content, /src\/caller\.js/);

        const dossier1 = getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 10 });
        assert.equal(dossier1.findings.length, 1);
        assert.equal(dossier1.findings[0].symbol, 'buildWalls');
        assert.deepEqual(dossier1.findings[0].relatedFiles, ['src/caller.js', 'src/types.js']);
        assert.equal(dossier1.findings[0].suggestedFix.valid, true);
        assert.equal(dossier1.findings[0].contextMemoryId, 100);

        // Commit 2 shifts line 14 -> 22, finding still open: carry forward context_memory_id without duplicating
        const shiftedFinding = { ...finding, line: 22 };
        const shiftedMeta = new Map([
            ['src/calc.js:22', { symbol: 'buildWalls', relatedFiles: ['src/caller.js'] }],
        ]);
        const second = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 10,
            headSha: '2222222222222222222222222222222222222222',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [shiftedFinding], coverage: { skipped: [], unlistedFiles: 0 } },
            findingMeta: shiftedMeta,
            projectMap,
            contextEngine: engine,
            nowMs: 2000,
        });

        assert.equal(second.carriedForward, 1);
        assert.equal(second.memoryWrites, 0);
        assert.equal(engine.added.length, 1);
        assert.equal(engine.invalidated.length, 0);

        // Commit 3 fixes the finding
        const third = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 10,
            headSha: '3333333333333333333333333333333333333333',
            audit: { verdict: 'APPROVED', findings: [], coverage: { skipped: [], unlistedFiles: 0 } },
            projectMap,
            contextEngine: engine,
            nowMs: 3000,
        });

        assert.equal(third.resolved, 1);
        assert.equal(engine.invalidated.length, 1);
        assert.equal(engine.invalidated[0].id, 100);
        assert.equal(engine.invalidated[0].project, 'acme-platform');

        const openDossier = getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 10 });
        assert.equal(openDossier.findings.length, 0);
        const fullDossier = getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 10, includeResolved: true });
        assert.equal(fullDossier.findings.length, 2);
        assert.equal(fullDossier.findings[0].status, 'superseded');
        assert.equal(fullDossier.findings[1].status, 'resolved');
    } finally {
        stateDb.close();
    }
});

test('recordPrReviewMemory does not resolve findings on INCOMPLETE review or skipped file', async () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const engine = createMockContextEngine();
        const projectMap = parseProjectMap('Acme/Platform=acme-platform');
        const finding = {
            severity: 'WARNING',
            file: 'src/big.js',
            line: 5,
            rule: 'BOUNDS',
            description: 'Index out of bounds',
            trigger: 'Call with -1',
        };

        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 11,
            headSha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [finding], coverage: { skipped: [], unlistedFiles: 0 } },
            projectMap,
            contextEngine: engine,
        });

        // INCOMPLETE review
        const inc = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 11,
            headSha: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
            audit: { verdict: 'INCOMPLETE', findings: [], coverage: { skipped: [], unlistedFiles: 0 } },
            projectMap,
            contextEngine: engine,
        });
        assert.equal(inc.resolved, 0);

        // Skipped file
        const skipped = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 11,
            headSha: 'cccccccccccccccccccccccccccccccccccccccc',
            audit: { verdict: 'COMMENT', findings: [], coverage: { skipped: ['src/big.js'], unlistedFiles: 0 } },
            projectMap,
            contextEngine: engine,
        });
        assert.equal(skipped.resolved, 0);
        assert.equal(engine.invalidated.length, 0);
        assert.equal(getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 11 }).findings.length, 1);
    } finally {
        stateDb.close();
    }
});

test('recordPrReviewMemory promotes recurring defects and dismissed guards once threshold is reached', async () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const engine = createMockContextEngine();
        const projectMap = parseProjectMap('Acme/Platform=acme-platform');
        const defect = {
            severity: 'WARNING',
            file: 'packages/core/math.js',
            line: 10,
            rule: 'DIV-ZERO',
            description: 'Divides by span without zero guard',
            trigger: 'span === 0',
        };
        const dismissedGuard = {
            file: 'packages/core/router.js',
            line: 25,
            symbol: 'handleRoute',
            rule: 'AUTH-CHECK',
            reason: 'Middleware authenticate() enforces token before handleRoute runs',
        };

        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 21,
            headSha: '1111111111111111111111111111111111111111',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [defect], coverage: { skipped: [], unlistedFiles: 0 } },
            dismissed: [dismissedGuard],
            projectMap,
            contextEngine: engine,
            lessonThreshold: 2,
        });
        assert.equal(engine.added.filter((m) => m.category === 'lesson').length, 0);

        // PR #22 hits the same pattern and dismissed guard -> promotes both lessons once
        const second = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 22,
            headSha: '2222222222222222222222222222222222222222',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [defect], coverage: { skipped: [], unlistedFiles: 0 } },
            dismissed: [dismissedGuard],
            projectMap,
            contextEngine: engine,
            lessonThreshold: 2,
        });
        assert.equal(second.promotedLessons, 2);
        assert.equal(engine.added.filter((m) => m.category === 'lesson').length, 2);

        // PR #23 should NOT duplicate already-promoted lessons
        const third = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 23,
            headSha: '3333333333333333333333333333333333333333',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [defect], coverage: { skipped: [], unlistedFiles: 0 } },
            dismissed: [dismissedGuard],
            projectMap,
            contextEngine: engine,
            lessonThreshold: 2,
        });
        assert.equal(third.promotedLessons, 0);
        assert.equal(engine.added.filter((m) => m.category === 'lesson').length, 2);
    } finally {
        stateDb.close();
    }
});

test('reconcileClosedPrMemory closes findings and invalidates memories; engine errors fail open; secrets are scrubbed', async () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const fakeSecret = `ghp_${'Z'.repeat(30)}`;
        const engine = createMockContextEngine();
        const projectMap = parseProjectMap('Acme/Platform=acme-platform');

        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 31,
            headSha: '4444444444444444444444444444444444444444',
            audit: {
                verdict: 'CHANGES_REQUESTED',
                findings: [{
                    severity: 'CRITICAL',
                    file: 'src/env.js',
                    line: 3,
                    rule: 'SECRET-LEAK-GUARD',
                    description: `Leaked token ${fakeSecret} and LAN 192.168.1.55`,
                    trigger: 'Inspect line 3',
                }],
            },
            projectMap,
            contextEngine: engine,
        });

        assert.doesNotMatch(engine.added[0].content, new RegExp(fakeSecret));
        assert.doesNotMatch(engine.added[0].content, /192\.168\.1\.55/);
        const storedDossier = getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 31 });
        assert.doesNotMatch(storedDossier.findings[0].description, new RegExp(fakeSecret));
        assert.doesNotMatch(storedDossier.findings[0].description, /192\.168\.1\.55/);

        const closed = await reconcileClosedPrMemory({
            stateDb,
            repo: 'Acme/Platform',
            openPrNumbers: [99],
            listComplete: true,
            projectMap,
            contextEngine: engine,
        });
        assert.equal(closed.closedFindings, 1);
        assert.equal(closed.invalidatedMemories, 1);
        assert.equal(getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 31 }).findings.length, 0);

        // Failing engine must not throw
        const failingEngine = {
            async addMemory() {
                throw new Error('DB locked');
            },
            async invalidateMemory() {
                throw new Error('Timeout');
            },
        };
        const res = await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 32,
            headSha: '5555555555555555555555555555555555555555',
            audit: {
                verdict: 'CHANGES_REQUESTED',
                findings: [{ severity: 'WARNING', file: 'src/a.js', line: 1, rule: 'R', description: 'D', trigger: 'T' }],
            },
            projectMap,
            contextEngine: failingEngine,
            log: () => {},
        });
        assert.equal(res.recorded, 1);
        assert.equal(res.memoryWrites, 0);
    } finally {
        stateDb.close();
    }
});
