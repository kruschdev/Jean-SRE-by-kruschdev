import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import test from 'node:test';

const script = fileURLToPath(new URL('../scripts/phase3-report.mjs', import.meta.url));
const id = 'beadbead-1234-4321-8888-0123456789ab';
const cost = { resource: 'qwen4', outcome: 'ok', waitMs: 40, parkedMs: 30, runMs: 20 };
const row = fields => JSON.stringify({ event: 'jean_phase3', surface: 'sweep', id, atMs: 100, ...fields });

function run(lines) {
    const { stdout, stderr, status } = spawnSync(process.execPath, [script], {
        input: lines.join('\n'), encoding: 'utf8'
    });
    assert.equal(status, 0, stderr);
    assert.equal(stderr, '');
    assert.doesNotMatch(stdout, /beadbead|private-fixture|__proto__/);
    return JSON.parse(stdout);
}

test('out-of-order prefixed logs correlate each surface and separate estimates from applied chars', () => {
    const { sweep, github } = run([
        '2026-12-15T16:25:43Z sweep | ' + row({ stage: 'implementer', atMs: 200, ...cost }),
        row({ stage: 'thinker', ...cost }),
        row({ stage: 'implementer', savedChars: 200, applied: false }),
        row({ stage: 'shadow', ...cost, resource: 'd3' }),
        JSON.stringify({ MESSAGE: row({ stage: 'proposal', summary: 'classified', route: 'group', atMs: 139 }) }),
        JSON.stringify({ log: row({ surface: 'github', stage: 'window', ...cost, atMs: 200, outcome: 'error' }) }),
        row({ surface: 'github', stage: 'window', ...cost, atMs: 300 }),
        row({ surface: 'github', stage: 'proposal', route: 'full', summary: 'classified', atMs: 140 }),
        row({ surface: 'github', stage: 'window', savedChars: 15, applied: true }),
    ]);
    assert.equal(sweep.traces, 1);
    assert.equal(sweep.routes.group.qwenRunMs, 40);
    assert.equal(sweep.routes.group.primaryQwenRunMs, 20);
    assert.deepEqual(sweep.qwenRunMsByStage, { thinker: 20, implementer: 20 });
    assert.equal(sweep.routes.group.estimatedBeforeSubmission, 1);
    assert.equal(sweep.resources.d3.attempts, 1);
    assert.deepEqual(sweep.compact, { candidateChars: 200, appliedChars: 0 });
    assert.equal(github.routes.full.estimatedAtOrAfterSubmission, 1);
    assert.deepEqual(github.resources.qwen4, { attempts: 2, failures: 1, waitMs: 80, parkedMs: 60, runMs: 40 });
    assert.deepEqual(github.compact, { candidateChars: 15, appliedChars: 15 });
});

test('GitHub splits primary and referee cost and counts each metadata sample and review once', () => {
    const github = { surface: 'github' };
    const sample = row({ ...github, stage: 'shadow', candidates: 6, eligible: 4 });
    const partial = row({ ...github, stage: 'review', verdict: 'INCOMPLETE', pendingWork: true, partial: true,
        windows: 5, failedWindows: 1, reusedWindows: 2, reusedChecks: 1, retries: 3 });
    const other = { ...github, id: id.replace('bead', 'abcd') };
    const result = run([
        sample, sample, partial, partial,
        row({ ...github, stage: 'window', ...cost }),
        row({ ...github, stage: 'referee', ...cost, runMs: 45 }),
        row({ ...github, stage: 'proposal', route: 'group', summary: 'classified' }),
        row({ ...other, stage: 'shadow', candidates: 7, eligible: 15 }),
        row({ ...other, stage: 'review', verdict: 'APPROVED', pendingWork: false, partial: false, windows: 2 })
    ]).github;
    assert.deepEqual(result.qwenRunMsByStage, { window: 20, referee: 45 });
    assert.equal(result.routes.group.primaryQwenRunMs, 20);
    assert.equal(result.routes.group.qwenRunMs, 65);
    assert.deepEqual(result.metadata, { candidates: 6, eligible: 4 });
    assert.deepEqual(result.reviews, { total: 2, completed: 1, partial: 1, pendingWork: 1, windows: 7,
        failedWindows: 1, reusedWindows: 2, reusedChecks: 1, retries: 3 });
});

test('missing metrics and unsafe inputs remain unclassified and cannot leak text', () => {
    const { sweep, github, oversizedLines } = run([
        'private-fixture'.repeat(5000), '{broken', row({ stage: 'proposal', id: 'private-fixture' }),
        row({ stage: 'proposal', route: '__proto__', summary: 'private-fixture' }),
        row({ stage: 'implementer', ...cost, runMs: -1, savedChars: Number.MAX_SAFE_INTEGER }),
        row({ stage: 'shadow', summary: 'disabled' }),
        row({ stage: 'proposal', summary: 'disabled', route: 'full' }),
        row({ surface: 'github', stage: 'review', summary: 'private-fixture' })
    ]);
    assert.equal(oversizedLines, 1);
    assert.equal(sweep.shadow.disabled, 1);
    assert.equal(sweep.routes.full.unknownTiming, 1);
    assert.equal(sweep.routes.full.noQwenMetrics, 1);
    assert.equal(sweep.compact.candidateChars, 0);
    assert.equal(github.withoutProposal, 1);
});

test('the trace limit applies across surfaces and retained IDs keep accepting updates', () => {
    const lines = Array.from({ length: 10001 }, (_, index) =>
        row({ stage: 'shadow', id: id.slice(0, -12) + index.toString().padStart(12, '0') }));
    const result = run([...lines, JSON.stringify({ ...JSON.parse(lines[0]), summary: 'busy' })]);
    assert.equal(result.sweep.traces, 10000);
    assert.equal(result.overLimitRows, 1);
    assert.equal(result.sweep.shadow.busy, 1);
});
