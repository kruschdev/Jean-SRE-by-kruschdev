import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import {
    LOCAL_CI_STATUS_CONTEXT,
    PROFILE_REQUIRED_GATES,
    assertSafeRemoteDataPath,
    assertValidCommitSha,
    assertValidSshHost,
    computeRequiredGatesFingerprint,
    createCiStepMarkerParser,
    listRecentLocalCiRuns,
    openLocalCiStateDb,
    parseCiStepMarkers,
    runCleanRoomCiForCommit,
    sweepRepoLocalCi,
} from '../src/local-ci.js';

function makeTempDir(t, prefix = 'jean-local-ci-test-') {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    return dir;
}

test('assertSafeRemoteDataPath enforces /mnt/data*, /mnt/data2*, and /dev/shm/* OS drive protection', () => {
    assert.equal(
        assertSafeRemoteDataPath('/mnt/data/Antigravity_Workspace/roughin-local-ci/'),
        '/mnt/data/Antigravity_Workspace/roughin-local-ci'
    );
    assert.equal(assertSafeRemoteDataPath('/mnt/data2/ci'), '/mnt/data2/ci');
    assert.equal(assertSafeRemoteDataPath('/dev/shm/roughin-local-ci/'), '/dev/shm/roughin-local-ci');

    for (const bad of [
        '',
        '/',
        '/mnt/data',
        '/mnt/data2/',
        '/dev/shm',
        '/dev/shm/',
        '/dev/sda1/ci',
        '/tmp/ci',
        '/home/agent/ci',
        '/mnt/nvme/ci',
        '/mnt/data/../etc/passwd',
        '/dev/shm/../tmp/ci',
        '/mnt/data/ci && rm -rf /',
        '/mnt/data/ci with spaces',
    ]) {
        assert.throws(() => assertSafeRemoteDataPath(bad), /Unsafe|OS Drive Protection/);
    }
});

test('assertValidCommitSha and assertValidSshHost block malformed inputs and flag injection', () => {
    const goodSha = '621C37A1F83FEAC8D80FE52A87F11420C5DF16CC';
    assert.equal(assertValidCommitSha(goodSha), goodSha.toLowerCase());
    assert.equal(assertValidSshHost('kruschdev'), 'kruschdev');

    for (const badSha of ['', '621c37a', 'zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz', '621c37a1f83feac8d80fe52a87f11420c5df16cc;id']) {
        assert.throws(() => assertValidCommitSha(badSha), /Invalid commit SHA/);
    }
    for (const badHost of ['', '-oProxyCommand=id', 'user@kruschdev', 'kruschdev;id']) {
        assert.throws(() => assertValidSshHost(badHost), /Invalid SSH host/);
    }
});

test('parseCiStepMarkers tallies passed, skipped, total, and failed step', () => {
    const okOut = [
        '::JEAN_CI_STEP_START::install',
        '::JEAN_CI_STEP_OK::install::1200',
        '::JEAN_CI_STEP_START::build-packages',
        '::JEAN_CI_STEP_OK::build-packages::3400',
        '::JEAN_CI_STEP_SKIP::roughin-network',
    ].join('\n');
    const parsedOk = parseCiStepMarkers(okOut);
    assert.equal(parsedOk.stepsPassed, 2);
    assert.equal(parsedOk.stepsSkipped, 1);
    assert.equal(parsedOk.stepsTotal, 3);
    assert.equal(parsedOk.failedStep, null);
    assert.equal(parsedOk.stepTimings['build-packages'].durationMs, 3400);

    const failOut = [
        '::JEAN_CI_STEP_START::install',
        '::JEAN_CI_STEP_OK::install::500',
        '::JEAN_CI_STEP_START::folio',
        '::JEAN_CI_STEP_FAIL::folio::1::900',
    ].join('\n');
    const parsedFail = parseCiStepMarkers(failOut);
    assert.equal(parsedFail.stepsPassed, 1);
    assert.equal(parsedFail.stepsTotal, 2);
    assert.equal(parsedFail.failedStep, 'folio');
    assert.equal(parsedFail.stepTimings.folio.exitCode, 1);
});

test('runCleanRoomCiForCommit handles pending -> success, cache hit, failure, and unexpected error', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'local-ci.sqlite'));
    t.after(() => stateDb.close());

    const authProvider = {
        async resolveForRepo() {
            return { token: 'test-token', mode: 'token', actorLogin: 'kruschdev' };
        },
    };

    const postedStatuses = [];
    const mockFetch = async (url, init = {}) => {
        const body = init.body ? JSON.parse(init.body) : null;
        postedStatuses.push({ url, state: body?.state, context: body?.context, description: body?.description });
        return new Response(JSON.stringify({ id: postedStatuses.length }), { status: 201 });
    };

    const shaSuccess = '1111111111111111111111111111111111111111';
    let execCalls = 0;
    const okRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: shaSuccess,
        refName: 'main',
        requiredGates: ['install', 'folio'],
        stateDb,
        authProvider,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: mockFetch,
        syncRunner: () => '',
        execRunner: async () => {
            execCalls += 1;
            return {
                exitCode: 0,
                timedOut: false,
                output: '::JEAN_CI_STEP_START::install\n::JEAN_CI_STEP_OK::install::100\n::JEAN_CI_STEP_START::folio\n::JEAN_CI_STEP_OK::folio::250\n',
            };
        },
    });

    assert.equal(okRes.ok, true);
    assert.equal(execCalls, 1);
    assert.equal(postedStatuses.length, 2);
    assert.equal(postedStatuses[0].context, LOCAL_CI_STATUS_CONTEXT);
    assert.equal(postedStatuses[0].state, 'pending');
    assert.equal(postedStatuses[1].state, 'success');
    assert.match(postedStatuses[1].description, /Passed 2\/2 CI gates/);

    const cachedRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: shaSuccess,
        requiredGates: ['install', 'folio'],
        stateDb,
        authProvider,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: mockFetch,
        syncRunner: () => '',
        execRunner: async () => {
            execCalls += 1;
            return { exitCode: 0, timedOut: false, output: '' };
        },
    });
    assert.equal(cachedRes.skipped, true);
    assert.equal(execCalls, 1);

    // Expanded gate requirements must NOT satisfy cache from partial ['install', 'folio'] run
    const expandedRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: shaSuccess,
        requiredGates: ['install', 'folio', 'walls'],
        stateDb,
        authProvider,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: mockFetch,
        syncRunner: () => '',
        execRunner: async () => {
            execCalls += 1;
            return {
                exitCode: 0,
                timedOut: false,
                output: [
                    '::JEAN_CI_STEP_START::install',
                    '::JEAN_CI_STEP_OK::install::100',
                    '::JEAN_CI_STEP_START::folio',
                    '::JEAN_CI_STEP_OK::folio::100',
                    '::JEAN_CI_STEP_START::walls',
                    '::JEAN_CI_STEP_OK::walls::100',
                ].join('\n'),
            };
        },
    });
    assert.equal(expandedRes.ok, true);
    assert.equal(expandedRes.skipped, undefined);
    assert.equal(execCalls, 2);

    // Full 21-gate profile must also miss the 3-gate cache and fail when only partial gates ran
    const fullMissRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: shaSuccess,
        stateDb,
        authProvider,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: mockFetch,
        syncRunner: () => '',
        execRunner: async () => {
            execCalls += 1;
            return {
                exitCode: 0,
                timedOut: false,
                output: '::JEAN_CI_STEP_START::install\n::JEAN_CI_STEP_OK::install::50\n',
            };
        },
    });
    assert.equal(fullMissRes.ok, false);
    assert.equal(fullMissRes.tool, 'jean.local_ci');
    assert.equal(execCalls, 3);

    postedStatuses.length = 0;
    const shaFail = '2222222222222222222222222222222222222222';
    const failRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: shaFail,
        prNumber: 57,
        stateDb,
        authProvider,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: mockFetch,
        syncRunner: () => '',
        execRunner: async () => ({
            exitCode: 1,
            timedOut: false,
            output: '::JEAN_CI_STEP_START::install\n::JEAN_CI_STEP_OK::install::50\n::JEAN_CI_STEP_START::walls\n::JEAN_CI_STEP_FAIL::walls::1::90\n',
        }),
    });
    assert.equal(failRes.ok, false);
    assert.equal(failRes.tool, 'jean.local_ci');
    assert.equal(postedStatuses[0].state, 'pending');
    assert.equal(postedStatuses[1].state, 'failure');
    assert.match(postedStatuses[1].description, /Failed at gate "walls"/);

    postedStatuses.length = 0;
    const shaErr = '3333333333333333333333333333333333333333';
    await assert.rejects(
        () =>
            runCleanRoomCiForCommit({
                repoSlug: 'Rough-In/Platform',
                sha: shaErr,
                stateDb,
                authProvider,
                logDir: path.join(tmpDir, 'logs'),
                fetchImpl: mockFetch,
                syncRunner: () => '',
                execRunner: async () => {
                    throw new Error('ssh connection reset');
                },
            }),
        /ssh connection reset/
    );
    assert.equal(postedStatuses[0].state, 'pending');
    assert.equal(postedStatuses[1].state, 'error');
    assert.match(postedStatuses[1].description, /Local CI runner error/);

    postedStatuses.length = 0;
    const shaReboot = '4444444444444444444444444444444444444444';
    let pushAttempts = 0;
    let bootstrapCalls = 0;
    const rebootRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: shaReboot,
        remoteRoot: '/dev/shm/roughin-local-ci',
        requiredGates: ['install'],
        stateDb,
        authProvider,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: mockFetch,
        bootstrapWorker: async ({ remoteRoot }) => {
            bootstrapCalls += 1;
            assert.equal(remoteRoot, '/dev/shm/roughin-local-ci');
            return { ok: true };
        },
        syncRunner: (cmd, args) => {
            if (cmd === 'git' && args.includes('push')) {
                pushAttempts += 1;
                if (pushAttempts === 1) {
                    throw new Error('fatal: /dev/shm/roughin-local-ci/repo.git does not appear to be a git repository');
                }
            }
            if (cmd === 'ssh' && args.includes('test')) {
                throw new Error('missing tmpfs worker');
            }
            return '';
        },
        execRunner: async () => ({
            exitCode: 0,
            timedOut: false,
            output: '::JEAN_CI_STEP_START::install\n::JEAN_CI_STEP_OK::install::80\n',
        }),
    });
    assert.equal(rebootRes.ok, true);
    assert.equal(bootstrapCalls, 1);
    assert.equal(pushAttempts, 2);
});

test('sweepRepoLocalCi uses ETag 304 cache and prioritizes main HEAD within maxPerSweep', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'local-ci.sqlite'));
    t.after(() => stateDb.close());

    const mainSha = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const prSha1 = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const prSha2 = 'cccccccccccccccccccccccccccccccccccccccc';

    const authProvider = {
        async resolveForRepo() {
            return { token: 'test-token', mode: 'token', actorLogin: 'kruschdev' };
        },
    };

    let pollPass = 0;
    const etagsSeen = [];
    const mockFetch = async (url, init = {}) => {
        const ifNoneMatch = init.headers?.['If-None-Match'] || null;
        if (ifNoneMatch) etagsSeen.push(ifNoneMatch);

        if (pollPass >= 2 && ifNoneMatch) {
            return new Response(null, { status: 304 });
        }
        if (url.includes('/branches/main')) {
            return new Response(JSON.stringify({ commit: { sha: mainSha } }), {
                status: 200,
                headers: { etag: '"etag-main-1"' },
            });
        }
        return new Response(
            JSON.stringify([
                { number: 99, draft: true, head: { sha: 'dddddddddddddddddddddddddddddddddddddddd', ref: 'draft' } },
                { number: 58, draft: false, head: { sha: prSha1, ref: 'feat/pr58' } },
                { number: 57, draft: false, head: { sha: prSha2, ref: 'feat/pr57' } },
            ]),
            { status: 200, headers: { etag: '"etag-pulls-1"' } }
        );
    };

    const fullFingerprint = computeRequiredGatesFingerprint(PROFILE_REQUIRED_GATES.full);
    const executed = [];
    const fakeRunCommit = async ({ sha, prNumber, refName }) => {
        executed.push({ sha, prNumber, refName });
        stateDb.run(
            `
                INSERT INTO ci_runs (
                    repo, head_sha, profile, required_gates_fingerprint, pr_number, ref_name, status_state,
                    steps_passed, steps_total, failed_step, duration_ms, log_path, summary, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            `,
            ['Rough-In/Platform', sha, 'full', fullFingerprint, prNumber, refName, 'success', 21, 21, null, 1000, '', 'ok', Date.now()]
        );
        return { ok: true, sha };
    };

    pollPass = 1;
    const sweep1 = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        stateDb,
        authProvider,
        fetchImpl: mockFetch,
        runCommit: fakeRunCommit,
    });
    assert.equal(sweep1.data.candidatesCount, 3);
    assert.equal(sweep1.data.pendingCount, 3);
    assert.equal(sweep1.data.actionsCount, 1);
    assert.deepEqual(executed[0], { sha: mainSha, prNumber: null, refName: 'main' });

    pollPass = 2;
    const sweep2 = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        stateDb,
        authProvider,
        fetchImpl: mockFetch,
        runCommit: fakeRunCommit,
    });
    assert.ok(etagsSeen.includes('"etag-main-1"'));
    assert.ok(etagsSeen.includes('"etag-pulls-1"'));
    assert.equal(sweep2.data.pendingCount, 2);
    assert.equal(sweep2.data.actionsCount, 1);
    assert.deepEqual(executed[1], { sha: prSha1, prNumber: 58, refName: 'feat/pr58' });
});

test('listRecentLocalCiRuns returns rows ordered by completed_at DESC', (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'local-ci.sqlite'));
    t.after(() => stateDb.close());

    const insertSql = `
        INSERT INTO ci_runs (
            repo, head_sha, profile, pr_number, ref_name, status_state,
            steps_passed, steps_total, failed_step, duration_ms, log_path, summary, completed_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `;
    stateDb.run(insertSql, ['Rough-In/Platform', '1111111111111111111111111111111111111111', 'full', null, 'main', 'success', 21, 21, null, 800000, '/tmp/1.log', 'older', 1000]);
    stateDb.run(insertSql, ['Rough-In/Platform', '2222222222222222222222222222222222222222', 'full', 58, 'feat/new', 'failure', 5, 21, 'zero-leaks', 12000, '/tmp/2.log', 'newer', 2000]);

    const rows = listRecentLocalCiRuns(stateDb, 10);
    assert.equal(rows.length, 2);
    assert.equal(rows[0].head_sha, '2222222222222222222222222222222222222222');
    assert.equal(rows[0].status_state, 'failure');
    assert.equal(rows[1].head_sha, '1111111111111111111111111111111111111111');
});

test('computeRequiredGatesFingerprint uses unambiguous JSON serialization without comma collisions', () => {
    const combined = computeRequiredGatesFingerprint(['build,test']);
    const separate = computeRequiredGatesFingerprint(['build', 'test']);
    assert.notEqual(combined, separate);
    assert.equal(combined, JSON.stringify(['build,test']));
    assert.equal(separate, JSON.stringify(['build', 'test']));
    assert.equal(computeRequiredGatesFingerprint(['test', 'build', 'build']), separate);
    assert.equal(computeRequiredGatesFingerprint([]), '');
    assert.equal(computeRequiredGatesFingerprint(['   ', '']), '');
    assert.equal(computeRequiredGatesFingerprint(null), '');
});

test('createCiStepMarkerParser drops entire overlong lines so suffixes cannot forge markers', () => {
    // 1. Overlong prefix + forged marker split across chunks without newline
    const parser1 = createCiStepMarkerParser();
    parser1.push('x'.repeat(5000));
    parser1.push('::JEAN_CI_STEP_OK::evil::1');
    parser1.push('\r\n::JEAN_CI_STEP_START::real\n::JEAN_CI_STEP_OK::real::42\n');
    const res1 = parser1.finalize();
    assert.equal(res1.stepsStarted, 1);
    assert.equal(res1.stepsPassed, 1);
    assert.equal(res1.unmatchedMarkers, false);
    assert.equal(res1.stepTimings.evil, undefined);
    assert.equal(res1.stepTimings.real.durationMs, 42);

    // 2. Overlong line with forged marker at EOF (no trailing newline)
    const parser2 = createCiStepMarkerParser();
    parser2.push('y'.repeat(4500) + '::JEAN_CI_STEP_OK::forged::9');
    const res2 = parser2.finalize();
    assert.equal(res2.stepsPassed, 0);
    assert.equal(res2.stepsStarted, 0);
    assert.equal(res2.stepTimings.forged, undefined);

    // 3. Overlong line terminated by CRLF split across chunks
    const parser3 = createCiStepMarkerParser();
    parser3.push('z'.repeat(4200));
    parser3.push('still-overlong::JEAN_CI_STEP_OK::bad::1\r');
    parser3.push('\n::JEAN_CI_STEP_START::ok-gate\n::JEAN_CI_STEP_OK::ok-gate::7\n');
    const res3 = parser3.finalize();
    assert.equal(res3.stepsStarted, 1);
    assert.equal(res3.stepsPassed, 1);
    assert.equal(res3.unmatchedMarkers, false);
    assert.equal(res3.stepTimings.bad, undefined);
    assert.equal(res3.stepTimings['ok-gate'].durationMs, 7);

    // 4. Overlong single line crossing threshold from prior chunk
    const parser4 = createCiStepMarkerParser();
    parser4.push('a'.repeat(4096));
    parser4.push('::JEAN_CI_STEP_OK::cross::5');
    const res4 = parser4.finalize();
    assert.equal(res4.stepsPassed, 0);
    assert.equal(res4.stepTimings.cross, undefined);
});

test('runCleanRoomCiForCommit enforces matched START/OK completion on unregistered custom profiles', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'local-ci.sqlite'));
    t.after(() => stateDb.close());

    const authProvider = {
        async resolveForRepo() {
            return { token: 'test-token', mode: 'token', actorLogin: 'kruschdev' };
        },
    };
    const posted = [];
    const mockFetch = async (_url, init = {}) => {
        if (init.body) posted.push(JSON.parse(init.body));
        return new Response('{}', { status: 201 });
    };

    const cases = [
        {
            name: 'started without OK',
            sha: '1000000000000000000000000000000000000001',
            output: '::JEAN_CI_STEP_START::a\n::JEAN_CI_STEP_OK::a::10\n::JEAN_CI_STEP_START::b\n',
            expectedOk: false,
            expectedState: 'failure',
        },
        {
            name: 'mismatched START and OK gate IDs',
            sha: '1000000000000000000000000000000000000002',
            output: '::JEAN_CI_STEP_START::a\n::JEAN_CI_STEP_OK::b::10\n',
            expectedOk: false,
            expectedState: 'failure',
        },
        {
            name: 'OK without START',
            sha: '1000000000000000000000000000000000000003',
            output: '::JEAN_CI_STEP_OK::a::10\n',
            expectedOk: false,
            expectedState: 'failure',
        },
        {
            name: 'duplicate START with single OK',
            sha: '1000000000000000000000000000000000000004',
            output: '::JEAN_CI_STEP_START::a\n::JEAN_CI_STEP_START::a\n::JEAN_CI_STEP_OK::a::10\n',
            expectedOk: false,
            expectedState: 'failure',
        },
        {
            name: 'matching complete custom gates',
            sha: '1000000000000000000000000000000000000005',
            output: '::JEAN_CI_STEP_START::a\n::JEAN_CI_STEP_OK::a::10\n::JEAN_CI_STEP_START::b\n::JEAN_CI_STEP_OK::b::20\n',
            expectedOk: true,
            expectedState: 'success',
        },
    ];

    for (const tc of cases) {
        const res = await runCleanRoomCiForCommit({
            repoSlug: 'Rough-In/Platform',
            sha: tc.sha,
            profile: 'custom-smoke',
            stateDb,
            authProvider,
            logDir: path.join(tmpDir, 'logs'),
            fetchImpl: mockFetch,
            syncRunner: () => '',
            execRunner: async () => ({ exitCode: 0, timedOut: false, output: tc.output }),
        });
        assert.equal(res.ok, tc.expectedOk, tc.name);
        assert.equal(posted.at(-1).state, tc.expectedState, tc.name);
    }
});

test('sweepRepoLocalCi respects infraErrorCooldownMs so main errors do not starve PRs and treats {} runCommit as failure', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'local-ci.sqlite'));
    t.after(() => stateDb.close());

    const mainSha = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const prSha = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const fullFingerprint = computeRequiredGatesFingerprint(PROFILE_REQUIRED_GATES.full);
    const authProvider = {
        async resolveForRepo() {
            return { token: 'test-token', mode: 'token', actorLogin: 'kruschdev' };
        },
    };
    const mockFetch = async (url) => {
        if (url.includes('/branches/main')) {
            return new Response(JSON.stringify({ commit: { sha: mainSha } }), { status: 200 });
        }
        return new Response(
            JSON.stringify([{ number: 42, draft: false, head: { sha: prSha, ref: 'feat/unstarved' } }]),
            { status: 200 }
        );
    };

    // Recent infra error on main (1 minute ago) must cool down so PR runs under maxPerSweep=1
    stateDb.run(
        `INSERT INTO ci_runs (repo, head_sha, profile, required_gates_fingerprint, pr_number, ref_name, status_state, steps_passed, steps_total, failed_step, duration_ms, log_path, summary, completed_at)
         VALUES (?, ?, 'full', ?, NULL, 'main', 'error', 0, 0, 'runner_error', 500, '', 'ssh down', ?)`,
        ['Rough-In/Platform', mainSha, fullFingerprint, Date.now() - 60_000]
    );

    const seen = [];
    const malformedSweep = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        infraErrorCooldownMs: 15 * 60_000,
        stateDb,
        authProvider,
        fetchImpl: mockFetch,
        runCommit: async ({ sha }) => {
            seen.push(sha);
            return {}; // malformed result without ok: true must count as failure
        },
    });
    assert.deepEqual(seen, [prSha]);
    assert.equal(malformedSweep.ok, false);
    assert.equal(malformedSweep.error.code, 'JEAN_LOCAL_CI_SWEEP_FAILED');
    assert.equal(malformedSweep.error.details.failedCount, 1);

    // Once infra error exceeds cooldown (16 minutes ago), main becomes eligible for retry again
    stateDb.run(
        'UPDATE ci_runs SET completed_at = ? WHERE head_sha = ?',
        [Date.now() - 16 * 60_000, mainSha]
    );
    const seenAfterCooldown = [];
    const retrySweep = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        infraErrorCooldownMs: 15 * 60_000,
        stateDb,
        authProvider,
        fetchImpl: mockFetch,
        runCommit: async ({ sha }) => {
            seenAfterCooldown.push(sha);
            return { ok: true, sha };
        },
    });
    assert.deepEqual(seenAfterCooldown, [mainSha]);
    assert.equal(retrySweep.ok, true);
    assert.equal(retrySweep.data.failedCount, 0);
});
