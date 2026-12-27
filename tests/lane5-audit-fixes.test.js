import assert from 'node:assert/strict';
import { execFile as execFileCb } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { mock, test } from 'node:test';
import { promisify } from 'node:util';
import { Client } from '../src/node_modules/@modelcontextprotocol/sdk/dist/esm/client/index.js';

const execFileAsync = promisify(execFileCb);

import {
    PROFILE_REQUIRED_GATES,
    computeRequiredGatesFingerprint,
    createCiStepMarkerParser,
    defaultExecRunner,
    openLocalCiStateDb,
    postLocalCiCommitStatus,
    runCleanRoomCiForCommit,
    sweepRepoLocalCi,
} from '../src/local-ci.js';
import {
    normalizeFindingList,
    openReviewStateDb,
    sweepOpenPullRequests,
    unwrapSafeFetch,
} from '../src/pr-reviewer.js';
import * as mcpClientMod from '../src/mcp-client.js';
import * as optMod from '../scripts/optimize_jean_daily.js';
import { resetStaleSelfGraphAdapter, commitJeanStateTransition } from '../src/state-graph.js';

function makeTempDir(t, prefix = 'jean-lane5-test-') {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), prefix));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    return dir;
}

const dummyAuth = {
    async resolveForRepo() {
        return { token: 'tok', mode: 'token', actorLogin: 'kruschdev' };
    },
};

test('unwrapSafeFetch unwraps ok envelopes, throws on error envelopes, and passes raw Response through', async () => {
    const rawRes = new Response('{"ok":true}', { status: 200 });
    assert.equal(await unwrapSafeFetch(async () => rawRes, 'https://api.github.com/test'), rawRes);

    const wrappedOk = { ok: true, data: { response: rawRes } };
    assert.equal(await unwrapSafeFetch(async () => wrappedOk, 'https://api.github.com/test'), rawRes);

    const wrappedErr = { ok: false, error: { code: 'SSRF_BLOCKED', message: 'blocked host' } };
    await assert.rejects(
        () => unwrapSafeFetch(async () => wrappedErr, 'https://api.github.com/test'),
        /blocked host/
    );

    const http404 = new Response('not found', { status: 404 });
    assert.equal(await unwrapSafeFetch(async () => http404, 'https://api.github.com/test'), http404);
});

test('local-ci rejects 1/21 incomplete coverage, classifies infra errors as retryable error, and unwraps safeFetch', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'ci.sqlite'));
    t.after(() => stateDb.close());

    const posted = [];
    const safeFetchMock = async (url, init = {}) => {
        if (init.body) posted.push(JSON.parse(init.body));
        return { ok: true, data: { response: new Response('{}', { status: 201 }) } };
    };

    // 1. 1/21 with 20 skipped must FAIL (not success)
    const skippedLines = PROFILE_REQUIRED_GATES.full.slice(1).map((g) => `::JEAN_CI_STEP_SKIP::${g}`);
    const incompleteRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: '1111111111111111111111111111111111111111',
        stateDb,
        authProvider: dummyAuth,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: safeFetchMock,
        syncRunner: () => '',
        execRunner: async () => ({
            exitCode: 0,
            timedOut: false,
            output: ['::JEAN_CI_STEP_START::install', '::JEAN_CI_STEP_OK::install::50', ...skippedLines].join('\n'),
        }),
    });
    assert.equal(incompleteRes.ok, false);
    assert.equal(posted.at(-1).state, 'failure');
    assert.match(posted.at(-1).description, /Incomplete CI coverage/);

    // 2. Full 21/21 passes
    const fullOkLines = PROFILE_REQUIRED_GATES.full.flatMap((g) => [
        `::JEAN_CI_STEP_START::${g}`,
        `::JEAN_CI_STEP_OK::${g}::10`,
    ]);
    const okRes = await runCleanRoomCiForCommit({
        repoSlug: 'Rough-In/Platform',
        sha: '2222222222222222222222222222222222222222',
        stateDb,
        authProvider: dummyAuth,
        logDir: path.join(tmpDir, 'logs'),
        fetchImpl: safeFetchMock,
        syncRunner: () => '',
        execRunner: async () => ({
            exitCode: 0,
            timedOut: false,
            output: fullOkLines.join('\n'),
        }),
    });
    assert.equal(okRes.ok, true);
    assert.equal(posted.at(-1).state, 'success');

    // 3. SSH exit 255, timeout, flock 75, and 0/0 steps -> retryable 'error'
    for (const [idx, mockOut] of [
        { exitCode: 255, timedOut: false, output: '' },
        { exitCode: 124, timedOut: true, output: '::JEAN_CI_STEP_START::install\n' },
        { exitCode: 75, timedOut: false, output: '' },
        { exitCode: 1, timedOut: false, output: '' },
    ].entries()) {
        const sha = String(idx + 3).repeat(40);
        const errRes = await runCleanRoomCiForCommit({
            repoSlug: 'Rough-In/Platform',
            sha,
            stateDb,
            authProvider: dummyAuth,
            logDir: path.join(tmpDir, 'logs'),
            fetchImpl: safeFetchMock,
            syncRunner: () => '',
            execRunner: async () => mockOut,
        });
        assert.equal(errRes.ok, false);
        assert.equal(posted.at(-1).state, 'error');
        const row = stateDb.queryOne('SELECT status_state FROM ci_runs WHERE head_sha = ?', [sha]);
        assert.equal(row.status_state, 'error');
    }

    // 4. postLocalCiCommitStatus rejects safeFetch transport error envelope
    await assert.rejects(
        () =>
            postLocalCiCommitStatus({
                owner: 'Rough-In',
                repo: 'Platform',
                sha: '7777777777777777777777777777777777777777',
                state: 'error',
                description: 'x',
                token: 'tok',
                fetchImpl: async () => ({ ok: false, error: { code: 'FETCH_FAILED', message: 'network down' } }),
            }),
        /network down/
    );

    // 5. Unmapped repo slug rejected without sourceRepo/localRepoMap entry
    await assert.rejects(
        () =>
            runCleanRoomCiForCommit({
                repoSlug: 'Acme/OtherRepo',
                sha: '8888888888888888888888888888888888888888',
                stateDb,
                authProvider: dummyAuth,
                localRepoMap: new Map(),
                logDir: path.join(tmpDir, 'logs'),
                fetchImpl: safeFetchMock,
                syncRunner: () => '',
                execRunner: async () => ({ exitCode: 0, timedOut: false, output: '' }),
            }),
        /No local source checkout mapped/
    );
    // 6. Empty requiredGates rejected before status posting or execution
    for (const badGates of [[], ['   ', '']]) {
        const postedBefore = posted.length;
        await assert.rejects(
            () =>
                runCleanRoomCiForCommit({
                    repoSlug: 'Rough-In/Platform',
                    sha: '9999999999999999999999999999999999999999',
                    requiredGates: badGates,
                    stateDb,
                    authProvider: dummyAuth,
                    logDir: path.join(tmpDir, 'logs'),
                    fetchImpl: safeFetchMock,
                    syncRunner: () => '',
                    execRunner: async () => {
                        throw new Error('should not run');
                    },
                }),
            /requiredGates must not be empty/
        );
        assert.equal(posted.length, postedBefore);
    }
});

test('local-ci sweepRepoLocalCi paginates open PRs and propagates failed child ok', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openLocalCiStateDb(path.join(tmpDir, 'ci.sqlite'));
    t.after(() => stateDb.close());

    const mainSha = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const page1Sha = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const page2Sha = 'cccccccccccccccccccccccccccccccccccccccc';
    const fullFingerprint = computeRequiredGatesFingerprint(PROFILE_REQUIRED_GATES.full);

    stateDb.run(
        `INSERT INTO ci_runs (repo, head_sha, profile, required_gates_fingerprint, pr_number, ref_name, status_state, steps_passed, steps_total, failed_step, duration_ms, log_path, summary, completed_at)
         VALUES (?, ?, 'full', ?, NULL, 'main', 'success', 21, 21, NULL, 100, '', 'ok', 1),
                (?, ?, 'full', ?, 1, 'p1', 'success', 21, 21, NULL, 100, '', 'ok', 1)`,
        ['Rough-In/Platform', mainSha, fullFingerprint, 'Rough-In/Platform', page1Sha, fullFingerprint]
    );

    const mockFetch = async (url) => {
        if (url.includes('/branches/main')) {
            return new Response(JSON.stringify({ commit: { sha: mainSha } }), { status: 200 });
        }
        if (new URL(url).searchParams.get('page') === '2') {
            return new Response(JSON.stringify([{ number: 2, draft: false, head: { sha: page2Sha, ref: 'p2' } }]), { status: 200 });
        }
        return new Response(
            JSON.stringify([{ number: 1, draft: false, head: { sha: page1Sha, ref: 'p1' } }]),
            {
                status: 200,
                headers: {
                    link: '<https://api.github.com/repos/Rough-In/Platform/pulls?state=open&page=2>; rel="next"',
                },
            }
        );
    };

    const seen = [];
    const sweepRes = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        stateDb,
        authProvider: dummyAuth,
        fetchImpl: mockFetch,
        runCommit: async ({ sha }) => {
            seen.push(sha);
            return { ok: false, sha };
        },
    });
    assert.deepEqual(seen, [page2Sha]);
    assert.equal(sweepRes.ok, false);
    assert.equal(sweepRes.tool, 'jean.local_ci_sweep');
    assert.equal(sweepRes.error.code, 'JEAN_LOCAL_CI_SWEEP_FAILED');

    // Failed pagination HTTP 500 on page 2 must return ok: false
    const page2HttpErrFetch = async (url) => {
        if (url.includes('/branches/main')) {
            return new Response(JSON.stringify({ commit: { sha: mainSha } }), { status: 200 });
        }
        if (new URL(url).searchParams.get('page') === '2') {
            return new Response('boom', { status: 500 });
        }
        return new Response(
            JSON.stringify([{ number: 1, draft: false, head: { sha: page1Sha, ref: 'p1' } }]),
            {
                status: 200,
                headers: {
                    link: '<https://api.github.com/repos/Rough-In/Platform/pulls?state=open&page=2>; rel="next"',
                },
            }
        );
    };
    const httpErrRes = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        stateDb,
        authProvider: dummyAuth,
        fetchImpl: page2HttpErrFetch,
        runCommit: async () => {
            throw new Error('should not run on pagination failure');
        },
    });
    assert.equal(httpErrRes.ok, false);
    assert.equal(httpErrRes.tool, 'jean.local_ci_sweep');
    assert.equal(httpErrRes.error.code, 'JEAN_LOCAL_CI_SWEEP_FAILED');
    assert.match(httpErrRes.error.details.paginationError, /HTTP 500/);

    // Malformed non-array payload on page 2 must return ok: false
    const page2MalformedFetch = async (url) => {
        if (url.includes('/branches/main')) {
            return new Response(JSON.stringify({ commit: { sha: mainSha } }), { status: 200 });
        }
        if (new URL(url).searchParams.get('page') === '2') {
            return new Response(JSON.stringify({ unexpected: true }), { status: 200 });
        }
        return new Response(
            JSON.stringify([{ number: 1, draft: false, head: { sha: page1Sha, ref: 'p1' } }]),
            {
                status: 200,
                headers: {
                    link: '<https://api.github.com/repos/Rough-In/Platform/pulls?state=open&page=2>; rel="next"',
                },
            }
        );
    };
    const malformedRes = await sweepRepoLocalCi({
        repoSlug: 'Rough-In/Platform',
        maxPerSweep: 1,
        stateDb,
        authProvider: dummyAuth,
        fetchImpl: page2MalformedFetch,
        runCommit: async () => {
            throw new Error('should not run on malformed pagination');
        },
    });
    assert.equal(malformedRes.ok, false);
    assert.equal(malformedRes.tool, 'jean.local_ci_sweep');
    assert.equal(malformedRes.error.code, 'JEAN_LOCAL_CI_SWEEP_FAILED');
    assert.match(malformedRes.error.details.paginationError, /malformed payload/);
});

test('createCiStepMarkerParser handles split chunks and bare CR; defaultExecRunner parses stdout markers only', async () => {
    const parser = createCiStepMarkerParser();
    parser.push('progress 10%\rprogress 100%\r::JEAN_CI_STEP_ST');
    parser.push('ART::install\r::JEAN_CI_STEP_OK::inst');
    parser.push('all::123\r\n::JEAN_CI_STEP_FAIL::walls::2::456');
    const out = parser.finalize();
    assert.equal(out.stepsPassed, 1);
    assert.equal(out.stepsTotal, 2);
    assert.equal(out.failedStep, 'walls');
    assert.equal(out.stepTimings.walls.exitCode, 2);

    const execRes = await defaultExecRunner(
        process.execPath,
        [
            '-e',
            [
                "process.stderr.write('::JEAN_CI_STEP_FAIL::spoofed::9::999\\n');",
                "process.stdout.write('::JEAN_CI_STEP_START::install\\r');",
                "process.stderr.write('noisy stderr\\r\\n');",
                "process.stdout.write('::JEAN_CI_STEP_OK::install::42\\n');",
            ].join(''),
        ],
        { timeoutMs: 10_000 }
    );
    assert.equal(execRes.exitCode, 0);
    assert.equal(execRes.parsedMarkers.stepsPassed, 1);
    assert.equal(execRes.parsedMarkers.stepsTotal, 1);
    assert.equal(execRes.parsedMarkers.failedStep, null);
    assert.equal(execRes.parsedMarkers.stepTimings.spoofed, undefined);
});

test('sweepOpenPullRequests retries once with force:true after deleting a stale checkpoint', async (t) => {
    const tmpDir = makeTempDir(t);
    const stateDb = openReviewStateDb(path.join(tmpDir, 'pr.sqlite'));
    t.after(() => stateDb.close());

    const sha = 'dddddddddddddddddddddddddddddddddddddddd';
    stateDb.run(
        `INSERT INTO pr_reviews (repo, pr_number, head_sha, verdict, status_state, findings_count, review_id, auth_mode, model_chain, summary, reviewed_at)
         VALUES ('Acme/Repo', 7, ?, 'INCOMPLETE', 'error', 0, NULL, 'token', 'qwen4', 'Verification budget exhausted', 100)`,
        [sha]
    );
    stateDb.run(
        `INSERT INTO http_etags (cache_key, etag, payload_json, updated_at)
         VALUES ('verification:v1:Acme/Repo#7', 'e1', '{}', 100)`
    );

    let prCalls = 0;
    const mockFetch = async (url, init = {}) => {
        if (url.includes('/pulls?state=open')) {
            return {
                ok: true,
                data: {
                    response: new Response(JSON.stringify([{ number: 7, draft: false, head: { sha } }]), { status: 200 }),
                },
            };
        }
        if (url.endsWith('/pulls/7') && !String(init?.headers?.Accept || '').includes('diff')) {
            prCalls += 1;
            if (prCalls === 1) {
                throw new Error('Missing or stale verification checkpoint');
            }
            return {
                ok: true,
                data: {
                    response: new Response(JSON.stringify({ number: 7, state: 'open', head: { sha }, base: { sha, repo: { private: true } }, title: 't', body: '' }), { status: 200 }),
                },
            };
        }
        if (url.includes('/statuses/')) {
            return { ok: true, data: { response: new Response('{}', { status: 201 }) } };
        }
        return { ok: true, data: { response: new Response('', { status: 200 }) } };
    };

    const res = await sweepOpenPullRequests({
        repos: ['Acme/Repo'],
        stateDb,
        authProvider: dummyAuth,
        dryRun: false,
        memoryEnabled: false,
        suggestionsEnabled: false,
        telemetryEnabled: false,
        fetchImpl: mockFetch,
    });
    assert.equal(prCalls, 2);
    assert.equal(res.data.results.length, 1);
    assert.equal(stateDb.queryOne(`SELECT 1 FROM http_etags WHERE cache_key = 'verification:v1:Acme/Repo#7'`), null);
});

test('mcp-client enforces strict timeout coercion, throws McpToolError on isError, and guards disconnect races', async (t) => {
    assert.equal(mcpClientMod.resolveToolCallTimeoutMs(true), 60_000);
    assert.equal(mcpClientMod.resolveToolCallTimeoutMs([2500]), 60_000);
    assert.equal(mcpClientMod.resolveToolCallTimeoutMs('2500'), 2500);
    assert.equal(typeof mcpClientMod.disconnectMcpClients, 'function');
    assert.equal('getMissingMcpServers' in mcpClientMod, false);

    const manager = new mcpClientMod.McpClientManager();
    manager.clients['krusch-context'] = {
        tools: [{ name: 'krusch_context_remember', inputSchema: { properties: {} } }],
        client: {
            async callTool() {
                return { isError: true, content: [{ type: 'text', text: 'db locked' }] };
            },
            async close() {},
        },
    };
    await assert.rejects(
        () => manager.callTool('krusch_context_remember', { content: 'hi' }),
        (err) => err instanceof mcpClientMod.McpToolError && /db locked/.test(err.message)
    );
    const genBefore = manager._connectGeneration;
    await manager.disconnectAll();
    assert.equal(manager._connectGeneration, genBefore + 1);
    assert.deepEqual(Object.keys(manager.clients), []);

    // True deferred-promise listTools() disconnect race test
    let resolveListTools;
    let closeCalls = 0;
    let listToolsEnteredResolve;
    const listToolsEntered = new Promise((resolve) => {
        listToolsEnteredResolve = resolve;
    });
    const deferredListTools = new Promise((resolve) => {
        resolveListTools = resolve;
    });

    const connectMock = mock.method(Client.prototype, 'connect', async () => {});
    const listToolsMock = mock.method(Client.prototype, 'listTools', async () => {
        listToolsEnteredResolve();
        return deferredListTools;
    });
    const closeMock = mock.method(Client.prototype, 'close', async () => {
        closeCalls += 1;
    });
    t.after(() => {
        connectMock.mock.restore();
        listToolsMock.mock.restore();
        closeMock.mock.restore();
    });

    const connectPromise = manager.connect('race-srv', 'node', ['-e', ''], {}, undefined, 5_000);
    await listToolsEntered;
    await manager.disconnectAll();
    resolveListTools({ tools: [{ name: 'stale_tool', inputSchema: { properties: {} } }] });
    await connectPromise;

    assert.equal(manager.clients['race-srv'], undefined);
    assert.deepEqual(Object.keys(manager.clients), []);
    assert.ok(closeCalls >= 1);
});

test('optimize_jean_daily rejects unknown VRAM, async/incomplete RSI evaluators with zero unhandledRejection, enforces distinct container roles, and defaults 2nd chair to kruschserv', async () => {
    assert.equal('evictStagedModelsPlan' in optMod, false);

    const plan = optMod.evaluateChairResidencyPlan([
        { name: 'gemma4:e2b', size: 1000, size_vram: null },
        { name: 'snowflake-arctic-embed2:latest', size: 1000, size_vram: 1000 },
    ]);
    assert.equal(plan.pinThirdChair, true);
    assert.equal(plan.pinEmbed, false);

    assert.throws(() => optMod.assertValidSshHost('-oProxyCommand=id'), /Invalid SSH host/);
    assert.equal(optMod.assertValidSshHost('kruschdev'), 'kruschdev');

    // Rejecting async evaluator must not trigger unhandledRejection
    const unhandled = [];
    const onUnhandled = (reason) => unhandled.push(reason);
    process.on('unhandledRejection', onUnhandled);
    try {
        assert.throws(
            () =>
                optMod.runJeanModularRsiPass({
                    trajectories: [{ taskId: 'f1', success: false, malformedToolCalls: 1 }],
                    candidateScoreEvaluator: async () => {
                        throw new Error('async boom');
                    },
                }),
            /thenable/
        );
        await new Promise((resolve) => setTimeout(resolve, 25));
    } finally {
        process.off('unhandledRejection', onUnhandled);
    }
    assert.equal(unhandled.length, 0);

    assert.throws(
        () =>
            optMod.runJeanModularRsiPass({
                trajectories: [{ taskId: 'f1', success: false, malformedToolCalls: 1 }],
                candidateScoreEvaluator: () => ({}),
            }),
        /incomplete score object/
    );

    const regretRes = optMod.runJeanModularRsiPass({
        trajectories: [{ taskId: 'A', passed: true }],
        prevCriterionVerdicts: { A: false },
    });
    assert.equal(regretRes.regretAnalysis.summary.masteredCount, 1);
    assert.equal(regretRes.regretAnalysis.summary.regressedCount, 0);

    // Opposite-role container exclusion and distinctness check
    const reversed = optMod.resolveJeanContainers({
        JEAN_PRIMARY_CONTAINERS: 'custom-sweep-1 custom-harness-1',
    });
    assert.equal(reversed.harnessCtr, 'custom-harness-1');
    assert.equal(reversed.sweepCtr, 'custom-sweep-1');

    const onlySweep = optMod.resolveJeanContainers({
        JEAN_PRIMARY_CONTAINERS: 'custom-sweep-only',
    });
    assert.equal(onlySweep.sweepCtr, 'custom-sweep-only');
    assert.notEqual(onlySweep.harnessCtr, 'custom-sweep-only');

    const onlyHarness = optMod.resolveJeanContainers({
        JEAN_PRIMARY_CONTAINERS: 'custom-harness-only',
    });
    assert.equal(onlyHarness.harnessCtr, 'custom-harness-only');
    assert.notEqual(onlyHarness.sweepCtr, 'custom-harness-only');

    await assert.rejects(
        () =>
            optMod.stageCompactJeanContextAndLogs({
                dryRun: true,
                env: {
                    JEAN_HARNESS_CONTAINER: 'shared-ctr',
                    JEAN_SWEEP_CONTAINER: 'shared-ctr',
                },
            }),
        /distinct harness and sweep containers/
    );

    // Resolved SkillOpt 2nd-Chair endpoint must NEVER default to 127.0.0.1:18080 (System-1 D3)
    const emptySkillOptUrl = optMod.resolveSkillOptSecondChairUrl({});
    assert.equal(emptySkillOptUrl, '');
    assert.notEqual(emptySkillOptUrl, 'http://127.0.0.1:18080');
    assert.equal(
        optMod.resolveSkillOptSecondChairUrl({ JEAN_SECONDARY_HOST: 'secondary.example.test' }),
        'http://secondary.example.test:18080'
    );
    assert.equal(
        optMod.resolveSkillOptSecondChairUrl({ LLAMA_SECOND_CHAIR_URL: 'http://kruschserv:18080/' }),
        'http://kruschserv:18080'
    );
});

test('pr-reviewer normalizeFindingList trims whitespace around severity aliases', () => {
    const normalized = normalizeFindingList([
        { severity: ' HIGH ', file: 'a.js', description: 'issue one' },
        { severity: '\tmedium\n', file: 'b.js', description: 'issue two' },
    ]);
    assert.equal(normalized.length, 2);
    assert.equal(normalized[0].severity, 'CRITICAL');
    assert.equal(normalized[1].severity, 'WARNING');
});

test('state-graph defaults to qwen4 and resetStaleSelfGraphAdapter returns false for non-transient errors', async () => {
    const committed = await commitJeanStateTransition({
        targetProject: 'unit-test',
        phase: '0_ORIENTATION',
        reply: 'CLEAN_PASS',
    });
    assert.equal(committed.data.routedModel, 'qwen4-35b-a3b:arete-wave82');
    assert.equal(await resetStaleSelfGraphAdapter({}, new Error('validation failed')), false);
});

test('static contract checks for lane 5 edits across pr-reviewer, pr-fixer, harness, sweep, and compose', () => {
    const prRev = fs.readFileSync(path.resolve('src/pr-reviewer.js'), 'utf8');
    const prFix = fs.readFileSync(path.resolve('src/pr-fixer.js'), 'utf8');
    const harness = fs.readFileSync(path.resolve('src/harness.js'), 'utf8');
    const sweep = fs.readFileSync(path.resolve('src/jean_sre_sweep.js'), 'utf8');
    const compose = fs.readFileSync(path.resolve('docker-compose.yml'), 'utf8');
    const envEx = fs.readFileSync(path.resolve('.env.example'), 'utf8');
    const opt = fs.readFileSync(path.resolve('scripts/optimize_jean_daily.js'), 'utf8');

    assert.equal(prRev.includes('192\\.168\\.1\\.225|10\\.10\\.10\\.2'), false);
    assert.ok(prRev.includes('HIGH: \'CRITICAL\''));
    assert.ok(prRev.includes('MEDIUM: \'WARNING\''));

    assert.ok(prFix.includes("'ZERO-LEAK-SECRET'"));
    assert.equal(prFix.includes('MAX_EDIT_CHARS_SAFE'), false);

    assert.ok(harness.includes('disconnectMcpClients()'));
    assert.ok(harness.includes("rememberRes?.isError === true"));

    assert.ok(sweep.includes("unwrapJsonArrayActionArg(shellCommand.replace(/^(?:krusch_git_)?dependency_graph\\s+/i, '')"));
    assert.ok(sweep.includes('Dual RTX 3060 24GB'));

    assert.equal(opt.includes('genChairUrl = env.LLAMA_FIRST_CHAIR_URL'), false);
    assert.ok(opt.includes('const firstChairRaw = String(env.SYSTEM_ONE_URL || env.LLAMA_FIRST_CHAIR_URL'));
    assert.equal(opt.includes('inkling-2-mini'), false);

    assert.ok(compose.includes('SYSTEM_ONE_URL'));
    assert.ok(compose.includes(':18445'));
    assert.ok(compose.includes('LLAMA_SECOND_CHAIR_URL=${LLAMA_SECOND_CHAIR_URL:-http://kruschserv:18080}'));
    assert.ok(envEx.includes('PERSONA_MODEL=qwen4-35b-a3b:arete-wave82'));
    assert.ok(envEx.includes('LLAMA_SECOND_CHAIR_URL=http://kruschserv:18080'));
    assert.ok(envEx.includes('HYDRADB_BOLT_URL=bolt://127.0.0.1:18445'));
    assert.equal(/(?:192\.168\.|10\.10\.10\.|10\.0\.0\.)/.test(envEx), false);
});

test('stageCompactJeanContextAndLogs checks docker stop/start return codes before and after VACUUM', async (t) => {
    const createBloatedFixture = () => {
        const dir = makeTempDir(t, 'jean-vacuum-test-');
        const agentDir = path.join(dir, '.agent');
        fs.mkdirSync(agentDir, { recursive: true });
        const dbPath = path.join(agentDir, 'context.db');
        const db = new DatabaseSync(dbPath);
        db.exec(`
            CREATE TABLE ide_agent_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT,
                content TEXT,
                status TEXT,
                invalidated_reason TEXT,
                embedding TEXT,
                embedding_blob BLOB
            );
            CREATE TABLE bloat (id INTEGER PRIMARY KEY, payload TEXT);
        `);
        const insert = db.prepare('INSERT INTO bloat (payload) VALUES (?)');
        const chunk = 'x'.repeat(1024 * 64);
        db.exec('BEGIN');
        for (let i = 0; i < 450; i += 1) {
            insert.run(chunk);
        }
        db.exec('COMMIT');
        db.exec('DELETE FROM bloat;');
        db.close();

        const binDir = path.join(dir, 'bin');
        fs.mkdirSync(binDir, { recursive: true });
        return { dir, binDir };
    };

    const writeFakeDocker = (binDir, scriptBody) => {
        const dockerPath = path.join(binDir, 'docker');
        fs.writeFileSync(dockerPath, `#!/usr/bin/env bash\n${scriptBody}\n`, { mode: 0o755 });
    };

    const runWithFakeBin = (binDir) => async (_host, shellCmd) => {
        const { stdout, stderr } = await execFileAsync('bash', ['-c', shellCmd], {
            timeout: 30_000,
            env: { ...process.env, PATH: `${binDir}:${process.env.PATH}` },
        });
        return { stdout, stderr };
    };

    // 1. docker stop fails -> VACUUM skipped, ok=false, error captured
    const stopFail = createBloatedFixture();
    writeFakeDocker(stopFail.binDir, 'echo "stop failed boom" >&2\nexit 1');
    const stopFailRes = await optMod.stageCompactJeanContextAndLogs({
        dryRun: false,
        env: {
            JEAN_PRIMARY_HOST: 'local',
            JEAN_REMOTE_PROJECT_DIR: stopFail.dir,
            JEAN_HARNESS_CONTAINER: 'jean-harness-test',
            JEAN_SWEEP_CONTAINER: 'jean-sweep-test',
        },
        fetchImpl: async () => {
            throw new Error('should not poll health when stop failed');
        },
        execHostImpl: runWithFakeBin(stopFail.binDir),
    });
    assert.equal(stopFailRes.ok, false);
    assert.equal(stopFailRes.containerStopOk, false);
    assert.equal(stopFailRes.containerStartOk, null);
    assert.equal(stopFailRes.vacuumExecuted, false);
    assert.match(stopFailRes.containerStopError, /stop failed boom/);
    assert.match(stopFailRes.vacuumSkippedReason, /docker stop failed/);

    // 2. docker stop succeeds, VACUUM runs, docker start fails -> ok=false, error captured, health poll skipped
    const startFail = createBloatedFixture();
    writeFakeDocker(
        startFail.binDir,
        'if [ "$1" = "stop" ]; then exit 0; fi\nif [ "$1" = "start" ]; then echo "start failed boom" >&2; exit 2; fi\nexit 0'
    );
    let healthCalls = 0;
    const startFailRes = await optMod.stageCompactJeanContextAndLogs({
        dryRun: false,
        env: {
            JEAN_PRIMARY_HOST: 'local',
            JEAN_REMOTE_PROJECT_DIR: startFail.dir,
            JEAN_HARNESS_CONTAINER: 'jean-harness-test',
            JEAN_SWEEP_CONTAINER: 'jean-sweep-test',
        },
        fetchImpl: async () => {
            healthCalls += 1;
            return new Response(JSON.stringify({ ready: true }), { status: 200 });
        },
        execHostImpl: runWithFakeBin(startFail.binDir),
    });
    assert.equal(startFailRes.ok, false);
    assert.equal(startFailRes.containerStopOk, true);
    assert.equal(startFailRes.vacuumExecuted, true);
    assert.equal(startFailRes.containerStartOk, false);
    assert.match(startFailRes.containerStartError, /start failed boom/);
    assert.equal(healthCalls, 0);
});
