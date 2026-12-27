import assert from 'node:assert/strict';
import test from 'node:test';
import { registerJeanStateRoutes } from '../src/state-graph.js';
import { runDailyJeanOptimization } from '../scripts/optimize_jean_daily.js';

for (const scenario of ['ready', 'empty', 'unavailable', 'failure', 'malformed', 'timeout']) {
    test('Jean graph probe and daily receipt: ' + scenario, async () => {
        const auth = () => {};
        let handler;
        let listCalls = 0;
        const app = {
            get(path, middleware, route) {
                if (path === '/state') {
                    assert.equal(middleware, auth);
                    handler = route;
                }
            },
            post() {},
        };
        const graph = { entities: { async list(options) {
            listCalls++;
            assert.deepEqual(options, { limit: 1 });
            if (scenario === 'failure') throw new Error('do not expose');
            if (scenario === 'malformed') return {};
            return { items: scenario === 'ready' ? [{ id: 'private' }] : [] };
        } } };
        registerJeanStateRoutes(app, auth, {
            getGraphAdapter: async () => scenario === 'unavailable' ? null : { graph },
        });
        let continued = false;
        const ok = async () => ({ ok: true });
        const result = await runDailyJeanOptimization({
            dryRun: true, enableSkillOpt: false, skipRemoteSync: true,
            env: { JEAN_LOCAL_PROCEDURAL_COMPACT_SCRIPT: '' },
            mockStages: {
                sourceSync: ok, residency: ok, quantcheck: ok, contextCompaction: ok,
                trajectories: async () => { continued = true; return { dbTrajectories: [] }; },
            },
            fetchImpl: async url => {
                const { pathname, searchParams } = new URL(url);
                assert.equal(pathname, '/state');
                assert.equal(searchParams.get('mode'), 'readiness');
                if (scenario === 'timeout') throw new DOMException('aborted', 'TimeoutError');
                let body;
                await handler({ query: Object.fromEntries(searchParams) }, {
                    status(code) { assert.equal(code, 200); return this; },
                    json(data) { body = data; },
                });
                assert.doesNotMatch(JSON.stringify(body), /private|do not expose/);
                return Response.json(body);
            },
        });
        const receipt = result.data || result.error.details;
        const stage = receipt.stages.persistentMind;
        assert.equal(continued, true);
        assert.equal(result.ok, scenario === 'ready');
        assert.equal(listCalls, ['timeout', 'unavailable'].includes(scenario) ? 0 : 1);
        assert.equal(stage.selfGraphConnected, ['ready', 'empty'].includes(scenario));
        if (scenario === 'ready') {
            assert.equal(stage.schemaLintCount, null);
            assert.equal(stage.hydraCounts, null);
        } else {
            assert.match(stage.reason, /empty|unavailable|timed out/);
        }
    });
}
