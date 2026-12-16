import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';
import { createPhase3 } from '../src/phase3.js';

const env = { JEAN_SWEEP_PHASE3A: '1', JEAN_PR_PHASE3A: '1' };
const id = 'f66a5416-69e3-4d19-9360-5013de3f7765';

test('each surface requires its exact opt-in and a valid UUIDv4', () => {
    for (const [surface, prefix] of [['sweep', 'JEAN_SWEEP'], ['github', 'JEAN_PR']]) {
        const flags = { [prefix + '_PHASE3B']: '1' };
        for (const value of [undefined, true, 1, 'true', ' 1']) {
            assert.equal(createPhase3(surface, { ...flags, [prefix + '_PHASE3A']: value }), null);
        }
        flags[prefix + '_PHASE3A'] = '1';
        assert.equal(createPhase3(surface, flags, id).apply, true);
        assert.equal(createPhase3(surface === 'github' ? 'sweep' : 'github', flags), null);
        for (const bad of [null, id.toUpperCase(), id.replace('-4d', '-5d'), id + 'x', [id]]) {
            assert.equal(createPhase3(surface, flags, bad), null);
        }
    }
    assert.equal(createPhase3('audit', env), null);
    const trace = createPhase3('sweep', env);
    assert.equal(trace.apply, false);
    assert.equal(createPhase3('sweep', env, trace.id).id, trace.id);
    assert.notEqual(createPhase3('sweep', env).id, trace.id);
});

test('records only bounded counts, booleans and closed labels, even if the sink fails', () => {
    const events = [];
    const trace = createPhase3('github', env, id, line => events.push(JSON.parse(line)));
    trace.record('secret', {});
    trace.record('review', { id: 'secret', route: 'secret', index: -1, partial: true, pendingWork: 'secret',
        summary: 'secret', findings: 3, windows: Infinity, verdict: 'COMMENT', inputChars: 0, omitted: 1.5 });
    assert.equal(events.length, 1);
    assert.deepEqual(events[0], { event: 'jean_phase3', surface: 'github', id, stage: 'review',
        atMs: events[0].atMs, apply: false, partial: true, findings: 3, verdict: 'COMMENT', inputChars: 0 });
    for (const sink of [() => { throw Error(); }, () => Promise.reject(Error())]) {
        const broken = createPhase3('sweep', env, id, sink);
        broken.record('thinker', { inputChars: 5 });
        broken.decision({ get data() { throw Error(); } });
    }
});

test('only validated high-confidence choices suggest a route, never apply one', () => {
    const events = [];
    const log = line => events.push(JSON.parse(line));
    const duplicate = { choice: 'duplicate', confidence: 0.99, secret: 'secret' };
    function route(decisions, surface = 'sweep', summary = 'classified') {
        createPhase3(surface, env, id, log).decision({ summary, data: { latencyMs: 1, decisions } });
        assert.equal(events.at(-1).applied, false);
        return events.at(-1).route;
    }
    assert.equal(route({ duplication: duplicate }, 'github'), 'group');
    assert.equal(route({ evidence: { choice: 'insufficient', confidence: 0.9 } }), 'collect');
    assert.equal(route({ duplication: duplicate, convergence: { choice: 'uncertain', confidence: 1 } }), 'full');
    assert.equal(route({ duplication: duplicate, secret: duplicate }), 'full');
    assert.equal(route({ duplication: duplicate }, 'github', 'stale'), 'full');
    for (const confidence of [0.89, -1, NaN, 'secret', 2]) {
        assert.equal(route({ duplication: { choice: 'duplicate', confidence } }), 'full');
    }
    assert.equal(route({ evidence: { choice: 'insufficient', confidence: 1 } }, 'github'), 'full');
    assert.equal(route({ duplication: { choice: 'secret', confidence: 1 } }), 'full');
    assert.doesNotMatch(JSON.stringify(events), /secret/);
});

let scope;
export function withInferenceWorkload(workload, fn, { onMetrics }) {
    scope = { workload, onMetrics };
    return fn();
}

test('measurement preserves dispatch, errors and scope, forwarding only scheduler costs', async t => {
    const hooks = registerHooks({
        resolve(name, ctx, next) {
            if (name === '@krusch/toolkit/inference-scheduler' && ctx.parentURL.endsWith('?cost')) {
                return { url: import.meta.url, shortCircuit: true };
            }
            return next(name, ctx);
        }
    });
    t.after(() => hooks.deregister());
    const { createPhase3: create } = await import('../src/phase3.js?cost');
    const events = [];
    const trace = create('github', env, id, line => events.push(JSON.parse(line)));
    const result = Promise.resolve(1);
    let calls = 0;
    assert.equal(trace.measure('window', () => { calls++; return result; }, 0), result);
    assert.equal(calls, 1);
    assert.equal(scope.workload, 'github');
    scope.onMetrics({ resource: 'qwen4', outcome: 'ok', waitMs: 1, runMs: 4, parkedMs: 1, aged: true, state: 'secret' });
    scope.onMetrics({ resource: 'audit', outcome: 'ok' });
    scope.onMetrics({ resource: 'qwen4', outcome: 'secret' });
    assert.equal(events.length, 1);
    assert.deepEqual(events[0], { event: 'jean_phase3', id, apply: false, stage: 'window', surface: 'github',
        atMs: events[0].atMs, resource: 'qwen4', outcome: 'ok', waitMs: 1, runMs: 4, parkedMs: 1, aged: true, index: 0 });
    const error = Error('failure');
    assert.throws(() => trace.measure('shadow', () => { throw error; }), error);
    assert.equal(scope.workload, 'background');
    await assert.rejects(create('sweep', env, id).measure('thinker', () => Promise.reject(error)), error);
    assert.equal(scope.workload, 'sweep');
});
