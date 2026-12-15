import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test, { beforeEach } from 'node:test';
import { systemOne } from '@krusch/toolkit/decide';
import { decideShadow } from '../src/shadow-decide.js';
export { createInferenceTimer } from '@krusch/toolkit/inference-scheduler';

const evidence = { type: 'choice', criteria: { supports: 'yes', contradicts: 'no' } };
const request = { state: 'private observation', questions: { evidence } };
const answer = { choice: 'supports', probabilities: { supports: 0.75, contradicts: 0.25 } };
const endpoint = 'http://fixture.invalid';

beforeEach(t => {
    const previous = process.env.JEAN_D3_SHADOW_TIMEOUT_MS;
    delete process.env.JEAN_D3_SHADOW_TIMEOUT_MS;
    t.after(() => {
        if (previous === undefined) delete process.env.JEAN_D3_SHADOW_TIMEOUT_MS;
        else process.env.JEAN_D3_SHADOW_TIMEOUT_MS = previous;
    });
});

function checkResult(result, summary, decisions = {}) {
    const { latencyMs } = result.data;
    assert.ok(Number.isFinite(latencyMs) && latencyMs >= 0);
    assert.deepEqual(result, {
        ok: summary === 'classified', tool: 'jean_sweep_shadow', actionType: 'observe',
        summary, data: { latencyMs, decisions }
    });
}

test('batches exactly once and emits only chosen probabilities and labels', async () => {
    const questions = {
        evidence,
        duplication: { type: 'choice', criteria: { novel: 'new', duplicate: 'repeat' } },
        convergence: { type: 'choice', criteria: { resolved: 'done', stalled: 'stuck' } }
    };
    const calls = [];
    const result = await decideShadow({ ...request, questions }, {
        endpoint,
        systemOneFn: async params => {
            calls.push(params);
            return {
                ok: true, model: 'private model', latencyMs: 'private metadata',
                answers: {
                    evidence: { ...answer, type: 'choice', confidence: 0.5, reason: request.state },
                    duplication: { choice: 'novel', probabilities: { novel: 1 } },
                    convergence: { choice: 'stalled', probabilities: { stalled: 0 } }
                }
            };
        }
    });
    assert.deepEqual(calls, [{ state: request.state, questions, endpoint, timeoutMs: 180_000 }]);
    checkResult(result, 'classified', {
        evidence: { choice: 'supports', confidence: 0.75 },
        duplication: { choice: 'novel', confidence: 1 },
        convergence: { choice: 'stalled', confidence: 0 }
    });
});

test('rejects partial batches, unsolicited answers and malformed chosen probabilities', async () => {
    const malformed = [null, [], { ...answer, type: 'score' }, { choice: ['supports'] },
        { ...answer, choice: 'private label', probabilities: { 'private label': 1 } },
        { choice: 'constructor', probabilities: { constructor: 1 } },
        { choice: 'supports', confidence: 0.9 },
        { choice: 'supports', probabilities: Object.create({ supports: 1 }) },
        ...[undefined, '0.9', NaN, Infinity, -0.1, 1.1, null, true].map(supports => ({
            choice: 'supports', probabilities: { supports }
        }))];
    const batches = [null, [], {}, { unexpected: answer }, { evidence: answer, extra: answer },
        ...malformed.map(entry => ({ evidence: entry }))];
    for (const answers of batches) {
        const systemOneFn = async () => ({ ok: true, answers });
        checkResult(await decideShadow(request, { systemOneFn }), 'invalid');
    }
    const twoQuestions = { ...request, questions: { evidence, duplication: evidence } };
    const systemOneFn = async () => ({ ok: true, answers: { evidence: answer, duplication: null } });
    checkResult(await decideShadow(twoQuestions, { systemOneFn }), 'invalid');
});

test('classifies toolkit errors without returning exception text or retrying', async () => {
    for (const [status, body, summary] of [[500, request.state, 'unavailable'],
        [200, request.state, 'invalid'], [200, '{}', 'invalid']]) {
        let calls = 0;
        const fetchImpl = async () => {
            calls++;
            return new Response(body, { status });
        };
        const systemOneFn = params => systemOne({ ...params, fetchImpl });
        checkResult(await decideShadow(request, { endpoint, systemOneFn }), summary);
        assert.equal(calls, 1);
    }
});

test('honors the configured shadow deadline, explicit override, fallback and cap', async () => {
    const calls = [];
    const systemOneFn = ({ timeoutMs }) => {
        calls.push(timeoutMs);
        return { ok: true, answers: { evidence: answer } };
    };
    process.env.JEAN_D3_SHADOW_TIMEOUT_MS = '150000';
    await decideShadow(request, { systemOneFn });
    await decideShadow(request, { systemOneFn, timeoutMs: 22_000 });
    for (const value of ['300000', 'broken', '0', '-50']) {
        process.env.JEAN_D3_SHADOW_TIMEOUT_MS = value;
        await decideShadow(request, { systemOneFn });
    }
    assert.deepEqual(calls, [150_000, 22_000, 240_000, 180_000, 180_000, 180_000]);
});

test('bounds a stalled adapter and handles fetch cancellation', { timeout: 1000 }, async () => {
    const calls = [];
    const stalled = params => {
        calls.push(params.timeoutMs);
        return new Promise(() => {});
    };
    checkResult(await decideShadow(request, { systemOneFn: stalled, timeoutMs: 10 }), 'timeout');
    const aborted = params => {
        calls.push(params.timeoutMs);
        throw new DOMException(request.state, 'AbortError');
    };
    checkResult(await decideShadow(request, { systemOneFn: aborted, timeoutMs: 300_000 }), 'timeout');
    assert.deepEqual(calls, [10, 240_000]);
});

test('rejects invalid requests and timeout values before inference', async () => {
    let calls = 0;
    const systemOneFn = () => { calls++; };
    for (const invalid of [null, {}, { ...request, questions: {} }, { ...request, state: null }]) {
        checkResult(await decideShadow(invalid, { systemOneFn }), 'invalid');
    }
    for (const timeoutMs of [-1, 0, NaN, Infinity, 0.5, Number.MAX_SAFE_INTEGER + 1, '8000', null]) {
        checkResult(await decideShadow(request, { systemOneFn, timeoutMs }), 'invalid');
    }
    assert.equal(calls, 0);
});

const telemetry = { state: 'sample', questions: { duplication: evidence } };

function mockShadow(context) {
    for (const key of ['KRUSCH_INFERENCE_SCHEDULER', 'SYSTEM_ONE_MODEL']) {
        const previous = process.env[key];
        context.after(() => {
            if (previous === undefined) delete process.env[key];
            else process.env[key] = previous;
        });
    }
    process.env.KRUSCH_INFERENCE_SCHEDULER = 'off';
    process.env.SYSTEM_ONE_MODEL = 'fixture';
    return context.mock.method(globalThis, 'fetch', async (_url, { body }) => {
        const { questions } = JSON.parse(body);
        return Response.json({ answers: Object.fromEntries(Object.keys(questions).map(key => [key, answer])) });
    });
}

test('identical telemetry reuses isolated decisions for less than one minute', async context => {
    const transport = mockShadow(context);
    let now = performance.now();
    context.mock.method(performance, 'now', () => now);
    const observe = () => decideShadow(structuredClone(telemetry), { endpoint });
    const first = await observe();
    first.data.decisions.duplication.choice = 'tampered';
    now += 59_999;
    const second = await observe();
    checkResult(second, 'classified', { duplication: { choice: 'supports', confidence: 0.75 } });
    second.data.decisions.duplication.confidence = 0;
    assert.equal((await observe()).data.decisions.duplication.confidence, 0.75);
    assert.equal(transport.mock.callCount(), 1);
    now++;
    await observe();
    assert.equal(transport.mock.callCount(), 2);
});

test('endpoint, model, state and full questions partition only validated telemetry', async context => {
    const transport = mockShadow(context);
    const input = { ...telemetry, state: 'distinct' };
    transport.mock.mockImplementationOnce(async () => Response.json({ answers: {} }));
    checkResult(await decideShadow(input, { endpoint }), 'invalid');
    await decideShadow(input, { endpoint });
    await decideShadow(input, { endpoint: 'http://alternate.invalid' });
    await decideShadow({ ...input, state: 'other' }, { endpoint });
    await decideShadow({ ...input, questions: { duplication: { ...evidence, instructions: 'changed' } } }, { endpoint });
    process.env.SYSTEM_ONE_MODEL = 'alternate';
    await decideShadow(input, { endpoint });
    await decideShadow(input, { endpoint });
    assert.equal(transport.mock.callCount(), 6);

    const mixed = { ...input, questions: { ...input.questions, evidence } };
    for (let index = 0; index < 2; index++) {
        await decideShadow(mixed, { endpoint });
        checkResult(await decideShadow(input, { endpoint, systemOneFn: () => ({ ok: false }) }), 'invalid');
    }
    assert.equal(transport.mock.callCount(), 8);
});

test('telemetry retains at most 32 request digests', async context => {
    const transport = mockShadow(context);
    const observe = index => decideShadow({ ...telemetry, state: `entry-${index}` }, { endpoint });
    for (let index = 0; index < 33; index++) await observe(index);
    await observe(1);
    assert.equal(transport.mock.callCount(), 33);
    await observe(0);
    assert.equal(transport.mock.callCount(), 34);
});

// Exercise a fresh observer with a controllable admission boundary and no network.
let scope;
export function withInferenceWorkload(workload, fn, options) {
    assert.equal(workload, 'background');
    scope = options;
    return fn();
}

test('the shadow watchdog pauses and invalidates superseded evidence before dispatch or publication', async t => {
    const hooks = registerHooks({
        resolve(name, ctx, next) {
            if (name === '@krusch/toolkit/inference-scheduler' && ctx.parentURL.endsWith('?parking')) {
                return { url: import.meta.url, shortCircuit: true };
            }
            return next(name, ctx);
        }
    });
    t.after(() => hooks.deregister());
    const { decideShadow: observe } = await import('../src/shadow-decide.js?parking');
    t.mock.timers.enable({ apis: ['setTimeout'] });
    let now = 0;
    t.mock.method(performance, 'now', () => now);
    for (const change of ['none', 'source', 'newer', 'after', 'timeout']) {
        const input = structuredClone(request);
        let fresh = true;
        const hold = Promise.withResolvers();
        const pending = observe(input, {
            timeoutMs: 100, systemOneFn: () => hold.promise, isCurrent: () => fresh
        });
        now += 30;
        t.mock.timers.tick(30);
        scope.onReviewPause(true);
        now += 500;
        t.mock.timers.tick(500);
        assert.equal(scope.signal.aborted, false);
        if (change === 'source') input.questions.evidence.criteria.supports = 'changed';
        if (change === 'newer') fresh = false;
        scope.onReviewPause(false);
        assert.equal(scope.signal.aborted, change === 'source' || change === 'newer');
        if (change === 'after') fresh = false;
        if (change === 'timeout') {
            now += 70;
            t.mock.timers.tick(70);
            assert.equal(scope.signal.aborted, true);
            checkResult(await pending, 'timeout');
        } else {
            hold.resolve({ ok: true, answers: { evidence: answer } });
            if (change === 'none') {
                checkResult(await pending, 'classified', { evidence: { choice: 'supports', confidence: 0.75 } });
            } else checkResult(await pending, 'stale');
        }
    }
});
