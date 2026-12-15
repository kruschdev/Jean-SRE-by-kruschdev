import assert from 'node:assert/strict';
import test, { beforeEach } from 'node:test';
import { systemOne } from '@krusch/toolkit/decide';
import { decideShadow } from '../src/shadow-decide.js';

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
