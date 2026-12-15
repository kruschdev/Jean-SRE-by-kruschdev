import test from 'node:test';
import assert from 'node:assert/strict';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { createSweepShadow } from '../src/sweep-shadow.js';

const env = { SYSTEM_ONE_URL: 'http://classifier.invalid:18080' };
const input = {
    cycle: 7,
    thinkerReply: '### HYPOTHESIS\nThe private database is online.\n### PLAN\nCheck readiness.',
    parsedIntents: [{ task: 'Check database readiness' }],
    recentInstructions: ['Check database health'],
    dispatched: [{ task: 'Check readiness', command: 'probe', status: 'completed', output: 'private-db is ready' }],
    topicCycleCount: 2,
    consecutiveDriftCycles: 0,
};
const choices = { evidence: 'supports', duplication: 'follow_up', convergence: 'progress' };

function classify({ questions }) {
    const answers = {};
    for (const key of Object.keys(questions)) {
        const choice = choices[key];
        answers[key] = { choice, probabilities: { [choice]: 0.8 } };
    }
    return { ok: true, answers, model: 'private-model' };
}

test('observes all three decisions without changing the input or logging source data', async () => {
    const events = [];
    const snapshot = structuredClone(input);
    const observe = createSweepShadow({ env, systemOneFn: classify, log: line => events.push(line) });
    assert.equal(observe(input), undefined);
    await nextTurn();
    assert.deepEqual(input, snapshot);
    assert.equal(events.length, 1);
    const event = JSON.parse(events[0]);
    assert.ok(Number.isFinite(event.data.latencyMs));
    assert.deepEqual(event, {
        cycle: 7, mode: 'shadow', ok: true, tool: 'jean_sweep_shadow',
        actionType: 'observe', summary: 'classified',
        data: {
            latencyMs: event.data.latencyMs,
            decisions: {
                evidence: { choice: 'supports', confidence: 0.8 },
                duplication: { choice: 'follow_up', confidence: 0.8 },
                convergence: { choice: 'progress', confidence: 0.8 },
            },
        },
    });
});

test('does not contact an unconfigured or disabled endpoint, or classify empty input', async () => {
    const calls = [];
    const systemOneFn = request => calls.push(request);
    const fallback = { LLAMA_FIRST_CHAIR_URL: env.SYSTEM_ONE_URL };
    for (const config of [
        {}, fallback, { JEAN_D3_SHADOW: '1' }, { SYSTEM_ONE_URL: ' , ' },
        { ...env, JEAN_D3_SHADOW: '0' }, { ...env, JEAN_D3_SHADOW: ' FALSE ' },
    ]) {
        createSweepShadow({ env: config, systemOneFn })(input);
    }
    const observe = createSweepShadow({ env, systemOneFn });
    observe(null);
    observe({ cycle: 1 });
    observe({ ...input, cycle: 'private' });
    await nextTurn();
    assert.equal(calls.length, 0);
});

test('explicit fallback runs one request at a time and drops busy cycles without queuing', async () => {
    const gate = Promise.withResolvers();
    const endpoints = [];
    const cycles = [];
    const observe = createSweepShadow({
        env: { JEAN_D3_SHADOW: '1', LLAMA_FIRST_CHAIR_URL: env.SYSTEM_ONE_URL },
        systemOneFn: async request => {
            endpoints.push(request.endpoint);
            await gate.promise;
            return classify(request);
        },
        log: line => cycles.push(JSON.parse(line).cycle),
    });
    assert.equal(observe(input), undefined);
    observe({ ...input, cycle: 8 });
    await nextTurn();
    assert.deepEqual(endpoints, [env.SYSTEM_ONE_URL]);
    assert.deepEqual(cycles, []);
    gate.resolve();
    await nextTurn();
    observe({ ...input, cycle: 9 });
    await nextTurn();
    assert.deepEqual(cycles, [7, 9]);
});

test('failed classification and rejected logging never escape or lock the observer', async () => {
    const events = [];
    let calls = 0;
    const observe = createSweepShadow({
        env,
        systemOneFn: request => {
            if (++calls === 1) throw new Error('private service details');
            return classify(request);
        },
        log: async line => {
            events.push(line);
            if (events.length === 1) throw new Error('sink failed');
        },
    });
    observe(input);
    await nextTurn();
    observe({ ...input, cycle: 8 });
    await nextTurn();
    assert.doesNotMatch(events.join(''), /private|database|classifier\.invalid/);
    assert.deepEqual(events.map(line => JSON.parse(line).ok), [false, true]);
});
