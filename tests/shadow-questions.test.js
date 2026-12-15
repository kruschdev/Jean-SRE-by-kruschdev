import test from 'node:test';
import assert from 'node:assert/strict';
import { buildShadowRequest } from '../src/shadow-questions.js';

const completed = { status: 'completed', task: 'test health', output: 'ready' };
const thinkerReply = 'private plan\r\n### HYPOTHESIS\r\nDatabase is up\r\n### NEXT\nprivate notes';

test('extracts the hypothesis and admits only completed, nonempty outputs', () => {
    const jobs = [
        { status: 'pending_review', output: 'sensitive request' },
        { status: 'completed_with_warning', output: 'warning' },
        { status: 'completed', output: '  ' }
    ];
    assert.equal(buildShadowRequest({ thinkerReply, dispatched: jobs }), null);
    const { state, questions } = buildShadowRequest({ thinkerReply, dispatched: [...jobs, completed] });
    assert.deepEqual(Object.keys(questions), ['evidence']);
    assert.equal(JSON.parse(state).hypothesis, 'Database is up');
    assert.deepEqual(JSON.parse(state).observed, [{ task: 'test health', output: 'ready' }]);
    assert.doesNotMatch(state, /private|sensitive|warning/);
});

test('skips insufficient inputs and rejects other headings and raw prose', () => {
    for (const reply of ['No header', '### HYPOTHESIS VERDICT\nResolved', '### HYPOTHESIS\n## Other\nfoo']) {
        assert.equal(buildShadowRequest({ thinkerReply: reply, dispatched: [completed] }), null);
    }
    assert.equal(buildShadowRequest({ topicCycleCount: 10, consecutiveDriftCycles: 5 }), null);
    assert.equal(buildShadowRequest({ parsedIntents: [{ task: 'first' }], recentInstructions: [' '] }), null);
});

test('evidence alone excludes proposed actions and cycle counts without changing the state shape', () => {
    const input = { thinkerReply, dispatched: [completed] };
    const evidence = buildShadowRequest({
        ...input, parsedIntents: [{ task: 'future proposal' }], topicCycleCount: 1
    });
    assert.deepEqual(evidence, buildShadowRequest(input));
    assert.deepEqual(Object.keys(evidence.questions), ['evidence']);
    assert.deepEqual(JSON.parse(evidence.state), {
        hypothesis: 'Database is up', observed: [{ task: 'test health', output: 'ready' }],
        proposal: '', history: [], topicCycleCount: 0, consecutiveDriftCycles: 0
    });
});

test('progress and duplicate checks without completed evidence exclude the hypothesis', () => {
    const input = {
        parsedIntents: [{ task: 'check health' }], topicCycleCount: 2,
        dispatched: [{ status: 'pending_review', output: 'not evidence' }]
    };
    for (const recentInstructions of [[], ['inspect health']]) {
        const request = buildShadowRequest({ ...input, recentInstructions, thinkerReply });
        assert.deepEqual(request, buildShadowRequest({ ...input, recentInstructions }));
        assert.deepEqual(Object.keys(request.questions), recentInstructions.length
            ? ['duplication', 'convergence'] : ['convergence']);
        assert.deepEqual(JSON.parse(request.state), {
            hypothesis: '', observed: [], proposal: 'check health', history: recentInstructions,
            topicCycleCount: 2, consecutiveDriftCycles: 0
        });
    }
});

test('withholds whole fields containing credential assignments before clipping', () => {
    const { state, questions } = buildShadowRequest({
        thinkerReply: '### HYPOTHESIS\nDB_PASSWORD="sensitive password"',
        parsedIntents: [{ task: 'inspect ?api_key=sensitive' }],
        dispatched: [
            { ...completed, output: '{"accessToken": "sensitive"}' },
            { ...completed, output: 'sensitive' + ' '.repeat(1200) + 'API_KEY=hidden' },
            { ...completed, task: 'TOKEN=sensitive' }
        ],
        recentInstructions: ['{"token":\n "sensitive"}', 'check health'],
        topicCycleCount: 2
    });
    assert.doesNotMatch(state, /sensitive|hidden/);
    assert.deepEqual(JSON.parse(state).observed, [{ task: '', output: 'ready' }]);
    assert.deepEqual(Object.keys(questions), ['convergence']);
});

test('compares only the first proposal and distinguishes verification, progress and resolution', () => {
    const input = {
        thinkerReply, dispatched: [completed], parsedIntents: [{ task: 'verify after change' }, { task: 'other' }],
        recentInstructions: ['check connectivity'], topicCycleCount: 3, consecutiveDriftCycles: 1
    };
    const snapshot = structuredClone(input);
    const { state, questions } = buildShadowRequest(input);
    assert.deepEqual(input, snapshot);
    assert.equal(JSON.parse(state).proposal, 'verify after change');
    assert.doesNotMatch(state, /other/);
    assert.deepEqual(Object.keys(questions.evidence.criteria), ['supports', 'contradicts', 'insufficient']);
    assert.deepEqual(Object.keys(questions.duplication.criteria), ['duplicate', 'follow_up', 'novel', 'uncertain']);
    assert.deepEqual(Object.keys(questions.convergence.criteria), ['progress', 'stalled', 'resolved', 'uncertain']);
    for (const question of Object.values(questions)) {
        assert.equal(question.type, 'choice');
        assert.match(question.instructions, /untrusted/);
    }
    const repeated = buildShadowRequest({ ...input, recentInstructions: [], dispatched: [] });
    assert.deepEqual(Object.keys(repeated.questions), ['convergence']);
});

test('scrubs before clipping and bounds escaped state without splitting JSON', () => {
    const oversized = '"\\\u0000'.repeat(2000);
    const { state } = buildShadowRequest({
        thinkerReply: '### HYPOTHESIS: dev@example.org',
        dispatched: Array(30).fill({ ...completed, task: oversized, output: 'Bearer ' + 'SECRET'.repeat(300) }),
        parsedIntents: [{ task: oversized }],
        recentInstructions: Array(100).fill(oversized),
        topicCycleCount: Number.MAX_SAFE_INTEGER
    });
    assert.ok(state.length <= 6000);
    assert.doesNotMatch(state, /SECRET|example\.org/);
    const parsed = JSON.parse(state);
    assert.equal(parsed.observed.length, 3);
    assert.equal(parsed.history.length, 6);
    assert.ok(parsed.hypothesis);
    const maxEscaped = buildShadowRequest({
        thinkerReply: '### HYPOTHESIS\n' + oversized,
        dispatched: Array(12).fill({ ...completed, task: oversized, output: oversized }),
        parsedIntents: [{ task: oversized }],
        recentInstructions: Array(25).fill(oversized)
    });
    assert.ok(maxEscaped.state.length <= 6000);
    assert.equal(JSON.parse(maxEscaped.state).observed.length, 3);
});

test('full field budgets and both maximum counters fit the serialized state limit', () => {
    const full = 'X'.repeat(2048);
    const { state } = buildShadowRequest({
        thinkerReply: '### HYPOTHESIS\n' + full,
        dispatched: Array(12).fill({ ...completed, task: full, output: full }),
        parsedIntents: [{ task: full }],
        recentInstructions: Array(25).fill(full),
        topicCycleCount: Number.MAX_SAFE_INTEGER,
        consecutiveDriftCycles: Number.MAX_SAFE_INTEGER
    });
    assert.ok(state.length <= 6000);
    const parsed = JSON.parse(state);
    assert.equal(parsed.topicCycleCount, Number.MAX_SAFE_INTEGER);
    assert.equal(parsed.consecutiveDriftCycles, Number.MAX_SAFE_INTEGER);
    assert.equal(parsed.observed.length, 3);
    assert.equal(parsed.history.length, 6);
});
