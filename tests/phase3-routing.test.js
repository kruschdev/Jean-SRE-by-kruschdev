import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { withInferenceWorkload } from '@krusch/toolkit/inference-scheduler';
import { createPhase3 } from '../src/phase3.js';
import { compactEvidence } from '../src/phase3-compact.js';
import { buildImplementerPrompt } from '../src/prompts.js';
import { reviewPullRequest } from '../src/pr-reviewer.js';
import { createPrShadow } from '../src/pr-shadow.js';
import { createSweepShadow } from '../src/sweep-shadow.js';

// Exercise the private HTTP boundaries without booting either daemon.
function segment(file, start, end) {
    const source = readFileSync(new URL('../src/' + file + '.js', import.meta.url), 'utf8');
    const offset = source.indexOf(start);
    const stop = source.indexOf(end, offset);
    assert.ok(offset >= 0 && stop > offset);
    return source.slice(offset, stop);
}

test('only local routine tool-free requests correlate thinker, implementer and observer', async () => {
    const env = { JEAN_SWEEP_PHASE3A: '1', SYSTEM_ONE_URL: 'http://classifier.invalid' };
    const records = [];
    const log = line => records.push(JSON.parse(line));
    const trace = createPhase3('sweep', env, undefined, log);
    const reply = 'Sufficiently long fixture model response for the client.';
    let payload, turns = 0;
    const send = runInNewContext('(' + segment('jean_sre_sweep', 'async function sendToAgent(', '\n}') + '\n})', {
        AGENT_URL: 'http://localhost', process: { env }, URL, AbortController, setTimeout, clearTimeout,
        createPhase3, inferenceReviewParkMs: () => 0, randomUUID: () => 'cid', sanitizeRepetitiveReply: x => x,
        fetch: async (_, { body }) => { payload = JSON.parse(body); return Response.json({ reply }); }
    });
    const handle = runInNewContext(segment('harness', "app.post('/chat',", '// Direct MCP tool calling'), {
        app: { post: (_, auth, handler) => handler }, process: { env }, requireJeanAuth() {},
        withInferenceWorkload, chatTurn() { turns++; return reply; },
        createPhase3: (s, flags, id) => createPhase3(s, flags, id, log)
    });
    const chat = (body, remoteAddress = '::1') => handle({ socket: { remoteAddress }, body }, {
        json: value => assert.equal(value.reply, reply)
    });
    for (const stage of ['thinker', 'implementer']) {
        assert.equal(await send('private', { noTools: true, stage, trace }), reply);
        assert.equal(payload.phase3Id, trace.id);
        assert.equal(payload.phase3Stage, stage);
        await chat(payload);
    }
    await chat(payload, '192.0.2.3');
    for (const fields of [{ phase3Id: 'private' }, { phase3Stage: 'review' }, { noTools: false },
        { sweepWorkload: 'emergency' }, { sweepWorkload: 'interactive' }]) await chat({ ...payload, ...fields });
    assert.equal(turns, 8);
    for (const extra of [{ emergency: true }, { stage: 'invalid' }, { noTools: false }, { trace: null }]) {
        await send('private', { noTools: true, stage: 'thinker', trace, ...extra });
        assert.equal(payload.phase3Id, undefined);
        assert.equal(payload.phase3Stage, undefined);
    }
    const observe = createSweepShadow({ env, log: () => {}, systemOneFn: () => ({ ok: true,
        answers: { evidence: { choice: 'insufficient', probabilities: { insufficient: 1 } } } }) });
    observe({ trace, cycle: 2, thinkerReply: '### HYPOTHESIS\nprivate',
        dispatched: [{ status: 'completed', output: 'private' }] });
    await nextTurn();
    assert.deepEqual(records.map(e => e.stage), ['thinker', 'implementer', 'proposal']);
    assert.ok(records.every(e => e.id === trace.id));
    assert.equal(records[2].route, 'collect');
    assert.doesNotMatch(JSON.stringify(records), /private/);
});

test('code implementer measures exact reuse before applying, excluding final synthesis', () => {
    const item = { status: 'completed', riskClass: 'L2', command: 'inspect', output: 'private'.repeat(100) };
    const run = (a, b, final = false) => {
        const events = [];
        const trace = createPhase3('sweep', { JEAN_SWEEP_PHASE3A: a, JEAN_SWEEP_PHASE3B: b },
            undefined, line => events.push(JSON.parse(line)));
        const input = runInNewContext(segment('jean_sre_sweep', 'let evidence = dispatched;',
            'const implementerReply = await sendToAgent') + '\nimplementerPrompt', {
            compactEvidence, buildImplementerPrompt, dispatched: [item, item], trace, isSynthesisPhase: final,
            thinkerReply: 'analysis', parsedIntents: [], inflight: { block: '' }, targetProject: 'fixture',
            phase: final ? '2_MASTER_BACKLOG' : 'audit', phaseNum: 1, totalPhases: 2, implementerGroundTruth: ''
        });
        return { input, events };
    };
    const off = run('0', '1'), measure = run('1', '0'), apply = run('1', '1');
    assert.deepEqual(off.events, []);
    assert.equal(measure.input, off.input);
    assert.equal(measure.events[0].applied, false);
    assert.equal(apply.events[0].applied, true);
    assert.equal(off.input.length - apply.input.length, measure.events[0].savedChars);
    assert.equal(apply.input.split(item.output).length, 2);
    assert.deepEqual(run('1', '1', true), run('0', '0', true));
});

test('GitHub preserves coverage, publication and referee authority across modes', async t => {
    const keys = ['JEAN_PR_PHASE3A', 'JEAN_PR_PHASE3B', 'JEAN_REVIEW_ACTIVITY_URL', 'JEAN_PR_REFEREE_MODE'];
    for (const key of keys) {
        const previous = process.env[key];
        t.after(() => { if (previous === undefined) delete process.env[key]; else process.env[key] = previous; });
    }
    process.env.JEAN_REVIEW_ACTIVITY_URL = '';
    process.env.JEAN_PR_REFEREE_MODE = 'chat';
    const records = [];
    t.mock.method(console, 'error', line => { if (String(line).includes('jean_phase3')) records.push(JSON.parse(line)); });
    async function run(a, b, { dryRun = false, file = 'README.md' } = {}) {
        process.env.JEAN_PR_PHASE3A = a;
        process.env.JEAN_PR_PHASE3B = b;
        const inputs = [], posts = [];
        let shadowCalls = 0;
        const title = 'Private fixture';
        const pr = { number: 13, title, body: title, changed_files: 1, head: { sha: 'a'.repeat(40) },
            base: { ref: 'main', sha: 'b'.repeat(40), repo: { private: true } } };
        const source = 'return args.value;';
        const diff = ['diff --git a/' + file + ' b/' + file, '--- a/' + file, '+++ b/' + file,
            '@@ -0,0 +1,1 @@', '+' + source, ''].join('\n');
        const offset = records.length;
        const { data } = await reviewPullRequest({
            repoSlug: 'Acme/Platform', prNumber: 13, dryRun,
            authProvider: { resolveForRepo: async () => ({ token: 'fixture', mode: 'app' }) },
            fetchImpl: async (url, init) => {
                if (url.endsWith('/pulls/13')) return init.headers.Accept.includes('diff') ? new Response(diff) : Response.json(pr);
                if (url.includes('/contents/' + file)) return new Response(source);
                if (url.includes('/contents/')) return new Response('', { status: 404 });
                assert.ok(url.endsWith('/reviews') || url.includes('/statuses/'));
                posts.push(JSON.parse(init.body));
                return Response.json({ id: 9 }, { status: 201 });
            },
            chatJsonFn: async (system, input) => {
                inputs.push(input);
                if (system.startsWith('Independently')) return { file, line: 1, verdict: 'confirmed',
                    quote: source, failurePath: 'Missing args throws.', reason: 'Missing argument', counterevidence: 'No guard.' };
                return { findings: file === 'README.md' ? [] : [{ file, line: 1, severity: 'WARNING',
                    rule: 'fixture', description: 'Missing argument', trigger: 'call without args' }] };
            },
            observePrShadow: createPrShadow({ env: { ...process.env, JEAN_PR_D3_SHADOW: '1',
                SYSTEM_ONE_URL: 'http://classifier.invalid' }, log: () => {}, systemOneFn: () => { shadowCalls++; } })
        });
        await nextTurn();
        assert.equal(shadowCalls, 0);
        const events = records.slice(offset);
        assert.doesNotMatch(JSON.stringify(events), /Private fixture|README|args|Platform/);
        assert.doesNotMatch(JSON.stringify({ posts, data }), /phase3/i);
        assert.equal(inputs.length, file === 'README.md' ? 1 : 2);
        return { data, posts, inputs, events };
    }
    const off = await run('0', '1'), a = await run('1', '0'), b = await run('1', '1');
    assert.deepEqual(off.events, []);
    assert.deepEqual(a.inputs, off.inputs);
    assert.deepEqual(a.posts, off.posts);
    assert.deepEqual(b.posts, off.posts);
    assert.deepEqual(b.data, off.data);
    assert.equal(b.inputs[0].length, off.inputs[0].length - 'Private fixture'.length);
    for (const review of [a, b]) {
        assert.equal(review.events.find(e => e.stage === 'window').applied, review === b);
        assert.ok(review.events.some(e => e.stage === 'proposal'));
        assert.ok(review.events.some(e => e.stage === 'review'));
        assert.equal(new Set(review.events.map(e => e.id)).size, 1);
    }
    const dry = await run('1', '1', { dryRun: true });
    assert.deepEqual(dry.events, []);
    assert.deepEqual(dry.posts, []);
    assert.deepEqual(dry.inputs, off.inputs);
    const code = await run('1', '1', { file: 'app.js' });
    assert.equal(code.events[0].applied, false);
    assert.equal(code.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(code.data.reviewEvent, 'REQUEST_CHANGES');
});
