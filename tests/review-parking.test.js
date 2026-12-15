import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { readFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { createInferenceTimer } from '@krusch/toolkit/inference-scheduler';
import { createSweepShadow } from '../src/sweep-shadow.js';
import { createPrShadow } from '../src/pr-shadow.js';

// Exercise the actual private functions without booting either daemon.
function isolated(file, name, bindings) {
    const source = readFileSync(new URL(`../src/${file}.js`, import.meta.url), 'utf8');
    const start = source.indexOf(`async function ${name}(`);
    assert.ok(start >= 0);
    const body = source.slice(start, source.indexOf('\n}', start) + 2);
    return runInNewContext(`(${body})`, {
        AbortController, AbortSignal, URL, setTimeout, clearTimeout, setInterval, clearInterval,
        createInferenceTimer, ...bindings
    });
}

function server(t) {
    let now = 0;
    t.mock.method(performance, 'now', () => now);
    t.mock.timers.enable({ apis: ['setTimeout', 'setInterval'] });
    const task = Promise.withResolvers();
    const res = Object.assign(new EventEmitter(), {
        body: '', headers: {},
        setHeader(name, value) { this.headers[name] = value; },
        write(chunk) { this.body += chunk; },
        end(chunk) { this.write(chunk); this.writableEnded = true; }
    });
    let scope;
    const serve = isolated('harness', 'serveParkableSweep', {
        withInferenceWorkload(workload, run, options) {
            assert.equal(workload, 'sweep');
            scope = options;
            return run();
        }
    });
    const done = serve(res, () => task.promise, 900_000);
    const advance = ms => { now += ms; t.mock.timers.tick(ms); };
    return { task, res, scope, done, advance };
}

test('parked loopback sweep streams only JSON whitespace and resumes on its remaining budget', async t => {
    const { task, res, scope, done, advance } = server(t);
    assert.equal(res.headers['X-Jean-Review-Parking'], '1');
    advance(300_000);
    scope.onReviewPause(true);
    const size = res.body.length;
    advance(700_000);
    assert.ok(res.body.length > size);
    assert.match(res.body, /^\s+$/);
    scope.onReviewPause(false);
    advance(299_999);
    assert.equal(scope.signal.aborted, false);
    task.resolve('done');
    await done;
    assert.deepEqual(JSON.parse(res.body), { reply: 'done' });
    assert.equal(res.listenerCount('close'), 0);
    advance(1_000_000);
    assert.equal(scope.signal.aborted, false);
});

for (const cause of ['active deadline', 'cumulative parking cap', 'disconnect']) {
    test(`sweep harness aborts and removes listeners on ${cause}`, async t => {
        const { res, scope, done, advance } = server(t);
        advance(100_000);
        scope.onReviewPause(true);
        advance(300_000);
        scope.onReviewPause(false);
        if (cause === 'active deadline') advance(500_000);
        else {
            scope.onReviewPause(true);
            if (cause === 'disconnect') {
                res.destroyed = true;
                res.emit('close');
            } else advance(600_000);
        }
        assert.equal(scope.signal.aborted, true);
        await done;
        assert.equal(res.listenerCount('close'), 0);
        if (res.destroyed) assert.equal(res.body.trim(), '');
        else assert.ok(JSON.parse(res.body).error);
    });
}

function client(fetch, shutdownController = new AbortController(), host = 'localhost', cap = 900_000) {
    return isolated('jean_sre_sweep', 'sendToAgent', {
        AGENT_URL: `http://${host}`, shutdownController, fetch, inferenceReviewParkMs: () => cap,
        randomUUID: () => 'fixture', process: { env: {} }, sanitizeRepetitiveReply: text => text
    });
}

test('only local tool-free routine sweeps negotiate parking', async () => {
    for (const [host, noTools, emergency, cap, expected] of [
        ['localhost', true, false, 1000, true], ['127.0.0.1', true, true, 1000, false],
        ['[::1]', false, false, 1000, false], ['example.invalid', true, false, 1000, false],
        ['localhost', true, false, 0, false],
    ]) {
        let payload;
        const reply = 'The simulated sweep completed successfully.';
        const send = client(async (_, { body }) => {
            payload = JSON.parse(body);
            return Response.json({ reply });
        }, undefined, host, cap);
        assert.equal(await send('fixture', { noTools, emergency, maxRetries: 0 }), reply);
        assert.equal(payload.reviewParking, expected || undefined);
        assert.equal(payload.sweepWorkload, emergency ? 'emergency' : 'sweep');
    }
});

for (const shutdown of [true, false]) {
    test(`acknowledged sweep stops without retry on ${shutdown ? 'shutdown' : 'transport cap'}`, async t => {
        t.mock.timers.enable({ apis: ['setTimeout'] });
        const controller = new AbortController();
        const reading = Promise.withResolvers();
        const fetch = t.mock.fn(async (_, { signal }) => ({
            headers: new Headers({ 'X-Jean-Review-Parking': '1' }),
            json: () => new Promise((_, reject) => {
                signal.addEventListener('abort', () => reject(signal.reason), { once: true });
                reading.resolve(signal);
            })
        }));
        const pending = client(fetch, controller)('fixture', { noTools: true });
        const signal = await reading.promise;
        t.mock.timers.tick(600_000);
        assert.equal(signal.aborted, false);
        if (shutdown) controller.abort();
        else t.mock.timers.tick(900_000);
        assert.equal(signal.aborted, true);
        await assert.rejects(pending, { name: 'AbortError' });
        assert.equal(fetch.mock.callCount(), 1);
    });
}

// Keep both real watchdogs and the scheduler scope. Replace only PG admission.
let duringHold;
export async function withAdmission({ signal, onReviewPause }, run) {
    onReviewPause(true);
    duringHold();
    onReviewPause(false);
    signal.throwIfAborted();
    return run({ signal });
}

test('superseded parked sweep and PR observations cannot reach D3', { timeout: 3000 }, async t => {
    const original = process.env;
    process.env = { ...original, KRUSCH_INFERENCE_SCHEDULER: 'on',
        KRUSCH_INFERENCE_DATABASE_URL: 'postgresql://db.invalid/test', KRUSCH_INFERENCE_MAX_PARK_MS: '5000' };
    t.after(() => { process.env = original; });
    const hooks = registerHooks({
        resolve(name, ctx, next) {
            if (name === './inference-admission.js') return { url: import.meta.url, shortCircuit: true };
            return next(name, ctx);
        }
    });
    t.after(() => hooks.deregister());
    t.mock.method(console, 'error', () => {});
    const fetch = t.mock.method(globalThis, 'fetch', assert.fail);
    const env = { SYSTEM_ONE_URL: 'http://classifier.invalid', JEAN_PR_D3_SHADOW: '1' };
    for (const build of [createSweepShadow, createPrShadow]) {
        for (const newer of [true, false]) {
            const event = Promise.withResolvers();
            const observe = build({ env, log: line => event.resolve(JSON.parse(line)) });
            const input = build === createSweepShadow
                ? { cycle: 1, parsedIntents: [{ task: 'Check readiness' }], recentInstructions: ['Check uptime'] }
                : { audit: { coverage: { pendingWork: true }, findings: [
                    { description: 'Two rows missing' }, { description: 'One row missing' }
                ] } };
            duringHold = () => {
                if (newer) observe({ ...input, cycle: 2 });
                else if (input.audit) input.audit.findings[0].description = 'Another observation';
                else input.recentInstructions[0] = 'Changed instruction';
            };
            observe(input);
            const result = await event.promise;
            assert.equal(result.summary, 'stale');
            assert.deepEqual(result.data.decisions, {});
        }
    }
    assert.equal(fetch.mock.callCount(), 0);
});
