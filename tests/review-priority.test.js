import assert from 'node:assert/strict';
import test from 'node:test';
import { setImmediate as flush } from 'node:timers/promises';
import { beginReviewActivity, reviewActive } from '../src/review-priority.js';
import { waitForReview } from '../src/jean_sre_sweep.js';

const url = 'postgres:///example';

function mockClock(t) {
    t.mock.timers.enable({ apis: ['setInterval', 'setTimeout'] });
    return async ms => {
        t.mock.timers.tick(ms);
        await flush();
    };
}

test('without an activity URL a review never opens a connection', async () => {
    let opens = 0;
    const release = await beginReviewActivity({ url: '   ', createPool: () => { opens++; } });
    await release();
    assert.equal(opens, 0);
});

test('host fallback changes only the database hostname and honors explicit opt-out', async t => {
    for (const key of ['JEAN_REVIEW_ACTIVITY_URL', 'JEAN_REVIEW_ACTIVITY_HOST']) {
        const previous = process.env[key];
        delete process.env[key];
        t.after(() => {
            if (previous === undefined) delete process.env[key];
            else process.env[key] = previous;
        });
    }
    const connections = [];
    const createPool = connection => {
        connections.push(connection);
        return { query: async () => {}, close: async () => {} };
    };
    let reads = 0;
    async function register(content) {
        const readEnv = () => { reads++; return content; };
        const release = await beginReviewActivity({ createPool, readEnv });
        await release();
    }
    const config = 'DBOS_DATABASE_URL=postgres://user@internal.invalid:5434/example?sslmode=require';
    await register(config);
    process.env.JEAN_REVIEW_ACTIVITY_HOST = 'user@invalid';
    await register(config);
    process.env.JEAN_REVIEW_ACTIVITY_HOST = 'review.invalid';
    process.env.JEAN_REVIEW_ACTIVITY_URL = '';
    await register(config);
    process.env.JEAN_REVIEW_ACTIVITY_URL = url;
    await register(config);
    assert.equal(reads, 0);
    assert.deepEqual(connections, [url]);

    delete process.env.JEAN_REVIEW_ACTIVITY_URL;
    await register(config);
    await register(config + '&host=elsewhere.invalid');
    await register(config + '&hostaddr=127.0.0.1');
    await register('DBOS_DATABASE_URL=https://invalid.example');
    assert.equal(reads, 4);
    assert.deepEqual(connections, [url, 'postgres://user@review.invalid:5434/example?sslmode=require']);
});

test('concurrent reviews heartbeat on independent sessions until each is released', async t => {
    const advance = mockClock(t);
    const sessions = [];
    function createPool(connection, options) {
        const session = { connection, options, pulses: [], closed: 0 };
        sessions.push(session);
        return {
            query: async sql => session.pulses.push(sql.text ?? sql),
            close: async () => { session.closed++; }
        };
    }
    const first = await beginReviewActivity({ url, createPool });
    const second = await beginReviewActivity({ url, createPool });
    assert.equal(sessions.length, 2);
    for (const session of sessions) {
        assert.equal(session.connection, url);
        assert.equal(session.options.max, 1);
        assert.equal(session.options.connectionTimeoutMillis, 1500);
        assert.equal(session.pulses.length, 1);
        assert.match(session.pulses[0], /set_config\(\s*'application_name',\s*'jean-pr-review-active-v1',\s*false\)/i);
    }
    await advance(9999);
    assert.deepEqual(sessions.map(s => s.pulses.length), [1, 1]);
    await Promise.all([first(), first()]);
    await advance(1);
    await second();
    await advance(20000);
    assert.deepEqual(sessions.map(s => s.pulses.length), [1, 2]);
    assert.deepEqual(sessions.map(s => s.closed), [1, 1]);
});

test('registration retries transient pool and query failures, tolerating failed cleanup', async t => {
    const advance = mockClock(t);
    let opens = 0;
    let pulses = 0;
    let closes = 0;
    const release = await beginReviewActivity({
        url, heartbeatMs: 25,
        createPool() {
            if (++opens === 1) throw new Error('offline');
            return {
                async query() {
                    if (++pulses === 1) throw new Error('transient outage');
                },
                async close() { closes++; throw new Error('disconnected'); }
            };
        }
    });
    await advance(25);
    await advance(25);
    await release();
    await advance(100);
    assert.equal(pulses, 2);
    assert.equal(closes, 1);
});

test('an overdue pulse cannot overlap another pulse, and a stalled close is bounded', async t => {
    const advance = mockClock(t);
    const pending = Promise.withResolvers();
    let calls = 0;
    const registration = beginReviewActivity({
        url, heartbeatMs: 25,
        createPool: () => ({
            query() { if (++calls === 1) return pending.promise; },
            close: () => new Promise(() => {})
        })
    });
    await flush();
    await advance(2000);
    const release = await registration;
    await advance(100);
    assert.equal(calls, 1);
    pending.resolve();
    await flush();
    await advance(25);
    assert.equal(calls, 2);
    const closing = release();
    await flush();
    await advance(2000);
    await closing;
    assert.equal(calls, 2);
});

test('the sweep checks only recent review sessions for its own database and user', async () => {
    let statement;
    const active = await reviewActive({ query: async sql => {
        statement = sql.text ?? sql;
        return { rows: [{ busy: true }] };
    } });
    assert.equal(active, true);
    assert.match(statement, /SELECT\s+EXISTS[\s\S]+pg_stat_activity[\s\S]+AS busy/i);
    assert.match(statement, /datname\s*=\s*current_database\(\)/i);
    assert.match(statement, /usename\s*=\s*current_user/i);
    assert.match(statement, /application_name\s*=\s*'jean-pr-review-active-v1'/i);
    assert.match(statement, /state_change[\s\S]+interval\s+'45 seconds'/i);
});

test('the sweep proceeds on absent, idle, failed or stalled activity queries', async t => {
    const advance = mockClock(t);
    assert.equal(await reviewActive(null), false);
    for (const busy of [false, 'false', undefined]) {
        assert.equal(await reviewActive({ query: async () => ({ rows: [{ busy }] }) }), false);
    }
    assert.equal(await reviewActive({ query: async () => { throw new Error('offline'); } }), false);
    const stalled = reviewActive({ query: () => new Promise(() => {}) });
    await flush();
    await advance(2000);
    assert.equal(await stalled, false);
});

test('routine work waits through an active review and logs only pause and resume', async () => {
    const delays = [];
    const logs = [];
    let polls = 0;
    const settings = {
        busy: async () => ++polls <= 3,
        sleep: async ms => delays.push(ms),
        urgent: () => false,
        signal: new AbortController().signal,
        log: message => logs.push(message)
    };
    assert.equal(await waitForReview(settings), true);
    assert.deepEqual(delays, [15000, 15000, 15000]);
    assert.equal(logs.length, 2);
    assert.notEqual(logs[0], logs[1]);
    assert.equal(await waitForReview(settings), true);
    assert.equal(logs.length, 2);
    assert.equal(delays.length, 3);
});

test('shutdown and urgent triggers interrupt deferred routine work on the next check', async () => {
    for (const reason of ['urgent', 'shutdown', 'urgent-at-clear']) {
        const shutdown = new AbortController();
        let pauses = 0;
        const proceed = await waitForReview({
            busy: async () => pauses < (reason === 'urgent-at-clear' ? 1 : 3),
            sleep: async () => {
                pauses++;
                if (reason === 'shutdown') shutdown.abort();
            },
            urgent: () => reason !== 'shutdown' && pauses > 0,
            signal: shutdown.signal,
            log: () => {}
        });
        assert.equal(proceed, false, reason);
        assert.equal(pauses, 1);
    }
});
