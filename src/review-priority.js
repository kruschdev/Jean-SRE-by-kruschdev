import { readFileSync } from 'node:fs';
import { parseEnv } from 'node:util';
import { createPgPool } from '@krusch/toolkit/pg';

const HEARTBEAT_SQL = "SELECT set_config('application_name', 'jean-pr-review-active-v1', false)";
const ACTIVITY_SQL = `
    SELECT EXISTS (
        SELECT 1 FROM pg_stat_activity
        WHERE datname = current_database()
          AND usename = current_user
          AND application_name = 'jean-pr-review-active-v1'
          AND state_change > clock_timestamp() - interval '45 seconds'
    ) AS busy`;

// Limit the actual pg query and separately bound the caller's wait, including
// pool acquisition or shutdown. Scheduling failures must never fail a review.
function query(db, text) {
    return db.query({ text, query_timeout: 1800 });
}

async function bounded(operation) {
    let timer;
    try {
        return await Promise.race([
            operation(),
            new Promise(resolve => { timer = setTimeout(resolve, 2000); }),
        ]);
    } catch {
        return undefined;
    } finally {
        clearTimeout(timer);
    }
}

// The host-side reviewer can reuse Jean's existing credentials without exporting
// the project environment to the process or duplicating it in a service file.
function activityUrl(readEnv) {
    if (process.env.JEAN_REVIEW_ACTIVITY_URL !== undefined) return process.env.JEAN_REVIEW_ACTIVITY_URL;
    const host = process.env.JEAN_REVIEW_ACTIVITY_HOST?.trim().toLowerCase();
    if (!host || host.length > 253 || URL.parse(`http://${host}`)?.hostname !== host) return null;
    if (!host.startsWith('[') && !host.split('.').every(label => /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/.test(label))) {
        return null;
    }
    try {
        const { DBOS_DATABASE_URL } = parseEnv(readEnv(new URL('../.env', import.meta.url), 'utf8'));
        const db = URL.parse(DBOS_DATABASE_URL);
        if (!db?.hostname || !['postgres:', 'postgresql:'].includes(db.protocol) ||
            db.searchParams.has('host') || db.searchParams.has('hostaddr')) return null;
        db.hostname = host;
        return db.hostname === host ? db.href : null;
    } catch {
        return null;
    }
}

/** Advertise one review on a dedicated session until the returned release function is called. */
export async function beginReviewActivity({
    readEnv = readFileSync, url = activityUrl(readEnv), createPool = createPgPool, heartbeatMs = 10_000,
} = {}) {
    if (typeof url !== 'string' || !url.trim()) return async () => {};
    let db;
    let released = false;
    let sending = false;
    function pulse() {
        if (released || sending) return;
        sending = true;
        return bounded(async () => {
            try {
                db ??= createPool(url, { max: 1, connectionTimeoutMillis: 1500, logger: {} });
                await query(db, HEARTBEAT_SQL);
            } finally {
                // A caller deadline does not mean the underlying query has settled.
                sending = false;
            }
        });
    }

    await pulse();
    // Keep the pulse interval below the freshness window even for invalid overrides.
    const validInterval = Number.isInteger(heartbeatMs) && heartbeatMs > 0 && heartbeatMs < 45_000;
    const timer = setInterval(pulse, validInterval ? heartbeatMs : 10_000);
    timer.unref?.();
    return async function release() {
        if (released) return;
        released = true;
        clearInterval(timer);
        if (db) await bounded(() => db.close());
    };
}

/** Yield routine work only on positive, fresh evidence from Jean's database and user. */
export async function reviewActive(db) {
    if (!db) return false;
    const result = await bounded(() => query(db, ACTIVITY_SQL));
    return result?.rows?.[0]?.busy === true;
}
