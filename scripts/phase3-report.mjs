// Pipe Jean logs to stdin. Recorded Qwen runtime is correlated cost, never avoided work.
const summaries = ['classified', 'counts_only', 'stale', 'invalid', 'unavailable', 'timeout', 'busy', 'disabled', 'skipped'];
const outcomes = ['ok', 'error', 'QUEUE_ABORTED', 'QUEUE_TIMEOUT', 'QUEUE_FULL', 'SCHEDULER_UNAVAILABLE'];
const routes = ['full', 'compact', 'reuse', 'group', 'collect'];
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const traces = new Map();
let oversizedLines = 0;
let overLimitRows = 0;

function surfaceReport(qwenRunMsByStage) {
    const resource = () => ({ attempts: 0, failures: 0, waitMs: 0, parkedMs: 0, runMs: 0 });
    const route = () => ({ proposals: 0, qwenRunMs: 0, primaryQwenRunMs: 0, noQwenMetrics: 0,
        estimatedBeforeSubmission: 0, estimatedAtOrAfterSubmission: 0, unknownTiming: 0 });
    return {
        traces: 0, withoutProposal: 0, withoutQwenMetrics: 0, qwenRunMsByStage,
        shadow: Object.fromEntries(summaries.map(key => [key, 0])),
        routes: Object.fromEntries(routes.map(key => [key, route()])),
        resources: { d3: resource(), qwen4: resource() },
        compact: { candidateChars: 0, appliedChars: 0 }
    };
}
const report = {
    github: {
        ...surfaceReport({ window: 0, referee: 0 }),
        metadata: { candidates: 0, eligible: 0 },
        reviews: { total: 0, completed: 0, partial: 0, pendingWork: 0, windows: 0,
            reusedWindows: 0, reusedChecks: 0, failedWindows: 0, retries: 0 }
    },
    sweep: surfaceReport({ thinker: 0, implementer: 0 })
};
const bounded = value => Number.isSafeInteger(value) && value >= 0 && value <= 2_147_483_647;

function parse(line) {
    // Accept timestamp/service prefixes and one layer of Docker or journald JSON.
    const json = text => JSON.parse(text.slice(text.indexOf('{')));
    try {
        const row = json(line);
        const message = row.log ?? row.MESSAGE;
        return typeof message === 'string' ? json(message) : row;
    } catch {
        return null;
    }
}

function coverage(row, trace) {
    const { metadata, reviews } = trace.totals;
    if (row.stage === 'shadow' && !trace.sampled && bounded(row.candidates) && row.candidates <= 6
        && bounded(row.eligible) && row.eligible <= row.candidates) {
        trace.sampled = true;
        metadata.candidates += row.candidates;
        metadata.eligible += row.eligible;
    }
    if (row.stage !== 'review' || trace.reviewed
        || !['APPROVED', 'COMMENT', 'CHANGES_REQUESTED', 'INCOMPLETE'].includes(row.verdict)) return;
    trace.reviewed = true;
    reviews.total++;
    if (row.partial === true) reviews.partial++;
    if (row.pendingWork === true) reviews.pendingWork++;
    if (row.partial === false && row.pendingWork === false && row.verdict !== 'INCOMPLETE') reviews.completed++;
    for (const key of ['windows', 'reusedWindows', 'reusedChecks', 'failedWindows', 'retries']) {
        if (bounded(row[key])) reviews[key] += row[key];
    }
}

function observe(row) {
    if (row?.event !== 'jean_phase3' || !['github', 'sweep'].includes(row.surface)
        || typeof row.id !== 'string' || !uuid.test(row.id)) return;
    const github = row.surface === 'github';
    const primary = github ? 'window' : 'implementer';
    if (![primary, 'shadow', 'proposal', ...(github ? ['review', 'referee'] : ['thinker'])].includes(row.stage)) return;
    const key = row.surface + row.id;
    if (!traces.has(key) && traces.size >= 10000) {
        overLimitRows++;
        return;
    }
    const totals = report[row.surface];
    const trace = traces.get(key) ?? { totals };
    traces.set(key, trace);
    if (github) coverage(row, trace);
    const at = Number.isSafeInteger(row.atMs) && row.atMs >= 0 ? row.atMs : undefined;
    if (row.stage === 'proposal' || row.stage === 'shadow') {
        if (summaries.includes(row.summary) && (row.stage === 'proposal' || !trace.summary)) trace.summary = row.summary;
        if (row.stage === 'proposal' && routes.includes(row.route)) {
            trace.route = row.route;
            trace.proposedAt = at;
        }
    }
    if (row.stage === primary && bounded(row.savedChars)) {
        totals.compact.candidateChars += row.savedChars;
        if (row.applied === true) totals.compact.appliedChars += row.savedChars;
    }
    measureCost(row, trace, primary, at);
}

function measureCost(row, trace, primary, at) {
    const { totals } = trace;
    if (!['qwen4', 'd3'].includes(row.resource) || !outcomes.includes(row.outcome)) return;
    const cost = totals.resources[row.resource];
    cost.attempts++;
    if (row.outcome !== 'ok') cost.failures++;
    for (const field of ['runMs', 'waitMs', 'parkedMs']) if (bounded(row[field])) cost[field] += row[field];
    if (row.resource !== 'qwen4' || !bounded(row.runMs)) return;
    trace.qwenRunMs = (trace.qwenRunMs ?? 0) + row.runMs;
    const byStage = totals.qwenRunMsByStage;
    if (Object.hasOwn(byStage, row.stage)) byStage[row.stage] += row.runMs;
    if (row.stage !== primary) return;
    trace.primaryQwenRunMs = (trace.primaryQwenRunMs ?? 0) + row.runMs;
    if (at !== undefined && bounded(row.waitMs)) {
        // Scheduler waitMs already includes parkedMs.
        trace.first = Math.min(trace.first ?? Infinity, at - row.waitMs - row.runMs);
    }
}

function finish({ totals, qwenRunMs, primaryQwenRunMs, summary, route, first, proposedAt }) {
    totals.traces++;
    if (qwenRunMs === undefined) totals.withoutQwenMetrics++;
    if (summary) totals.shadow[summary]++;
    if (!route) {
        totals.withoutProposal++;
        return;
    }
    const group = totals.routes[route];
    group.proposals++;
    group.primaryQwenRunMs += primaryQwenRunMs ?? 0;
    if (qwenRunMs === undefined) group.noQwenMetrics++;
    else group.qwenRunMs += qwenRunMs;
    if (first === undefined || proposedAt === undefined) group.unknownTiming++;
    else if (proposedAt < first) group.estimatedBeforeSubmission++;
    else group.estimatedAtOrAfterSubmission++;
}

// Discard oversized records until newline without buffering an unbounded input line.
let line = '';
for await (const chunk of process.stdin.setEncoding('utf8')) {
    const parts = chunk.split('\n');
    for (const [index, part] of parts.entries()) {
        if (line !== null && line.length + part.length > 8192) {
            oversizedLines++;
            line = null;
        }
        if (line !== null) line += part;
        if (index < parts.length - 1) {
            if (line) observe(parse(line));
            line = '';
        }
    }
}
if (line) observe(parse(line));
for (const trace of traces.values()) finish(trace);
console.log(JSON.stringify({ ...report, oversizedLines, overLimitRows }));
