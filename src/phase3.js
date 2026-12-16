import { randomUUID } from 'node:crypto';
import { withInferenceWorkload } from '@krusch/toolkit/inference-scheduler';

const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const stages = ['thinker', 'implementer', 'window', 'referee', 'shadow', 'proposal', 'review'];
const counts = ['index', 'inputChars', 'savedChars', 'findings', 'windows', 'reusedWindows',
    'reusedChecks', 'retries', 'failedWindows', 'omitted', 'eligible', 'candidates', 'latencyMs'];
const enums = {
    route: ['full', 'compact', 'reuse', 'group', 'collect'],
    summary: ['classified', 'counts_only', 'stale', 'invalid', 'unavailable', 'timeout', 'busy', 'disabled', 'skipped'],
    verdict: ['APPROVED', 'COMMENT', 'CHANGES_REQUESTED', 'INCOMPLETE']
};
const outcomes = ['ok', 'error', 'QUEUE_ABORTED', 'QUEUE_TIMEOUT', 'QUEUE_FULL', 'SCHEDULER_UNAVAILABLE'];
const choices = {
    sweep: {
        evidence: ['supports', 'contradicts', 'insufficient'],
        duplication: ['duplicate', 'follow_up', 'novel', 'uncertain'],
        convergence: ['progress', 'stalled', 'resolved', 'uncertain']
    },
    github: { duplication: ['duplicate', 'distinct', 'uncertain'] }
};

function count(value) {
    return Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function proposal(surface, result) {
    const { summary, data } = result ?? {};
    const fields = {
        summary: enums.summary.includes(summary) ? summary : 'invalid',
        latencyMs: count(data?.latencyMs), decisions: {}, route: 'full', applied: false
    };
    const answers = data?.decisions;
    if (summary !== 'classified' || !answers || typeof answers !== 'object' || Array.isArray(answers)) return fields;
    // A batch can legitimately omit questions. Never suggest a shortcut on mixed confidence.
    let certain = true;
    for (const [name, labels] of Object.entries(choices[surface])) {
        if (!Object.hasOwn(answers, name)) continue;
        const { choice, confidence } = answers[name] ?? {};
        if (!labels.includes(choice) || !Number.isFinite(confidence) || confidence < 0 || confidence > 1) continue;
        fields.decisions[name] = { choice, confidence };
        if (confidence < 0.9 || choice === 'uncertain') certain = false;
    }
    if (certain && Object.keys(answers).length === Object.keys(fields.decisions).length) {
        if (fields.decisions.evidence?.choice === 'insufficient') fields.route = 'collect';
        else if (fields.decisions.duplication?.choice === 'duplicate') fields.route = 'group';
    }
    return fields;
}

/** One ephemeral correlation ID per routine cycle or review. Observations never drive dispatch. */
export function createPhase3(surface, env = process.env, id = undefined, log = console.error) {
    const prefix = surface === 'sweep' ? 'JEAN_SWEEP' : surface === 'github' ? 'JEAN_PR' : null;
    if (!prefix || env?.[prefix + '_PHASE3A'] !== '1') return null;
    if (id === undefined) id = randomUUID();
    if (typeof id !== 'string' || !uuid.test(id)) return null;
    const apply = env[prefix + '_PHASE3B'] === '1';

    function emit(stage, select) {
        if (!stages.includes(stage)) return;
        try {
            const line = JSON.stringify({ event: 'jean_phase3', surface, id, atMs: Date.now(), stage, apply, ...select() });
            Promise.resolve(log(line)).catch(() => {});
        } catch { /* Invalid telemetry or a failed sink must never interrupt work. */ }
    }

    return {
        id, apply,
        measure(stage, fn, index) {
            if (!stages.includes(stage)) return fn();
            return withInferenceWorkload(stage === 'shadow' ? 'background' : surface, fn, {
                onMetrics({ resource, waitMs, runMs, parkedMs, outcome, aged }) {
                    if (!['d3', 'qwen4'].includes(resource) || !outcomes.includes(outcome)) return;
                    emit(stage, () => ({
                        resource, outcome, waitMs: count(waitMs), runMs: count(runMs),
                        parkedMs: count(parkedMs ?? 0), aged: aged === true, index: count(index)
                    }));
                }
            });
        },
        record(stage, fields = {}) {
            emit(stage, () => {
                const safe = {};
                for (const key of counts) safe[key] = count(fields[key]);
                for (const key of ['partial', 'pendingWork', 'applied']) {
                    const value = fields[key];
                    if (typeof value === 'boolean') safe[key] = value;
                }
                for (const [key, allowed] of Object.entries(enums)) {
                    const value = fields[key];
                    if (allowed.includes(value)) safe[key] = value;
                }
                return safe;
            });
        },
        decision(result) {
            emit('proposal', () => proposal(surface, result));
        }
    };
}
