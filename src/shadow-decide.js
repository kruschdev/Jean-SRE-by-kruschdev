import { createHash } from 'node:crypto';
import { createInferenceTimer, withInferenceWorkload } from '@krusch/toolkit/inference-scheduler';
import { envInt } from '@krusch/toolkit/config';
import { systemOne } from '@krusch/toolkit/decide';

const DEFAULT_TIMEOUT_MS = 180_000;
const MAX_TIMEOUT_MS = 240_000;
const TIMEOUT = Symbol('timeout');
const STALE = Symbol('stale');
const classifications = new Map();

// Keep every evidence check fresh, including mixed batches. Only the digest
// and validated labels survive an observation, never the state or questions.
function cacheKey(state, questions, options = {}) {
    if (options.systemOneFn !== undefined || options.fetchImpl !== undefined ||
        Object.keys(questions).some(name => !['duplication', 'convergence'].includes(name))) return;
    const { endpoint = process.env.SYSTEM_ONE_URL } = options;
    if (endpoint !== undefined && typeof endpoint !== 'string') return;
    return createHash('sha256').update(JSON.stringify([
        endpoint, process.env.SYSTEM_ONE_MODEL, state, questions
    ])).digest('hex');
}

function remember(key, decisions) {
    classifications.delete(key);
    if (classifications.size >= 32) classifications.delete(classifications.keys().next().value);
    classifications.set(key, { expires: performance.now() + 60_000, decisions: structuredClone(decisions) });
}

function configuredTimeout() {
    const value = envInt('JEAN_D3_SHADOW_TIMEOUT_MS', null, DEFAULT_TIMEOUT_MS);
    return Number.isSafeInteger(value) && value > 0 ? value : DEFAULT_TIMEOUT_MS;
}

function isRecord(value) {
    return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// The question builder owns the vocabulary. Only publish complete, validated batches.
function readDecisions(questions, response) {
    const answers = response?.answers;
    if (response?.ok !== true || !isRecord(answers) ||
        Object.keys(answers).length !== Object.keys(questions).length) return null;

    const decisions = {};
    for (const [name, { criteria }] of Object.entries(questions)) {
        if (!Object.hasOwn(answers, name) || !isRecord(answers[name])) return null;
        const { choice, probabilities, type } = answers[name];
        if (type !== undefined && type !== 'choice') return null;
        if (typeof choice !== 'string' || !Object.hasOwn(criteria, choice) ||
            !isRecord(probabilities) || !Object.hasOwn(probabilities, choice)) return null;
        const confidence = probabilities[choice];
        if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) return null;
        decisions[name] = { choice, confidence };
    }
    return decisions;
}

/** Observe one D3 batch without exposing request text, model metadata or transport errors. */
export async function decideShadow(request, options = {}) {
    const started = performance.now();
    const finish = (summary, decisions = {}) => ({
        ok: summary === 'classified',
        tool: 'jean_sweep_shadow',
        actionType: 'observe',
        summary,
        data: { latencyMs: Math.round(performance.now() - started), decisions }
    });
    let timer;
    try {
        const { state, questions } = request ?? {};
        if (typeof state !== 'string' || !state || !isRecord(questions) ||
            !Object.keys(questions).length || Object.values(questions).some(question =>
                question?.type !== 'choice' || !isRecord(question.criteria))) return finish('invalid');

        const { systemOneFn = systemOne, endpoint, timeoutMs = configuredTimeout() } = options ?? {};
        if (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0) return finish('invalid');
        const budget = Math.min(timeoutMs, MAX_TIMEOUT_MS);
        const key = cacheKey(state, questions, options ?? {});
        const cached = key && classifications.get(key);
        if (cached && cached.expires > started) return finish('classified', structuredClone(cached.decisions));
        const original = JSON.stringify(questions);
        let wasParked = false;
        const current = () => {
            if (!wasParked) return true;
            try {
                return request.state === state && JSON.stringify(request.questions) === original &&
                    (options?.isCurrent === undefined || options.isCurrent() === true);
            } catch {
                return false;
            }
        };
        // Keep a watchdog for injected adapters that ignore their deadline.
        const controller = new AbortController();
        const watchdog = Promise.withResolvers();
        const stop = reason => {
            watchdog.resolve(reason);
            controller.abort();
        };
        timer = createInferenceTimer(budget, () => stop(TIMEOUT));
        const onReviewPause = paused => {
            timer.setPaused(paused);
            if (paused) wasParked = true;
            else if (!current()) stop(STALE);
        };
        const response = await Promise.race([
            watchdog.promise,
            withInferenceWorkload('background', () =>
                systemOneFn({ state, questions, endpoint, timeoutMs: budget }),
            { onReviewPause, signal: controller.signal })
        ]);
        if (response === TIMEOUT) return finish('timeout');
        if (response === STALE || !current()) return finish('stale');
        const decisions = readDecisions(questions, response);
        if (key && decisions && key === cacheKey(state, questions, options ?? {})) remember(key, decisions);
        return decisions ? finish('classified', decisions) : finish('invalid');
    } catch (error) {
        if (error?.name === 'AbortError' || error?.name === 'TimeoutError') return finish('timeout');
        if (error instanceof SyntaxError || error?.message === 'System One response missing required "answers" object') {
            return finish('invalid');
        }
        return finish('unavailable');
    } finally {
        timer?.clear();
    }
}
