import { envInt } from '@krusch/toolkit/config';
import { systemOne } from '@krusch/toolkit/decide';

const DEFAULT_TIMEOUT_MS = 180_000;
const MAX_TIMEOUT_MS = 240_000;
const TIMEOUT = Symbol('timeout');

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
        // systemOne aborts the fetch. Also release the observer if an adapter ignores its deadline.
        const response = await Promise.race([
            systemOneFn({ state, questions, endpoint, timeoutMs: budget }),
            new Promise(resolve => { timer = setTimeout(resolve, budget, TIMEOUT); })
        ]);
        if (response === TIMEOUT) return finish('timeout');
        const decisions = readDecisions(questions, response);
        return decisions ? finish('classified', decisions) : finish('invalid');
    } catch (error) {
        if (error?.name === 'AbortError' || error?.name === 'TimeoutError') return finish('timeout');
        if (error instanceof SyntaxError || error?.message === 'System One response missing required "answers" object') {
            return finish('invalid');
        }
        return finish('unavailable');
    } finally {
        clearTimeout(timer);
    }
}
