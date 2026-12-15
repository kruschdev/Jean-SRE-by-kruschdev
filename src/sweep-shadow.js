import { buildShadowRequest } from './shadow-questions.js';
import { decideShadow } from './shadow-decide.js';

function shadowEndpoint(env) {
    const setting = String(env.JEAN_D3_SHADOW ?? '').trim().toLowerCase();
    if (setting === '0' || setting === 'false') return null;
    const urls = String(env.SYSTEM_ONE_URL ?? '').trim() ||
        (setting === '1' ? String(env.LLAMA_FIRST_CHAIR_URL ?? '') : '');
    // An empty URL list would otherwise trigger the toolkit's localhost default.
    const endpoint = urls.split(',').map(value => value.trim()).find(Boolean);
    const parsed = endpoint && URL.parse(endpoint);
    return ['http:', 'https:'].includes(parsed?.protocol) ? endpoint : null;
}

/**
 * Create one observer per sweep loop. Busy cycles are dropped, never queued.
 * Only the cycle number and the validated decision envelope reach telemetry.
 */
export function createSweepShadow({ env = process.env, systemOneFn, log = console.log } = {}) {
    const endpoint = shadowEndpoint(env);
    let busy = false;
    let superseded = false;

    async function classify(input) {
        try {
            const { cycle } = input;
            if (!Number.isSafeInteger(cycle)) return;
            const request = buildShadowRequest(input);
            if (!request) return;
            // Rebuild only the bounded evidence the classifier actually saw.
            const isCurrent = () => !superseded && input.cycle === cycle &&
                buildShadowRequest(input)?.state === request.state;
            const result = await decideShadow(request, { endpoint, systemOneFn, isCurrent });
            await log(JSON.stringify({ cycle, mode: 'shadow', ...result }));
        } catch {
            // A malformed observation or failed log sink must never interrupt the sweep.
        } finally {
            busy = false;
        }
    }

    return function observe(input) {
        if (!endpoint || !input) return;
        if (busy) {
            try {
                if (!superseded && Number.isSafeInteger(input.cycle) && buildShadowRequest(input)) superseded = true;
            } catch { /* Ignore malformed observations. */ }
            return;
        }
        superseded = false;
        busy = true;
        void classify(input);
    };
}
