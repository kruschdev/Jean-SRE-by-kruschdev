import { createPhase3 } from './phase3.js';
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
 * Phase 3 proposals are separate from the legacy cycle and decision envelope.
 */
export function createSweepShadow({ env = process.env, systemOneFn, log = console.log } = {}) {
    const endpoint = shadowEndpoint(env);
    let busy = false;
    let superseded = false;

    async function classify(input, trace) {
        try {
            const { cycle } = input;
            if (!Number.isSafeInteger(cycle)) return trace?.decision({ summary: 'invalid' });
            const request = buildShadowRequest(input);
            if (!request) return trace?.decision({ summary: 'skipped' });
            // Rebuild only the bounded evidence the classifier actually saw.
            const isCurrent = () => !superseded && input.cycle === cycle &&
                buildShadowRequest(input)?.state === request.state;
            const run = () => decideShadow(request, { endpoint, systemOneFn, isCurrent });
            const result = await (trace ? trace.measure('shadow', run) : run());
            trace?.decision(result);
            await log(JSON.stringify({ cycle, mode: 'shadow', ...result }));
        } catch {
            // A malformed observation or failed log sink must never interrupt the sweep.
        } finally {
            busy = false;
        }
    }

    return function observe(input) {
        if (!input) return;
        // Explicit null opts emergencies out of correlation, preserving existing shadow behavior.
        let trace;
        try {
            if (env.JEAN_SWEEP_PHASE3A === '1') {
                const candidate = input.trace;
                if (candidate === undefined) trace = createPhase3('sweep', env, undefined, log);
                else if (typeof candidate?.measure === 'function' && typeof candidate.decision === 'function') trace = candidate;
            }
        } catch { /* Correlation is optional. */ }
        if (!endpoint) return trace?.decision({ summary: 'disabled' });
        if (busy) {
            try {
                if (!superseded && Number.isSafeInteger(input.cycle) && buildShadowRequest(input)) superseded = true;
            } catch { /* Ignore malformed observations. */ }
            return trace?.decision({ summary: 'busy' });
        }
        superseded = false;
        busy = true;
        void classify(input, trace);
    };
}
