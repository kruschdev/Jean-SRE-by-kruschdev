/**
 * @module state-graph
 * @description Database-First Persistent Mind for Jean SRE backed by HydraDB v0.4.0 +
 * `@hydradb/selfgraph` Personalized PageRank (`strategy: "ppr"`, `contradiction: "supersede"`)
 * and `kruschdb` PostgreSQL (`ide_agent_memory`).
 *
 * Jean IS the persistent graph state; the 3 GPU chairs (`gemma4:e2b`, `qwen3-coder-30b-moe`,
 * `inkling-2-mini`) are stateless compute co-processors leased by difficulty via the Cascade Router
 * to read conclusions from — and commit new verified state transitions into — HydraDB + kruschdb.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { envOr } from '@krusch/toolkit/config';
import { okEnvelope, errorEnvelope } from '@krusch/toolkit/http';
import {
    createSecretValueMasker,
    extractSecretEnv,
} from '@krusch/toolkit/security';
import {
    createPeerWakeGuard,
    redactAndBoundSummary,
    TOOL_OUTPUT_DEFECT_CODES,
    validateToolOutputContract,
} from '@krusch/toolkit/grounded-harness';
import {
    computeRecallDelta,
    fuseHeterogeneousRecall,
} from '@krusch/toolkit/raw-rag';
import {
    MERGE_CONFLICT_REASONS,
    shapeAwareThreeWayMerge,
} from '@krusch/toolkit/memory-invalidation';
import { pool, normalizeConversationId, setBoundedMemory, getBoundedMemory } from './db.js';

export const JEAN_DEFAULT_CONFLICT_SHAPES = Object.freeze({
    CURRENT_FOCUS_OF: Object.freeze({ maxCount: 1 }),
    ACTIVE_CONCLUSION_FOR: Object.freeze({ maxCount: 1 }),
    DERIVED_BY_CHAIR: Object.freeze({ maxCount: 1 }),
});

const CREDENTIAL_ENV_KEY_RE = /SECRET|TOKEN|PASSWORD|PASSWD|KEY|AUTH|CREDENTIAL|COOKIE|WEBHOOK|DATABASE_URL|PEM|PRIVATE/i;

function filterCredentialEnv(env) {
    const out = {};
    if (!env || typeof env !== 'object') return out;
    for (const [k, v] of Object.entries(env)) {
        if (typeof v === 'string' && v.length > 0 && CREDENTIAL_ENV_KEY_RE.test(k)) {
            out[k] = v;
        }
    }
    return out;
}

function resolveJeanStateMasker(secretEnvOverride = null) {
    const secrets =
        secretEnvOverride && typeof secretEnvOverride === 'object'
            ? secretEnvOverride
            : extractSecretEnv(filterCredentialEnv({ ...loadHydraEnvFallback(), ...process.env }));
    return createSecretValueMasker(secrets);
}

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MONOREPO_HYDRASCOPE_DIR = path.resolve(__dirname, '..', '..', 'hydrascope');

let _selfGraphSdk = undefined;
let _boltHandshakePatched = false;
let _activeAdapterPromise = null;
let _activeAdapterInstance = null;
let _selfGraphTimeoutCooldownUntil = 0;
const _inMemoryTransitions = [];
const MAX_LOCAL_TRANSITIONS = 64;
const SELFGRAPH_QUERY_TIMEOUT_MS = 8_000;
const SELFGRAPH_TIMEOUT_COOLDOWN_MS = 30_000;
const BOLT_TIMEOUT_ERROR_RE = /timeout|timed out|exceeded query timeout|ETIMEDOUT/i;

function loadHydraEnvFallback() {
    const envPath = path.join(MONOREPO_HYDRASCOPE_DIR, '.env');
    const out = {};
    if (!fs.existsSync(envPath)) return out;
    try {
        for (const line of fs.readFileSync(envPath, 'utf8').split('\n')) {
            const trimmed = line.trim();
            if (!trimmed || trimmed.startsWith('#')) continue;
            const eq = trimmed.indexOf('=');
            if (eq <= 0) continue;
            const k = trimmed.slice(0, eq).trim();
            const v = trimmed
                .slice(eq + 1)
                .trim()
                .replace(/^["']|["']$/g, '');
            if (k) out[k] = v;
        }
    } catch {
        // Ignore unreadable .env fallback
    }
    return out;
}

export function isCompleteBoltHandshakeResponse(buf) {
    if (!buf || typeof buf.length !== 'number' || buf.length < 4) return false;
    // HTTP error response ("HTTP")
    if (buf[0] === 0x48 && buf[1] === 0x54 && buf[2] === 0x54 && buf[3] === 0x50) return true;
    // Standard 4-byte Bolt V1 handshake response (anything other than ProtocolVersion(255, 1))
    if (!(buf[3] === 0xff && buf[2] === 0x01)) return true;

    let pos = 4;
    let numVersions = 0;
    let gotTerminator = false;
    for (let shift = 0; shift < 5; shift++) {
        if (pos >= buf.length) return false;
        const b = buf[pos++];
        numVersions += (b & 0x7f) << (7 * shift);
        if (b < 0x80) {
            gotTerminator = true;
            break;
        }
    }
    if (!gotTerminator || numVersions < 0 || numVersions > 1024) return true;

    pos += numVersions * 4;
    if (pos >= buf.length) return false;

    for (let shift = 0; shift < 5; shift++) {
        if (pos >= buf.length) return false;
        const b = buf[pos++];
        if (b < 0x80) return true;
    }
    return true;
}

export function wrapSplitSafeBoltHandshake(origHandshake, ChannelBufferCtor = null) {
    if (typeof origHandshake !== 'function' || origHandshake._jeanSplitSafeHandshake) {
        return origHandshake;
    }
    const splitSafeBoltHandshake = function splitSafeBoltHandshake(channel, log) {
        if (!channel || typeof channel !== 'object') {
            return origHandshake(channel, log);
        }
        const proxyChannel = new Proxy(channel, {
            get(target, prop) {
                const v = Reflect.get(target, prop, target);
                return typeof v === 'function' ? v.bind(target) : v;
            },
            set(target, prop, value) {
                if (prop === 'onmessage' && typeof value === 'function') {
                    const origOnMessage = value;
                    let chunks = [];
                    let totalLen = 0;
                    let flushed = false;
                    const accumulator = (incoming) => {
                        if (flushed) {
                            origOnMessage(incoming);
                            return;
                        }
                        let raw;
                        if (Buffer.isBuffer(incoming?._buffer)) {
                            const start = typeof incoming.position === 'number' ? incoming.position : 0;
                            const end = typeof incoming.length === 'number' ? incoming.length : incoming._buffer.length;
                            raw = incoming._buffer.subarray(start, end);
                        } else if (Buffer.isBuffer(incoming) || incoming instanceof Uint8Array) {
                            raw = incoming;
                        } else {
                            flushed = true;
                            chunks = [];
                            target.onmessage = origOnMessage;
                            origOnMessage(incoming);
                            return;
                        }
                        const copy = Buffer.from(raw);
                        chunks.push(copy);
                        totalLen += copy.length;
                        const combined = chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, totalLen);
                        if (!isCompleteBoltHandshakeResponse(combined) && totalLen < 65536) {
                            return;
                        }
                        flushed = true;
                        chunks = [];
                        target.onmessage = origOnMessage;
                        const outBuf =
                            typeof ChannelBufferCtor === 'function' ? new ChannelBufferCtor(combined) : combined;
                        origOnMessage(outBuf);
                    };
                    return Reflect.set(target, prop, accumulator, target);
                }
                return Reflect.set(target, prop, value, target);
            },
        });
        return origHandshake(proxyChannel, log);
    };
    splitSafeBoltHandshake._jeanSplitSafeHandshake = true;
    return splitSafeBoltHandshake;
}

export function patchNeo4jBoltSplitHandshake() {
    if (_boltHandshakePatched) return true;
    const reqBases = [import.meta.url, path.join(MONOREPO_HYDRASCOPE_DIR, 'package.json')];
    for (const base of reqBases) {
        try {
            const req = createRequire(base);
            const handshakeMod = req('neo4j-driver-bolt-connection/lib/bolt/handshake.js');
            const boltIndexMod = req('neo4j-driver-bolt-connection/lib/bolt/index.js');
            const chanBufMod = req('neo4j-driver-bolt-connection/lib/channel/channel-buf.js');
            const ChannelBufferCtor =
                typeof chanBufMod?.default === 'function'
                    ? chanBufMod.default
                    : typeof chanBufMod === 'function'
                      ? chanBufMod
                      : null;
            if (typeof handshakeMod?.default === 'function') {
                const wrapped = wrapSplitSafeBoltHandshake(handshakeMod.default, ChannelBufferCtor);
                handshakeMod.default = wrapped;
                if (boltIndexMod?.default && typeof boltIndexMod.default === 'object') {
                    boltIndexMod.default.handshake = wrapped;
                }
                _boltHandshakePatched = true;
                return true;
            }
        } catch {
            // Try next resolution base
        }
    }
    return false;
}

async function loadSelfGraphSdk() {
    if (_selfGraphSdk !== undefined) return _selfGraphSdk;
    try {
        _selfGraphSdk = await import('@hydradb/selfgraph');
        patchNeo4jBoltSplitHandshake();
        return _selfGraphSdk;
    } catch {
        const siblingDist = path.join(
            MONOREPO_HYDRASCOPE_DIR,
            'node_modules',
            '@hydradb',
            'selfgraph',
            'dist',
            'index.js'
        );
        if (fs.existsSync(siblingDist)) {
            try {
                _selfGraphSdk = await import(pathToFileURL(siblingDist).href);
                patchNeo4jBoltSplitHandshake();
                return _selfGraphSdk;
            } catch {
                _selfGraphSdk = null;
            }
        } else {
            _selfGraphSdk = null;
        }
    }
    return _selfGraphSdk;
}

function slugifyId(raw, fallback = 'global') {
    const clean = String(raw || '')
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-+|-+$/g, '');
    return clean.slice(0, 64) || fallback;
}

/**
 * Extract target project and phase from a sweep/chat prompt when not passed explicitly.
 *
 * @param {string} promptText
 * @param {object} [hints={}]
 * @returns {{ targetProject: string, phase: string }}
 */
export function inferJeanTargetAndPhase(promptText = '', hints = {}) {
    const text = String(promptText || '');
    const explicitProj = hints.targetProject ? String(hints.targetProject).trim() : '';
    const explicitPhase = hints.phase ? String(hints.phase).trim() : '';

    // Structured sweep / companion / infra headers (checked before body fallbacks so grep outputs never hijack targetProject)
    const implHeader = text.match(/##\s*JEAN\s+SRE:\s*IMPLEMENTER\s+PHASE\s+[—–-]\s*([^\s\[]+)\s*\[([0-9A-Za-z._-]+)/i);
    const implBacklogProj =
        /##\s*JEAN\s+SRE:\s*IMPLEMENTER\s+PHASE\s*\(Final\s+Master\s+Backlog/i.test(text)
            ? text.match(/findings\s+for\s+\*\*([^*]+)\*\*/i)?.[1] ||
              text.match(/###\s*MASTER\s+BACKLOG:\s*([^\n]+)/i)?.[1]
            : null;
    const infraThinker = text.match(/##\s*JEAN:\s*INFRASTRUCTURE\s+AUDIT\s+[—–-]\s*([A-Za-z0-9_-]+)\s*\/\s*([A-Za-z0-9_-]+)/i);
    const infraSynth = text.match(/##\s*JEAN\s+SRE:\s*INFRA\s+REPORT\s+SYNTHESIS\s*\(\s*([A-Za-z0-9_-]+)\s*\/\s*([A-Za-z0-9_-]+)\s*\)/i);
    const companionThinker = text.match(/##\s*JEAN\s+SRE:\s*COMPANION\s+AUDITOR\s+[—–-]\s*([^\s\n]+)/i);
    const companionSynth = text.match(/##\s*JEAN\s+SRE:\s*COMPANION\s+AUDITOR\s+SYNTHESIS\s*\(\s*([^)\n]+)\s*\)/i);
    const isolatedProj = text.match(/\[Project\s+Isolation\s+Context:\s*([^\]]+)\]/i)?.[1];
    const isSweepHeader = /^\s*##\s*(?:🛑\s*)?JEAN\b/i.test(text);

    const infraNode = infraThinker?.[1] || infraSynth?.[1] || '';
    const infraFocus = infraThinker?.[2] || infraSynth?.[2] || '';

    const projMatch =
        explicitProj ||
        isolatedProj ||
        implHeader?.[1] ||
        implBacklogProj ||
        (infraNode ? infraNode.toLowerCase() : '') ||
        companionThinker?.[1] ||
        companionSynth?.[1] ||
        text.match(/PROJECT:\s*\*\*([^*]+)\*\*/i)?.[1] ||
        text.match(/Target Project:\s*`?([A-Za-z0-9_@./-]+)`?/i)?.[1] ||
        text.match(/INFRA MODE[^:]*:\s*([A-Za-z0-9_-]+)/i)?.[1] ||
        (!isSweepHeader ? text.match(/\bprojects\/([A-Za-z0-9_-]+)/)?.[1] : '') ||
        'fleet';

    const isSessionClose = /##\s*🛑\s*JEAN\s+SRE\s+PIPELINE:\s*SESSION\s+CLOSE/i.test(text);
    const phaseMatch =
        explicitPhase ||
        implHeader?.[2] ||
        (implBacklogProj ? '2_MASTER_BACKLOG' : '') ||
        (infraFocus ? `INFRA_${infraFocus.toUpperCase()}` : '') ||
        (companionThinker || companionSynth ? 'COMPANION_AUDIT' : '') ||
        (isSessionClose ? 'SESSION_CLOSE' : '') ||
        text.match(/CURRENT OBJECTIVE:\s*Phase\s+([0-9A-Z._-]+)/i)?.[1] ||
        text.match(/CURRENT PHASE CHECKLIST:\s*([0-9A-Z._-]+)/i)?.[1] ||
        text.match(/PHASE:\s*([0-9A-Z._-]+)/i)?.[1] ||
        text.match(/##\s*JEAN SRE:\s*([A-Z_ ]+)/i)?.[1]?.trim()?.replace(/\s+/g, '_') ||
        'INTERACTIVE_CHAT';

    return {
        targetProject: String(projMatch).trim(),
        phase: String(phaseMatch).trim(),
    };
}

/**
 * Compute deterministic difficulty `[0, 1]` for routing Jean's state transition across the 3 Chairs:
 *   - Easy (`<= 0.35` -> 3rd Chair `gemma4:e2b`): `0_ORIENTATION`, `SESSION_OPEN`, quick status/triage
 *   - Medium (`0.36 - 0.68` -> 2nd Chair `qwen3-coder-30b-moe`): Phases `1.1..1.5`, infra & companion checks, code queries
 *   - Hard (`> 0.68` -> 1st Chair `inkling-2-mini`): Phases `1.6..1.9`, `2_MASTER_BACKLOG`, emergencies, escalated synthesis
 *
 * @param {string} promptText
 * @param {object} [options={}]
 * @returns {{ complexityScore: number, difficultyBand: 'easy'|'medium'|'hard', targetProject: string, phase: string }}
 */
export function computeJeanTurnDifficulty(promptText = '', options = {}) {
    if (typeof options.complexityScore === 'number' && Number.isFinite(options.complexityScore)) {
        const clamped = Math.min(1, Math.max(0, options.complexityScore));
        const { targetProject, phase } = inferJeanTargetAndPhase(promptText, options);
        return {
            complexityScore: clamped,
            difficultyBand: clamped > 0.68 ? 'hard' : clamped > 0.35 ? 'medium' : 'easy',
            targetProject,
            phase,
        };
    }

    const text = String(promptText || '');
    const { targetProject, phase } = inferJeanTargetAndPhase(text, options);
    const upperPhase = phase.toUpperCase();

    if (options.forceArchitect === true || /EMERGENCY DIRECTIVE/i.test(text)) {
        return { complexityScore: 0.9, difficultyBand: 'hard', targetProject, phase };
    }

    // Explicit 11-phase sweep & infra difficulty bands
    if (upperPhase === '0_ORIENTATION' || upperPhase === 'SESSION_OPEN') {
        return { complexityScore: 0.24, difficultyBand: 'easy', targetProject, phase };
    }
    if (/^1\.[1-5]_/.test(upperPhase) || /INFRA|COMPANION/i.test(upperPhase)) {
        if (/lego_scout/i.test(text)) {
            return { complexityScore: 0.78, difficultyBand: 'hard', targetProject, phase };
        }
        return { complexityScore: 0.52, difficultyBand: 'medium', targetProject, phase };
    }
    if (
        /^1\.[6-9]_/.test(upperPhase) ||
        upperPhase === '2_MASTER_BACKLOG' ||
        upperPhase === 'SYNTHESIS'
    ) {
        return { complexityScore: 0.86, difficultyBand: 'hard', targetProject, phase };
    }

    // Interactive / consult prompt difficulty scoring
    if (
        /\b(?:architectur(?:e|al)|root\s*cause|multi-file|blast\s*radius|race\s*condition|deadlock|compose|pipeline|security\s*audit|adversarial|master\s*backlog)\b/i.test(
            text
        ) ||
        text.length > 5000
    ) {
        return { complexityScore: 0.84, difficultyBand: 'hard', targetProject, phase };
    }
    if (
        /\b(?:function|class|module|sql|query|docker|container|refactor|adapter|binding|schema|test|bug|error|grep|symbol|audit|rotation|phase|hierarchy|graph|hydradb|fleet|sre|gpu|vram|chair|node|status|telemetry|memory)\b/i.test(
            text
        ) ||
        text.length > 320
    ) {
        return { complexityScore: 0.52, difficultyBand: 'medium', targetProject, phase };
    }
    return { complexityScore: 0.22, difficultyBand: 'easy', targetProject, phase };
}

/**
 * Parse structured conclusions from any Chair's response (`JEAN_INFLIGHT`, `LESSON`, `HYPOTHESIS VERDICT`, `CLEAN_PASS`).
 *
 * @param {string} replyText
 * @param {object} [meta={}]
 */
export function extractStructuredJeanConclusion(replyText = '', meta = {}) {
    const raw = String(replyText || '').trim();
    const inflightMatch = raw.match(/###\s*JEAN_INFLIGHT([\s\S]*)/i);
    const inflightBody = inflightMatch ? inflightMatch[1].trim() : '';

    const focus =
        inflightBody.match(/-\s*\*\*Current Focus:?\*\*\s*([^\n]+)/i)?.[1]?.trim() ||
        meta.defaultFocus ||
        `Monitoring ${meta.targetProject || 'fleet'} (${meta.phase || 'active'})`;
    const nextGoal =
        inflightBody.match(/-\s*\*\*Next Cycle Goal:?\*\*\s*([^\n]+)/i)?.[1]?.trim() ||
        meta.defaultGoal ||
        `Advance ${meta.targetProject || 'fleet'} state`;
    const pendingIssues =
        inflightBody.match(/-\s*\*\*Pending Issues:?\*\*\s*([^\n]+)/i)?.[1]?.trim() || 'None';

    const sliceWellFormed = (value, maxLen) => {
        const str = String(value ?? '');
        if (str.length <= maxLen) return str;
        let end = maxLen;
        if (end > 0) {
            const code = str.charCodeAt(end - 1);
            if (code >= 0xd800 && code <= 0xdbff) end -= 1;
        }
        return str.slice(0, end);
    };
    const lessonMatch = raw.match(/###\s*LESSON[^\n]*\n+([\s\S]*?)(?=\n###|\n---|$)/i);
    const lesson = lessonMatch ? sliceWellFormed(lessonMatch[1].trim().replace(/\s+/g, ' '), 320) : '';

    const verdictMatch = raw.match(/###\s*HYPOTHESIS VERDICT[^\n]*\n+([^\n#]+)/i);
    const hypothesisVerdict = verdictMatch ? sliceWellFormed(verdictMatch[1].trim(), 220) : '';

    const isCleanPass =
        /^\s*(?:Verdict:\s*)?CLEAN_PASS(?:\s+verified\.?)?\s*$/im.test(raw);
    const summarySentence =
        lesson ||
        hypothesisVerdict ||
        sliceWellFormed(
            raw
                .replace(/###\s*JEAN_INFLIGHT[\s\S]*/i, '')
                .replace(/[#*`]+|(?:^|\s)[>-]+(?=\s|$)/gm, ' ')
                .replace(/\s+/g, ' ')
                .trim(),
            280
        ) ||
        focus;

    return {
        focus: sliceWellFormed(focus, 240),
        nextGoal: sliceWellFormed(nextGoal, 240),
        pendingIssues: sliceWellFormed(pendingIssues, 320),
        lesson,
        hypothesisVerdict,
        verdict: isCleanPass ? 'CLEAN_PASS' : 'UPDATED',
        summary: summarySentence,
    };
}

/**
 * Lazily initialize the shared `@hydradb/selfgraph` instance connected to HydraDB over Bolt.
 */
export async function getJeanSelfGraphAdapter() {
    if (process.env.NODE_ENV === 'test' && process.env.ENABLE_LIVE_SELFGRAPH_IN_TEST !== '1') {
        return null;
    }
    if (_activeAdapterPromise) return _activeAdapterPromise;

    _activeAdapterPromise = (async () => {
        const sdk = await loadSelfGraphSdk();
        if (!sdk) return null;

        const fallbackEnv = loadHydraEnvFallback();
        const boltUrl = envOr(
            'HYDRADB_BOLT_URL',
            fallbackEnv.HYDRADB_BOLT_URL,
            'bolt://127.0.0.1:17688'
        );
        const boltToken = envOr(
            'HYDRADB_GRAPH_TOKEN',
            fallbackEnv.HYDRADB_GRAPH_TOKEN,
            ''
        );
        const namespace = envOr(
            'HYDRADB_NAMESPACE',
            fallbackEnv.HYDRADB_NAMESPACE,
            'default'
        );

        if (!boltUrl || !boltToken) return null;

        try {
            const { HydraDBStore, Schema, SelfGraph, toJsonable } = sdk;
            const schema = Schema.parse({
                entities: [
                    { name: 'JeanMind', aliases: ['AgentMind', 'PersistentMind'] },
                    { name: 'ProjectTarget', aliases: ['Project', 'Repo', 'Node'] },
                    { name: 'StateConclusion', aliases: ['Conclusion', 'StateTransition', 'Finding'] },
                    { name: 'ComputeChair', aliases: ['Model', 'Chair'] },
                    { name: 'GoldenBrick', aliases: ['Brick', 'SealedBrick'] },
                ],
                relations: [
                    {
                        type: 'CURRENT_FOCUS_OF',
                        from: { types: ['JeanMind'], max_count: 1 },
                        to: { types: ['StateConclusion'] },
                    },
                    {
                        type: 'ACTIVE_CONCLUSION_FOR',
                        from: { types: ['ProjectTarget'], max_count: 1 },
                        to: { types: ['StateConclusion'] },
                    },
                    {
                        type: 'DERIVED_BY_CHAIR',
                        from: { types: ['StateConclusion'], max_count: 1 },
                        to: { types: ['ComputeChair'] },
                    },
                    {
                        type: 'EVALUATES_TARGET',
                        from: { types: ['StateConclusion'] },
                        to: { types: ['ProjectTarget'] },
                    },
                    {
                        type: 'USES_GOLDEN_BRICK',
                        from: { types: ['StateConclusion'] },
                        to: { types: ['GoldenBrick'] },
                    },
                ],
            });

            const initOnce = async () => {
                const store = new HydraDBStore(boltUrl, {
                    auth: ['neo4j', boltToken],
                    maxConnectionPoolSize: 4,
                    maxConnectionLifetime: 60 * 60 * 1000,
                    connectionAcquisitionTimeout: 8_000,
                });
                const graph = new SelfGraph(store, {
                    namespace,
                    schema,
                    schema_mode: 'warn',
                    contradiction: 'supersede',
                    resolver: 'default',
                });
                try {
                    await graph.initialize();
                } catch (initErr) {
                    await store.close?.().catch?.(() => {});
                    throw initErr;
                }
                const adapterObj = { graph, store, toJsonable, boltUrl, namespace };
                _activeAdapterInstance = adapterObj;
                return adapterObj;
            };
            const maxInitAttempts = 6;
            let lastInitErr = null;
            for (let attempt = 1; attempt <= maxInitAttempts; attempt++) {
                try {
                    return await initOnce();
                } catch (err) {
                    lastInitErr = err;
                    const errMsg = String(err?.message || err || '');
                    if (!BOLT_TRANSIENT_ERROR_RE.test(errMsg) || attempt === maxInitAttempts) {
                        break;
                    }
                    const jitterMs = 80 * attempt + Math.floor(Math.random() * 60);
                    await new Promise((r) => setTimeout(r, jitterMs));
                }
            }
            throw lastInitErr;
        } catch (err) {
            console.warn(`[JeanStateGraph] HydraDB SelfGraph unavailable (${err.message}); using PG/memory fallback.`);
            _activeAdapterPromise = null;
            _activeAdapterInstance = null;
            return null;
        }
    })();

    return _activeAdapterPromise;
}

const BOLT_TRANSIENT_ERROR_RE = /offset.*out of range|socket|closed|ECONN|reset|broken pipe|timeout|timed out|exceeded query timeout|ETIMEDOUT/i;

/**
 * Reset the cached Bolt SelfGraph adapter (and best-effort close its underlying socket/pool)
 * whenever a transient framing or connection failure occurs across read, write, or status paths.
 *
 * @param {object|null} adapter
 * @param {unknown} err
 * @returns {Promise<boolean>} True if the adapter was reset
 */
export async function resetStaleSelfGraphAdapter(adapter, err) {
    const msg = String(err?.message || err || '');
    if (!BOLT_TRANSIENT_ERROR_RE.test(msg)) {
        return false;
    }
    if (!adapter || _activeAdapterInstance === adapter) {
        _activeAdapterPromise = null;
        _activeAdapterInstance = null;
    }
    for (const target of [adapter?.graph, adapter?.store]) {
        if (!target || typeof target !== 'object') continue;
        try {
            if (typeof target.close === 'function') {
                await target.close();
            } else if (typeof target.disconnect === 'function') {
                await target.disconnect();
            }
        } catch {
            // Best-effort socket teardown on already-broken Bolt handle
        }
    }
    return true;
}

async function readPgStateRecord(key) {
    const normId = normalizeConversationId(`jean_state:${key}`);
    const localRec = (await getBoundedMemory(normId)) || null;
    if (!pool) return localRec;
    try {
        const res = await pool.query(
            `SELECT content FROM ide_agent_memory WHERE id = $1 LIMIT 1`,
            [normId]
        );
        if (res.rows.length > 0) {
            const pgRec = JSON.parse(res.rows[0].content);
            if (localRec && typeof localRec.timestamp === 'string' && typeof pgRec?.timestamp === 'string' && localRec.timestamp > pgRec.timestamp) {
                return localRec;
            }
            return pgRec;
        }
    } catch {
        return localRec;
    }
    return localRec;
}

async function writePgStateRecord(key, record) {
    const normId = normalizeConversationId(`jean_state:${key}`);
    await setBoundedMemory(normId, record);
    if (!pool) return;
    try {
        await pool.query(
            `INSERT INTO ide_agent_memory (id, category, content)
             VALUES ($1, 'decision', $2)
             ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content
             WHERE COALESCE((ide_agent_memory.content::jsonb->>'timestamp'), '') <= COALESCE((EXCLUDED.content::jsonb->>'timestamp'), '')`,
            [normId, JSON.stringify(record)]
        );
    } catch (err) {
        console.warn(`[JeanStateGraph] PG state upsert fallback: ${err.message}`);
    }
}

function swallowNonTransportError(err) {
    const msg = String(err?.message || err || '');
    if (BOLT_TIMEOUT_ERROR_RE.test(msg) || BOLT_TRANSIENT_ERROR_RE.test(msg)) {
        throw err;
    }
    return null;
}

async function withSelfGraphTimeout(promise, timeoutMs = SELFGRAPH_QUERY_TIMEOUT_MS, controller = null) {
    let timer = null;
    try {
        return await Promise.race([
            promise,
            new Promise((_, reject) => {
                timer = setTimeout(
                    () => {
                        controller?.abort();
                        reject(new Error(`SelfGraph query timed out after ${timeoutMs} ms`));
                    },
                    timeoutMs
                );
                timer.unref?.();
            }),
        ]);
    } finally {
        if (timer) clearTimeout(timer);
    }
}

/**
 * Hydrate anchored project context from SelfGraph via bounded point lookups
 * (`entities.get` + `relations.list` on `projecttarget:<slug>`) without expanding
 * the high-fanout `jeanmind:core` hub edges or running full-graph PPR scans.
 *
 * @param {object} adapter
 * @param {{ targetProject?: string, projSlug?: string, signal?: AbortSignal|null }} [options={}]
 * @returns {Promise<{ entities: Array<object>, relations: Array<object>, resolvedProjectSlug: string|null }>}
 */
export async function hydrateAnchoredProjectSubgraph(
    adapter,
    { targetProject = 'fleet', projSlug = 'fleet', signal = null } = {}
) {
    const toPlain = (v) => (typeof adapter?.toJsonable === 'function' ? adapter.toJsonable(v) : v);
    const entityMap = new Map();
    const relMap = new Map();
    const addEntity = (e) => {
        if (e && typeof e === 'object' && e.id && !entityMap.has(e.id)) {
            entityMap.set(e.id, e);
        }
    };
    const addRel = (r) => {
        if (!r || typeof r !== 'object') return;
        const key = r.id || `${r.from_entity}|${r.type}|${r.to_entity}`;
        if (!relMap.has(key)) {
            relMap.set(key, r);
        }
    };
    const makeResult = (resolvedProjectSlug = null) => ({
        entities: [...entityMap.values()],
        relations: [...relMap.values()],
        resolvedProjectSlug,
    });

    if (signal?.aborted) return makeResult(null);
    const coreEnt = toPlain(await adapter.graph.entities.get('jeanmind:core').catch(swallowNonTransportError));
    if (coreEnt) addEntity(coreEnt);
    if (signal?.aborted) return makeResult(null);

    const normalizedSlug = projSlug && projSlug !== 'fleet'
        ? projSlug
        : (targetProject && targetProject !== 'fleet' ? slugifyId(targetProject, 'fleet') : 'fleet');
    const resolvedSlug = normalizedSlug !== 'fleet'
        ? normalizedSlug
        : (coreEnt?.properties?.active_project
            ? slugifyId(coreEnt.properties.active_project, 'fleet')
            : (coreEnt ? 'fleet' : null));

    if (resolvedSlug) {
        const projId = `projecttarget:${resolvedSlug}`;
        if (signal?.aborted) return makeResult(resolvedSlug);
        const projEnt = toPlain(await adapter.graph.entities.get(projId).catch(swallowNonTransportError));
        if (projEnt) addEntity(projEnt);

        if (signal?.aborted) return makeResult(resolvedSlug);
        const activeRelsPage = toPlain(
            await adapter.graph.relations.list({
                from_entity: projId,
                type: 'ACTIVE_CONCLUSION_FOR',
                limit: 5,
            })
        );
        const conclusionIds = [];
        for (const rel of (activeRelsPage?.items || []).slice(0, 3)) {
            if (signal?.aborted) return makeResult(resolvedSlug);
            if (rel?.to_entity) {
                const concEnt = toPlain(await adapter.graph.entities.get(rel.to_entity).catch(swallowNonTransportError));
                if (concEnt) {
                    addRel(rel);
                    addEntity(concEnt);
                    if (!conclusionIds.includes(concEnt.id)) {
                        conclusionIds.push(concEnt.id);
                    }
                }
            }
        }

        for (const cid of conclusionIds.slice(0, 3)) {
            if (signal?.aborted) return makeResult(resolvedSlug);
            const brickPage = toPlain(
                await adapter.graph.relations
                    .list({ from_entity: cid, type: 'USES_GOLDEN_BRICK', limit: 5 })
                    .catch(swallowNonTransportError)
            );
            for (const brel of (brickPage?.items || []).slice(0, 3)) {
                if (signal?.aborted) return makeResult(resolvedSlug);
                if (brel?.to_entity) {
                    const brickEnt = toPlain(await adapter.graph.entities.get(brel.to_entity).catch(swallowNonTransportError));
                    if (brickEnt) {
                        addRel(brel);
                        addEntity(brickEnt);
                    }
                }
            }
        }
    }

    return makeResult(resolvedSlug);
}

/**
 * Hydrate Jean's persistent memory state and PPR conclusions from HydraDB + SelfGraph + kruschdb
 * BEFORE routing a turn to any GPU compute chair.
 *
 * @param {object} [options={}]
 * @returns {Promise<{ ok: boolean, targetProject: string, pprEntities: Array<object>, pprRelations: Array<object>, latestState: object|null, promptBlock: string }>}
 */
export async function hydrateJeanPersistentState(options = {}) {
    const targetProject = String(options.targetProject || 'fleet').trim() || 'fleet';
    const query = String(options.query || targetProject).trim() || targetProject;
    const projSlug = slugifyId(targetProject, 'fleet');

    let pprEntities = [];
    let pprRelations = [];
    let resolvedStateSlug = projSlug;
    let activeAdapter = Date.now() < _selfGraphTimeoutCooldownUntil
        ? null
        : await getJeanSelfGraphAdapter();
    for (let attempt = 0; attempt < 2 && activeAdapter; attempt++) {
        try {
            if (
                typeof activeAdapter.graph?.entities?.get === 'function' &&
                typeof activeAdapter.graph?.relations?.list === 'function'
            ) {
                const ac = new AbortController();
                const subgraph = await withSelfGraphTimeout(
                    hydrateAnchoredProjectSubgraph(activeAdapter, { targetProject, projSlug, signal: ac.signal }),
                    SELFGRAPH_QUERY_TIMEOUT_MS,
                    ac
                );
                pprEntities = Array.isArray(subgraph?.entities) ? subgraph.entities : [];
                pprRelations = Array.isArray(subgraph?.relations) ? subgraph.relations : [];
                if (subgraph?.resolvedProjectSlug) {
                    resolvedStateSlug = subgraph.resolvedProjectSlug;
                }
            } else {
                const retrieved = activeAdapter.toJsonable(
                    await withSelfGraphTimeout(
                        activeAdapter.graph.retrieve(`${targetProject} ${query}`.slice(0, 200), {
                            strategy: 'ppr',
                            budget_tokens: 650,
                            depth: 1,
                            k: 5,
                            max_nodes: 12,
                            skip_hubs: true,
                        }),
                        SELFGRAPH_QUERY_TIMEOUT_MS
                    )
                );
                pprEntities = Array.isArray(retrieved?.subgraph?.entities)
                    ? retrieved.subgraph.entities
                    : [];
                pprRelations = Array.isArray(retrieved?.subgraph?.relations)
                    ? retrieved.subgraph.relations
                    : [];
            }
            break;
        } catch (err) {
            const msg = String(err?.message || err || '');
            if (BOLT_TIMEOUT_ERROR_RE.test(msg)) {
                _selfGraphTimeoutCooldownUntil = Date.now() + SELFGRAPH_TIMEOUT_COOLDOWN_MS;
                console.warn(`[JeanStateGraph] SelfGraph PPR retrieve warning: ${msg}`);
                await resetStaleSelfGraphAdapter(activeAdapter, err);
                break;
            }
            if (attempt === 0 && BOLT_TRANSIENT_ERROR_RE.test(msg)) {
                await resetStaleSelfGraphAdapter(activeAdapter, err);
                activeAdapter = await getJeanSelfGraphAdapter();
                continue;
            }
            console.warn(`[JeanStateGraph] SelfGraph PPR retrieve warning: ${msg}`);
            await resetStaleSelfGraphAdapter(activeAdapter, err);
            break;
        }
    }

    const latestState =
        (await readPgStateRecord(`project:${resolvedStateSlug}`)) ||
        (resolvedStateSlug !== projSlug ? await readPgStateRecord(`project:${projSlug}`) : null) ||
        (await readPgStateRecord('global')) ||
        null;

    const lines = [];
    if (latestState || pprEntities.length > 0) {
        lines.push('### 🧠 JEAN PERSISTENT GRAPH STATE (HydraDB + SelfGraph PPR)');
        if (latestState) {
            lines.push(
                `- **Active Project State (\`${latestState.targetProject}\` @ \`${latestState.phase}\`):** Focus="${latestState.focus}" | NextGoal="${latestState.nextGoal}" | Pending="${latestState.pendingIssues}" | LastChair=\`${latestState.routedModel}\` (difficulty=${latestState.complexityScore})`
            );
            if (latestState.summary) {
                lines.push(`- **Prior Verified Conclusion:** ${latestState.summary}`);
            }
        }
        if (pprEntities.length > 0) {
            const topNodes = pprEntities
                .slice(0, 5)
                .map((e) => {
                    const sum = e.properties?.summary ? ` — ${String(e.properties.summary).slice(0, 120)}` : '';
                    return `\`${e.id}\` (${e.name}${sum})`;
                })
                .join('; ');
            lines.push(`- **SelfGraph PPR Multi-Hop Conclusions (${pprEntities.length} nodes, ${pprRelations.length} edges):** ${topNodes}`);
        }
    }

    return {
        ok: true,
        targetProject,
        pprEntities,
        pprRelations,
        latestState,
        promptBlock: lines.join('\n'),
    };
}

/**
 * Mutate Jean's persistent memory state inside HydraDB + SelfGraph (`contradiction: "supersede"`,
 * `max_count: 1`) AND `kruschdb` PostgreSQL after any Chair completes a turn.
 *
 * @param {object} params
 */
export async function commitJeanStateTransition(params = {}) {
    const targetProject = String(params.targetProject || 'fleet').trim() || 'fleet';
    const phase = String(params.phase || 'INTERACTIVE_CHAT').trim();
    const routedTierId = String(params.routedTierId || 'L2_SECOND_CHAIR_QWEN4').trim();
    const routedModel = String(params.routedModel || 'qwen4-35b-a3b:arete-wave82').trim();
    const complexityScore = Number.isFinite(params.complexityScore)
        ? Number(params.complexityScore.toFixed(2))
        : 0.5;
    const difficultyBand =
        params.difficultyBand ||
        (complexityScore > 0.68 ? 'hard' : complexityScore > 0.35 ? 'medium' : 'easy');
    const cycle = Number.isFinite(params.cycle) ? params.cycle : null;
    const timestamp = new Date().toISOString();

    const mask = resolveJeanStateMasker(params.secretEnv || null);
    const maskedReply = mask(String(params.reply || ''));
    const rawExtracted = extractStructuredJeanConclusion(maskedReply, {
        targetProject,
        phase,
    });
    const extracted = {
        ...rawExtracted,
        lesson: mask(rawExtracted.lesson || ''),
        hypothesisVerdict: mask(rawExtracted.hypothesisVerdict || ''),
        summary: mask(rawExtracted.summary || ''),
        focus: mask(rawExtracted.focus || ''),
        nextGoal: mask(rawExtracted.nextGoal || ''),
        pendingIssues: mask(rawExtracted.pendingIssues || ''),
    };

    const projSlug = slugifyId(targetProject, 'fleet');
    const chairSlug = slugifyId(routedModel, 'chair');
    const transitionHash = crypto
        .createHash('sha256')
        .update(`${targetProject}:${phase}:${routedModel}:${timestamp}:${extracted.summary}`)
        .digest('hex')
        .slice(0, 12);
    const conclusionEntityId = `stateconclusion:${projSlug}-${transitionHash}`;
    const projectEntityId = `projecttarget:${projSlug}`;
    const chairEntityId = `computechair:${chairSlug}`;

    const stateRecord = {
        transitionId: conclusionEntityId,
        timestamp,
        cycle,
        targetProject,
        phase,
        difficultyBand,
        complexityScore,
        routedTierId,
        routedModel,
        ...extracted,
    };

    _inMemoryTransitions.push(stateRecord);
    if (_inMemoryTransitions.length > MAX_LOCAL_TRANSITIONS) {
        _inMemoryTransitions.shift();
    }

    await Promise.all([
        writePgStateRecord(`project:${projSlug}`, stateRecord),
        writePgStateRecord('global', stateRecord),
    ]);

    let selfGraphSynced = false;
    let supersededCount = 0;
    const adapter = await getJeanSelfGraphAdapter();
    if (adapter) {
        try {
            const brickMatches = Array.from(
                new Set(
                    (String(params.reply || '').match(
                        /\b(?:stripe-webhook-normalizer|sox-integer-fee-allocator|ledger-audit-sealer|telemetry-cadence-window)\b/g
                    ) || [])
                )
            );
            const entities = [
                {
                    id: 'jeanmind:core',
                    type: 'JeanMind',
                    name: 'Jean Persistent Mind',
                    properties: {
                        active_project: targetProject,
                        active_phase: phase,
                        updated_at: timestamp,
                    },
                },
                {
                    id: projectEntityId,
                    type: 'ProjectTarget',
                    name: targetProject,
                    properties: {
                        last_phase: phase,
                        last_verdict: extracted.verdict,
                        updated_at: timestamp,
                    },
                },
                {
                    id: conclusionEntityId,
                    type: 'StateConclusion',
                    name: `${targetProject} [${phase}]: ${extracted.focus}`.slice(0, 140),
                    properties: {
                        summary: extracted.summary,
                        focus: extracted.focus,
                        next_goal: extracted.nextGoal,
                        pending_issues: extracted.pendingIssues,
                        phase,
                        verdict: extracted.verdict,
                        difficulty_band: difficultyBand,
                        complexity_score: complexityScore,
                        tier_id: routedTierId,
                        model: routedModel,
                        updated_at: timestamp,
                    },
                },
                {
                    id: chairEntityId,
                    type: 'ComputeChair',
                    name: routedModel,
                    properties: {
                        tier_id: routedTierId,
                        difficulty_band: difficultyBand,
                    },
                },
                ...brickMatches.map((bId) => ({
                    id: `goldenbrick:${slugifyId(bId)}`,
                    type: 'GoldenBrick',
                    name: bId,
                })),
            ];

            const relations = [
                {
                    from_entity: 'jeanmind:core',
                    type: 'CURRENT_FOCUS_OF',
                    to_entity: conclusionEntityId,
                    event_time: timestamp,
                },
                {
                    from_entity: projectEntityId,
                    type: 'ACTIVE_CONCLUSION_FOR',
                    to_entity: conclusionEntityId,
                    event_time: timestamp,
                },
                {
                    from_entity: conclusionEntityId,
                    type: 'DERIVED_BY_CHAIR',
                    to_entity: chairEntityId,
                    event_time: timestamp,
                },
                {
                    from_entity: conclusionEntityId,
                    type: 'EVALUATES_TARGET',
                    to_entity: projectEntityId,
                    event_time: timestamp,
                },
                ...brickMatches.map((bId) => ({
                    from_entity: conclusionEntityId,
                    type: 'USES_GOLDEN_BRICK',
                    to_entity: `goldenbrick:${slugifyId(bId)}`,
                    event_time: timestamp,
                })),
            ];

            const inserted = adapter.toJsonable(
                await adapter.graph.insert.facts(
                    { entities, relations },
                    { source_id: `jean:${projSlug}:${transitionHash}` }
                )
            );
            selfGraphSynced = true;
            supersededCount = Array.isArray(inserted?.warnings)
                ? inserted.warnings.filter((w) => w.code === 'relation_superseded').length
                : 0;
        } catch (err) {
            console.warn(`[JeanStateGraph] SelfGraph insert warning: ${err.message}`);
            await resetStaleSelfGraphAdapter(adapter, err);
        }
    }

    return okEnvelope(
        'jean.state.commit',
        `Committed Jean state transition ${conclusionEntityId} via ${routedModel} (${difficultyBand}, superseded=${supersededCount})`,
        {
            ...stateRecord,
            selfGraphSynced,
            supersededRelations: supersededCount,
        }
    );
}

/**
 * Inspect Jean's live SelfGraph + HydraDB readiness, PPR conclusions, and recent transitions.
 */
export async function getJeanGraphStatus(options = {}) {
    const targetProject = String(options.targetProject || 'fleet').trim() || 'fleet';
    const hydrated = await hydrateJeanPersistentState({
        targetProject,
        query: options.query || targetProject,
    });
    const mask = resolveJeanStateMasker(options.secretEnv || null);
    let adapter = await getJeanSelfGraphAdapter();
    let readiness = null;
    if (adapter) {
        try {
            readiness = adapter.toJsonable(await adapter.graph.readiness());
        } catch (err) {
            readiness = { ready: false, reachable: false, error: mask(String(err?.message || err)) };
            await resetStaleSelfGraphAdapter(adapter, err);
            adapter = null;
        }
    }
    return okEnvelope('jean.state.status', `Jean Persistent State active (${_inMemoryTransitions.length} recent transitions)`, {
        targetProject,
        selfGraphConnected: Boolean(adapter),
        readiness,
        latestState: hydrated.latestState,
        pprSubgraph: {
            entityCount: hydrated.pprEntities.length,
            relationCount: hydrated.pprRelations.length,
            entities: hydrated.pprEntities.slice(0, 12),
            relations: hydrated.pprRelations.slice(0, 12),
        },
        recentTransitions: _inMemoryTransitions.slice(-12),
    });
}

/**
 * Deterministic post-MCP-tool output contract audit for Jean SRE (`arXiv:2611.37877` EchoMERIT).
 */
export function validateJeanToolOutput(payload, contract = {}) {
    return validateToolOutputContract(payload, contract);
}

/**
 * Fuse heterogeneous Jean recall channels (HydraDB PPR graph + Tier-1 working memory + PG state)
 * and optionally compute incremental recall delta against a prior turn snapshot.
 */
export function fuseJeanStateRecall({
    channels = {},
    candidates = null,
    previousSnapshot = null,
    fusionOptions = {},
    deltaOptions = {},
} = {}) {
    let flatCandidates = [];
    if (Array.isArray(candidates)) {
        flatCandidates = candidates;
    } else if (channels && typeof channels === 'object' && !Array.isArray(channels)) {
        for (const [channelName, entries] of Object.entries(channels)) {
            if (!Array.isArray(entries)) continue;
            for (const entry of entries) {
                if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
                    flatCandidates.push({
                        ...entry,
                        provider: entry.provider || channelName,
                    });
                }
            }
        }
    }
    const fused = fuseHeterogeneousRecall(flatCandidates, fusionOptions);
    let delta = null;
    if (previousSnapshot) {
        const normalizedPrev = Array.isArray(previousSnapshot)
            ? computeRecallDelta(previousSnapshot, null, deltaOptions).snapshot
            : previousSnapshot;
        delta = computeRecallDelta(fused.selected || [], normalizedPrev, deltaOptions);
    }
    return {
        ...fused,
        delta,
    };
}

/**
 * Reconcile concurrent multi-chair Jean sweep conclusion triples using shape-aware 3-way KG merge
 * (`arXiv:2611.34870`): flags `maxCount: 1` conflicts on `CURRENT_FOCUS_OF` / `ACTIVE_CONCLUSION_FOR`
 * while losslessly unioning additive `USES_GOLDEN_BRICK` / `EVALUATES_TARGET` edges.
 */
export function mergeJeanConclusionBranches({
    base = [],
    ours = [],
    theirs = [],
    shapes = null,
} = {}) {
    const mergedShapes = {
        ...JEAN_DEFAULT_CONFLICT_SHAPES,
        ...(shapes && typeof shapes === 'object' && !Array.isArray(shapes) ? shapes : {}),
    };
    return shapeAwareThreeWayMerge({
        base: Array.isArray(base) ? base : [],
        ours: Array.isArray(ours) ? ours : [],
        theirs: Array.isArray(theirs) ? theirs : [],
        shapes: mergedShapes,
    });
}

export { TOOL_OUTPUT_DEFECT_CODES, MERGE_CONFLICT_REASONS };

// Use the same nonempty-namespace criterion as SelfGraph readiness, without
// building a PPR subgraph or enumerating all records for schema lint.
async function probeJeanGraph(getAdapter) {
    const adapter = await getAdapter();
    if (!adapter) return { selfGraphConnected: false, readiness: { reachable: false, ready: false } };
    try {
        const page = await adapter.graph.entities.list({ limit: 1 });
        if (!Array.isArray(page?.items)) throw new Error('Invalid SelfGraph page');
        return { selfGraphConnected: true, readiness: { reachable: true, ready: page.items.length > 0 } };
    } catch (err) {
        await resetStaleSelfGraphAdapter(adapter, err);
        return { selfGraphConnected: false, readiness: { reachable: false, ready: false } };
    }
}

/**
 * Attach `/state` inspection and QM/EchoMERIT/Radar governance routes onto Jean's Express app
 * without shifting `harness.js` line anchors.
 */
export function registerJeanStateRoutes(app, authMiddleware, options = {}) {
    const maxPeerWakes = Number.isInteger(options.maxConsecutiveWakes) && options.maxConsecutiveWakes > 0
        ? options.maxConsecutiveWakes
        : 8;
    const peerWakeGuard = createPeerWakeGuard({ maxConsecutiveWakes: maxPeerWakes });
    const mask = resolveJeanStateMasker(options.secretEnv || null);

    app.get('/state', authMiddleware, async (req, res) => {
        try {
            if (req.query?.mode === 'readiness') {
                const data = await probeJeanGraph(options.getGraphAdapter ?? getJeanSelfGraphAdapter);
                // Return the probe result, including negative readiness, to the scheduler.
                return res.status(200).json(okEnvelope('jean.state.readiness', data.readiness.ready
                    ? 'Graph ready' : 'Graph unavailable or empty', data));
            }
            const targetProject =
                typeof req.query?.project === 'string' && req.query.project.trim()
                    ? req.query.project.trim()
                    : 'fleet';
            const query =
                typeof req.query?.query === 'string' && req.query.query.trim()
                    ? req.query.query.trim()
                    : targetProject;
            const envelope = await getJeanGraphStatus({ targetProject, query });
            res.status(envelope.ok ? 200 : 503).json(envelope);
        } catch (err) {
            res.status(500).json(errorEnvelope('JEAN_STATE_ERROR', mask(err.message), null, 'jean.state.status'));
        }
    });

    app.post('/state/validate-tool-output', authMiddleware, (req, res) => {
        const body = req.body && typeof req.body === 'object' && !Array.isArray(req.body) ? req.body : {};
        if (!Object.prototype.hasOwnProperty.call(body, 'payload')) {
            return res.status(400).json(
                errorEnvelope('VALIDATION_ERROR', 'payload is required', null, 'jean.state.validate_tool_output')
            );
        }
        const contract =
            body.contract && typeof body.contract === 'object' && !Array.isArray(body.contract)
                ? body.contract
                : {};
        const report = validateJeanToolOutput(body.payload, contract);
        return res.status(200).json(
            okEnvelope(
                'jean.state.validate_tool_output',
                report.valid
                    ? 'Tool output passed deterministic contract verification'
                    : `Tool output flagged (${report.status}, ${report.defects.length} defect(s))`,
                report
            )
        );
    });

    app.post('/state/recall-fuse', authMiddleware, (req, res) => {
        const body = req.body && typeof req.body === 'object' && !Array.isArray(req.body) ? req.body : {};
        if (!body.channels || typeof body.channels !== 'object' || Array.isArray(body.channels)) {
            return res.status(400).json(
                errorEnvelope('VALIDATION_ERROR', 'channels object is required', null, 'jean.state.recall_fuse')
            );
        }
        try {
            const report = fuseJeanStateRecall({
                channels: body.channels,
                previousSnapshot: body.previousSnapshot ?? null,
                fusionOptions: body.options || {},
                deltaOptions: body.deltaOptions || {},
            });
            return res.status(200).json(
                okEnvelope(
                    'jean.state.recall_fuse',
                    `Fused ${report.selected.length} recall item(s)`,
                    report
                )
            );
        } catch (err) {
            return res.status(400).json(
                errorEnvelope('VALIDATION_ERROR', mask(err.message), null, 'jean.state.recall_fuse')
            );
        }
    });

    app.post('/state/merge-conclusions', authMiddleware, (req, res) => {
        const body = req.body && typeof req.body === 'object' && !Array.isArray(req.body) ? req.body : {};
        try {
            const report = mergeJeanConclusionBranches({
                base: body.base,
                ours: body.ours,
                theirs: body.theirs,
                shapes: body.shapes,
            });
            return res.status(200).json(
                okEnvelope(
                    'jean.state.merge_conclusions',
                    report.clean
                        ? `Cleanly merged ${report.mergedTriples.length} triple(s)`
                        : `Flagged ${report.conflicts.length} shape conflict(s) across ${report.mergedTriples.length} merged triple(s)`,
                    report
                )
            );
        } catch (err) {
            return res.status(400).json(
                errorEnvelope('VALIDATION_ERROR', mask(err.message), null, 'jean.state.merge_conclusions')
            );
        }
    });

    app.post('/state/peer-wake', authMiddleware, (req, res) => {
        const body = req.body && typeof req.body === 'object' && !Array.isArray(req.body) ? req.body : {};
        const peerId = typeof body.peerId === 'string' && body.peerId.trim() ? body.peerId.trim() : 'jean-sweep';
        if (body.humanTurn === true) {
            peerWakeGuard.recordHumanTurn(peerId);
            return res.status(200).json(
                okEnvelope('jean.state.peer_wake', `Reset consecutive peer wakes for ${peerId}`, {
                    peerId,
                    allowed: true,
                    count: peerWakeGuard.getCount(peerId),
                    maxConsecutiveWakes: peerWakeGuard.maxConsecutiveWakes,
                })
            );
        }
        const wakeVerdict = peerWakeGuard.recordPeerWake(peerId);
        const maxChars =
            Number.isInteger(body.maxSummaryChars) && body.maxSummaryChars >= 32
                ? body.maxSummaryChars
                : 600;
        const summaryReport =
            typeof body.summary === 'string'
                ? redactAndBoundSummary(body.summary, mask, maxChars)
                : null;
        if (!wakeVerdict.allowed) {
            return res.status(429).json({
                ...errorEnvelope(
                    wakeVerdict.code || 'PEER_WAKE_LIMIT_EXCEEDED',
                    `Peer wake breaker tripped for ${peerId} (${wakeVerdict.code})`,
                    { peerId, ...wakeVerdict, redactedSummary: summaryReport },
                    'jean.state.peer_wake'
                ),
                data: { peerId, ...wakeVerdict, redactedSummary: summaryReport },
            });
        }
        return res.status(200).json(
            okEnvelope(
                'jean.state.peer_wake',
                `Peer wake ${wakeVerdict.count}/${wakeVerdict.maxConsecutiveWakes} permitted for ${peerId}`,
                {
                    peerId,
                    ...wakeVerdict,
                    redactedSummary: summaryReport,
                }
            )
        );
    });
}
