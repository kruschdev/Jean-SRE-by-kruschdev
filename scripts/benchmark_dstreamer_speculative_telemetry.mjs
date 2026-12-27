#!/usr/bin/env node
/**
 * @file benchmark_dstreamer_speculative_telemetry.mjs
 * Live $0.00 Multi-Chair Speculative Decoding Acceptance & Bounded Rising-Concurrency Telemetry
 * grounded in "DStreamer: Speculative Decoding for Rising Concurrency" (arXiv:2612.04814).
 *
 * Implements the Stage-3 Defended observational telemetry harness (LATEST_BRIEF.md #6):
 *   - Zero C++/CUDA kernel surgery; strictly black-box OpenAI/Ollama HTTP telemetry.
 *   - Compares three live homelab speculative regimes across 4 task domains and bounded
 *     concurrency C in {1, 2, 4, 8} (hard-capped <= 8 to uphold AGENTS.md Rule 3):
 *       1. 1st Chair (`draft-dspark`, n_max=5): Separate speculative draft model (extra draft KV).
 *       2. 2nd Chair (`draft-mtp`, n_max=2): In-model Multi-Token Prediction reusing target KV
 *          (architectural cousin to DStreamer's lightweight target-KV-reusing drafter).
 *       3. 3rd Chair (`gemma4:e2b`, draft_n=0): Non-speculative small-model autoregressive baseline.
 *   - Quantifies empirical draft acceptance rate (`draft_n_accepted / draft_n`), wasted draft
 *     verifications, aggregate tok/s scaling from C=1 -> C=8, and `--parallel 1` slot queueing
 *     amplification vs. DStreamer's published 3.8x high-concurrency batching frontier.
 *
 * Zero-leak compliant (`INV-LEGO-26` / `INV-GH-07`): zero hardcoded private IPs, hostnames, or host paths.
 */

import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { computeNearestRankPercentile } from '../../../lib/grounded-harness.js';
import { scanTextForLeaks } from '../../../lib/scripts/verify-zero-leaks.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../../..');
const DEFAULT_OUT_PATH = path.join(
    REPO_ROOT,
    'benchmarks/locomo/results/dstreamer_loopmax_speculative_telemetry_3chair_2026-12-08.json'
);

export const MAX_SAFE_CONCURRENCY = 8;

export const DSTREAMER_REFERENCE_YARDSTICK = Object.freeze({
    paper: 'arXiv:2612.04814',
    title: 'DStreamer: Speculative Decoding for Rising Concurrency',
    publishedMaxThroughputSpeedupX: 3.8,
    architecturalMechanism:
        'Lightweight target-KV-reusing speculative drafter + dynamic tree verification under continuous GPU batching',
    homelabTransferConstraint:
        'Single-slot (--parallel 1) llama-server serializes C>1 requests (~1.0x aggregate tok/s, ~C*x p95 latency); unlocking >1.5x aggregate speculative throughput requires multi-slot continuous batching (--parallel 2..4) paired with zero-extra-KV in-model draft-mtp.'
});

export const LOOPMAX_REFERENCE_YARDSTICK = Object.freeze({
    paper: 'arXiv:2612.11533',
    title: 'LoopMax: Aggressive Speculative Decoding for Looped Transformers',
    publishedMeanAcceptanceLengthTokens: 16.0,
    publishedAverageSpeedupX: 9.9,
    speedupVsDflashX: 1.9,
    speedupVsLoopSpecX: 2.8,
    architecturalRequirement:
        'Reuses a looped/recurrent-depth Transformer target weights and final-loop prefix KV cache to draft shallow-depth blocks in parallel and verify across recurrent depths. Stock dense/MoE GGUFs in llama-server serve strictly as an observational reference baseline (zero mocked LoopMax kernels).'
});

export const TASK_DOMAIN_WORKLOADS = Object.freeze([
    {
        domainId: 'deterministic_code_patch',
        expectedEntropyClass: 'low_entropy_structured',
        promptTemplate:
            'Write a pure JavaScript ESM function `clampRetryDelayMs(attempt, baseMs = 100, capMs = 5000)` ' +
            'that validates finite non-negative numbers and returns exponential backoff `Math.min(capMs, baseMs * (2 ** attempt))`. ' +
            'Output code only without markdown prose.'
    },
    {
        domainId: 'strict_json_incident_envelope',
        expectedEntropyClass: 'low_entropy_schema_constrained',
        promptTemplate:
            'Return ONLY a compact valid JSON object matching schema ' +
            '`{"ok":true,"service":"kv-router","severity":"WARN","retryable":true,"recommendedAction":"string","backoffMs":250}` ' +
            'for a transient upstream HTTP 503 burst.'
    },
    {
        domainId: 'repetitive_sql_migration_boilerplate',
        expectedEntropyClass: 'very_low_entropy_templatic',
        promptTemplate:
            'Write idempotent PostgreSQL DDL creating table `telemetry_rollups` with columns ' +
            '`rollup_id BIGSERIAL PRIMARY KEY`, `window_start TIMESTAMPTZ NOT NULL`, `chair_id TEXT NOT NULL`, ' +
            '`draft_tokens BIGINT NOT NULL DEFAULT 0`, `accepted_tokens BIGINT NOT NULL DEFAULT 0`, ' +
            'plus an index on `(chair_id, window_start DESC)`. Output SQL only.'
    },
    {
        domainId: 'open_ended_root_cause_prose',
        expectedEntropyClass: 'higher_entropy_natural_language',
        promptTemplate:
            'In three concise sentences, explain why separate speculative draft models lose throughput advantage ' +
            'as request concurrency rises on memory-bandwidth-bound GPUs compared to reusing target KV states.'
    }
]);

function toOptionalFiniteNonNegative(val) {
    if (val === null || val === undefined || typeof val === 'boolean') return null;
    if (typeof val === 'string' && val.trim() === '') return null;
    const num = Number(val);
    return Number.isFinite(num) && num >= 0 ? num : null;
}

function roundMetric(val, decimals = 2) {
    if (val === null || val === undefined || !Number.isFinite(val)) return null;
    const factor = 10 ** decimals;
    return Math.round(val * factor) / factor;
}

export function parseSafeEndpointUrl(rawUrl, fallbackUrl) {
    const candidate = String(rawUrl ?? '').trim() || String(fallbackUrl ?? '').trim();
    if (!candidate) return null;
    let parsed;
    try {
        parsed = new URL(candidate);
    } catch {
        throw new Error('Invalid endpoint URL format supplied to speculative telemetry benchmark');
    }
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new Error(`Unsupported endpoint protocol: ${parsed.protocol}`);
    }
    if (parsed.username || parsed.password) {
        throw new Error('Credentials in endpoint URL are forbidden by zero-leak policy');
    }
    return `${parsed.protocol}//${parsed.host}${parsed.pathname}`.replace(/\/+$/, '');
}

export function parseBoundedConcurrencyLevels(rawSpec = '1,2,4,8') {
    const tokens = String(rawSpec || '1,2,4,8')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
    const unique = new Set();
    for (const tok of tokens) {
        const parsed = toOptionalFiniteNonNegative(tok);
        if (parsed === null || parsed < 1) continue;
        const clamped = Math.min(MAX_SAFE_CONCURRENCY, Math.max(1, Math.round(parsed)));
        unique.add(clamped);
    }
    if (unique.size === 0) {
        return [1, 2, 4, 8];
    }
    return Array.from(unique).sort((a, b) => a - b);
}

export function parseSpeculativeTimings(payload, clientWallMs, protocol = 'openai', draftNMax = 0) {
    const safeWallMs = Math.max(0.01, toOptionalFiniteNonNegative(clientWallMs) ?? 0.01);
    const safeDraftNMax = Math.max(0, Math.trunc(toOptionalFiniteNonNegative(draftNMax) ?? 0));

    if (protocol === 'ollama') {
        const promptTokens = toOptionalFiniteNonNegative(payload?.prompt_eval_count) ?? 0;
        const promptNs = toOptionalFiniteNonNegative(payload?.prompt_eval_duration) ?? 0;
        const predictedTokens = toOptionalFiniteNonNegative(payload?.eval_count) ?? 0;
        const evalNs = toOptionalFiniteNonNegative(payload?.eval_duration) ?? 0;
        const decodeMs = evalNs > 0 ? evalNs / 1e6 : 0;
        const ttftMs = promptNs > 0
            ? promptNs / 1e6
            : (evalNs > 0 ? Math.max(0, safeWallMs - decodeMs) : safeWallMs);
        const decodeTokPerSec = evalNs > 0 ? predictedTokens / (evalNs / 1e9) : 0;

        return {
            promptTokens,
            cacheTokens: 0,
            acceptedPrefixTokens: 0,
            promptPrefixReuseRate: 0,
            predictedTokens,
            ttftMs: roundMetric(ttftMs, 2),
            decodeMs: roundMetric(decodeMs, 2),
            decodeTokPerSec: roundMetric(decodeTokPerSec, 2),
            clientWallMs: roundMetric(safeWallMs, 2),
            draftTokens: 0,
            draftAcceptedTokens: 0,
            wastedDraftTokens: 0,
            draftAcceptanceRate: null,
            estimatedVerificationPasses: predictedTokens,
            meanAcceptanceLength: predictedTokens > 0 ? 1.0 : null,
            meanAcceptedDraftPerPass: predictedTokens > 0 ? 0 : null,
            speculativeTokenShare: 0,
            hasSpeculativeTelemetry: false
        };
    }

    const timings = payload?.timings || {};
    const usage = payload?.usage || {};
    const cacheTokens =
        toOptionalFiniteNonNegative(timings.cache_n) ??
        toOptionalFiniteNonNegative(usage?.prompt_tokens_details?.cached_tokens) ??
        0;
    const rawPromptN = toOptionalFiniteNonNegative(timings.prompt_n);
    const rawUsagePrompt = toOptionalFiniteNonNegative(usage.prompt_tokens);
    const promptEvalTokens =
        rawPromptN ??
        (rawUsagePrompt !== null ? Math.max(0, rawUsagePrompt - cacheTokens) : 0);
    const promptTokens = Math.max(rawUsagePrompt ?? 0, cacheTokens + promptEvalTokens);
    const acceptedPrefixTokens = Math.min(cacheTokens, promptTokens);
    const promptPrefixReuseRate =
        promptTokens > 0 ? roundMetric(acceptedPrefixTokens / promptTokens, 4) : 0;
    const rawPromptMs = toOptionalFiniteNonNegative(timings.prompt_ms);
    const predictedTokens =
        toOptionalFiniteNonNegative(timings.predicted_n) ??
        toOptionalFiniteNonNegative(usage.completion_tokens) ??
        0;
    const decodeMs = toOptionalFiniteNonNegative(timings.predicted_ms) ?? 0;
    const ttftMs =
        rawPromptMs !== null && rawPromptMs > 0
            ? rawPromptMs
            : (rawPromptMs === 0 && promptEvalTokens === 0 && cacheTokens > 0
                ? Math.max(0, safeWallMs - decodeMs)
                : safeWallMs);
    const rawDecodeRate = toOptionalFiniteNonNegative(timings.predicted_per_second);
    const decodeTokPerSec = rawDecodeRate && rawDecodeRate > 0
        ? rawDecodeRate
        : (decodeMs > 0 ? predictedTokens / (decodeMs / 1000) : 0);

    const rawDraftTokens = toOptionalFiniteNonNegative(timings.draft_n);
    const rawAcceptedTokens = toOptionalFiniteNonNegative(timings.draft_n_accepted);
    const draftTokens = rawDraftTokens ?? 0;
    const boundedAccepted =
        rawAcceptedTokens !== null ? Math.min(rawAcceptedTokens, draftTokens, predictedTokens > 0 ? predictedTokens : draftTokens) : 0;
    const wastedDraftTokens = Math.max(0, draftTokens - boundedAccepted);
    const draftAcceptanceRate =
        draftTokens > 0 ? roundMetric(boundedAccepted / draftTokens, 4) : null;
    const speculativeTokenShare =
        predictedTokens > 0 && draftTokens > 0
            ? roundMetric(Math.min(boundedAccepted, predictedTokens) / predictedTokens, 4)
            : 0;

    let estimatedVerificationPasses = predictedTokens;
    let meanAcceptanceLength = predictedTokens > 0 ? 1.0 : null;
    let meanAcceptedDraftPerPass = predictedTokens > 0 ? 0 : null;
    if (draftTokens > 0 && predictedTokens > 0) {
        const minPassesFromMaxBurst = safeDraftNMax > 0 ? Math.ceil(draftTokens / safeDraftNMax) : 1;
        estimatedVerificationPasses = Math.max(
            1,
            predictedTokens - boundedAccepted,
            minPassesFromMaxBurst
        );
        meanAcceptanceLength = roundMetric(predictedTokens / estimatedVerificationPasses, 4);
        meanAcceptedDraftPerPass = roundMetric(boundedAccepted / estimatedVerificationPasses, 4);
    }

    return {
        promptTokens,
        cacheTokens,
        acceptedPrefixTokens,
        promptPrefixReuseRate,
        predictedTokens,
        ttftMs: roundMetric(ttftMs, 2),
        decodeMs: roundMetric(decodeMs, 2),
        decodeTokPerSec: roundMetric(decodeTokPerSec, 2),
        clientWallMs: roundMetric(safeWallMs, 2),
        draftTokens,
        draftAcceptedTokens: boundedAccepted,
        wastedDraftTokens,
        draftAcceptanceRate,
        estimatedVerificationPasses,
        meanAcceptanceLength,
        meanAcceptedDraftPerPass,
        speculativeTokenShare,
        hasSpeculativeTelemetry: draftTokens > 0
    };
}

export function summarizeConcurrencyStep({ concurrency, batchWallMs, samples, baselineC1Throughput = null, baselineC1P50WallMs = null }) {
    const okSamples = samples.filter((s) => !s.errorCode);
    const errorCount = samples.length - okSamples.length;
    const totalPredictedTokens = okSamples.reduce((acc, s) => acc + (s.predictedTokens || 0), 0);
    const totalDraftTokens = okSamples.reduce((acc, s) => acc + (s.draftTokens || 0), 0);
    const totalAcceptedTokens = okSamples.reduce((acc, s) => acc + (s.draftAcceptedTokens || 0), 0);
    const totalWastedDraftTokens = Math.max(0, totalDraftTokens - totalAcceptedTokens);
    const totalAcceptedPrefixTokens = okSamples.reduce(
        (acc, s) => acc + (s.acceptedPrefixTokens ?? s.cacheTokens ?? 0),
        0
    );
    const totalVerificationPasses = okSamples.reduce(
        (acc, s) =>
            acc
            + (Number.isFinite(s.estimatedVerificationPasses) && s.estimatedVerificationPasses > 0
                ? s.estimatedVerificationPasses
                : Math.max(0, (s.predictedTokens || 0) - (s.draftAcceptedTokens || 0))),
        0
    );
    const pooledMeanAcceptanceLength =
        totalVerificationPasses > 0 && totalPredictedTokens > 0
            ? roundMetric(totalPredictedTokens / totalVerificationPasses, 4)
            : null;
    const meanAcceptedPrefixTokens =
        okSamples.length > 0 ? roundMetric(totalAcceptedPrefixTokens / okSamples.length, 2) : null;

    const safeBatchWallMs = Math.max(0.01, toOptionalFiniteNonNegative(batchWallMs) ?? 0.01);
    const aggregateThroughputTokPerSec =
        okSamples.length > 0 ? totalPredictedTokens / (safeBatchWallMs / 1000) : 0;

    const wallLatencies = okSamples.map((s) => s.clientWallMs).filter((v) => Number.isFinite(v));
    const slotDecodeRates = okSamples.map((s) => s.decodeTokPerSec).filter((v) => Number.isFinite(v) && v > 0);

    const meanWallMs = wallLatencies.length > 0
        ? wallLatencies.reduce((a, b) => a + b, 0) / wallLatencies.length
        : null;
    const p50WallMs = wallLatencies.length > 0
        ? computeNearestRankPercentile(wallLatencies, 0.50)
        : null;
    const p95WallMs = wallLatencies.length > 0
        ? computeNearestRankPercentile(wallLatencies, 0.95)
        : null;
    const meanSlotDecodeTokPerSec = slotDecodeRates.length > 0
        ? slotDecodeRates.reduce((a, b) => a + b, 0) / slotDecodeRates.length
        : null;

    const pooledDraftAcceptanceRate =
        totalDraftTokens > 0 ? roundMetric(totalAcceptedTokens / totalDraftTokens, 4) : null;
    const throughputGainVsC1X =
        baselineC1Throughput && baselineC1Throughput > 0 && aggregateThroughputTokPerSec > 0
            ? roundMetric(aggregateThroughputTokPerSec / baselineC1Throughput, 3)
            : (concurrency === 1 && okSamples.length > 0 && aggregateThroughputTokPerSec > 0 ? 1.0 : null);
    const p95QueueAmplificationX =
        baselineC1P50WallMs && baselineC1P50WallMs > 0 && p95WallMs !== null
            ? roundMetric(p95WallMs / baselineC1P50WallMs, 2)
            : (concurrency === 1 && p95WallMs !== null ? 1.0 : null);

    return {
        concurrency,
        completedRequests: okSamples.length,
        errorCount,
        batchWallMs: roundMetric(safeBatchWallMs, 2),
        totalPredictedTokens,
        aggregateThroughputTokPerSec: roundMetric(aggregateThroughputTokPerSec, 2),
        throughputGainVsC1X,
        meanSlotDecodeTokPerSec: roundMetric(meanSlotDecodeTokPerSec, 2),
        meanClientWallMs: roundMetric(meanWallMs, 2),
        p50ClientWallMs: roundMetric(p50WallMs, 2),
        p95ClientWallMs: roundMetric(p95WallMs, 2),
        p95QueueAmplificationX,
        totalDraftTokens,
        totalAcceptedTokens,
        totalWastedDraftTokens,
        pooledDraftAcceptanceRate,
        totalVerificationPasses,
        pooledMeanAcceptanceLength,
        meanAcceptedPrefixTokens
    };
}

export function buildPrefixReuseProbeSummary(coldPrefixRes = {}, warmPrefixRes = {}) {
    const coldOk = Boolean(coldPrefixRes && !coldPrefixRes.errorCode);
    const warmOk = Boolean(warmPrefixRes && !warmPrefixRes.errorCode);
    return {
        coldErrorCode: coldPrefixRes?.errorCode ?? null,
        coldPromptTokens: coldOk ? (coldPrefixRes.promptTokens ?? null) : null,
        coldAcceptedPrefixTokens: coldOk ? (coldPrefixRes.acceptedPrefixTokens ?? 0) : null,
        coldTtftMs: coldOk ? (coldPrefixRes.ttftMs ?? null) : null,
        warmErrorCode: warmPrefixRes?.errorCode ?? null,
        warmPromptTokens: warmOk ? (warmPrefixRes.promptTokens ?? null) : null,
        warmAcceptedPrefixTokens: warmOk ? (warmPrefixRes.acceptedPrefixTokens ?? 0) : null,
        warmPromptPrefixReuseRate: warmOk ? (warmPrefixRes.promptPrefixReuseRate ?? 0) : null,
        warmTtftMs: warmOk ? (warmPrefixRes.ttftMs ?? null) : null,
        warmMeanAcceptanceLength: warmOk ? (warmPrefixRes.meanAcceptanceLength ?? null) : null
    };
}

export function compareAgainstLoopMaxReference({
    speculativeMode,
    draftNMax = 0,
    domainSamples = [],
    prefixReuseProbe = null
}) {
    const validAcceptanceLengths = domainSamples
        .map((d) => d.meanAcceptanceLength)
        .filter((v) => v !== null && v !== undefined && Number.isFinite(v) && v > 0);
    const meanAcceptanceLength = validAcceptanceLengths.length > 0
        ? roundMetric(
              validAcceptanceLengths.reduce((a, b) => a + b, 0) / validAcceptanceLengths.length,
              4
          )
        : null;
    const maxAcceptanceLength = validAcceptanceLengths.length > 0
        ? roundMetric(Math.max(...validAcceptanceLengths), 4)
        : null;
    const theoreticalCeilingTokens = Math.max(1, (toOptionalFiniteNonNegative(draftNMax) ?? 0) + 1);

    return {
        referencePaper: LOOPMAX_REFERENCE_YARDSTICK.paper,
        speculativeMode,
        draftNMax,
        theoreticalSinglePassCeilingTokens: theoreticalCeilingTokens,
        observedMeanAcceptanceLengthTokens: meanAcceptanceLength,
        observedMaxAcceptanceLengthTokens: maxAcceptanceLength,
        loopMaxPublishedMeanAcceptanceTokens:
            LOOPMAX_REFERENCE_YARDSTICK.publishedMeanAcceptanceLengthTokens,
        loopMaxPublishedAvgSpeedupX: LOOPMAX_REFERENCE_YARDSTICK.publishedAverageSpeedupX,
        gapToLoopMaxMeanAcceptanceX:
            meanAcceptanceLength && meanAcceptanceLength > 0
                ? roundMetric(
                      LOOPMAX_REFERENCE_YARDSTICK.publishedMeanAcceptanceLengthTokens
                          / meanAcceptanceLength,
                      2
                  )
                : null,
        warmAcceptedPrefixTokens:
            typeof prefixReuseProbe?.warmAcceptedPrefixTokens === 'number' &&
            Number.isFinite(prefixReuseProbe.warmAcceptedPrefixTokens)
                ? prefixReuseProbe.warmAcceptedPrefixTokens
                : null,
        warmPromptPrefixReuseRate:
            typeof prefixReuseProbe?.warmPromptPrefixReuseRate === 'number' &&
            Number.isFinite(prefixReuseProbe.warmPromptPrefixReuseRate)
                ? prefixReuseProbe.warmPromptPrefixReuseRate
                : null,
        architecturalNote: LOOPMAX_REFERENCE_YARDSTICK.architecturalRequirement
    };
}

export function compareAgainstDstreamerFrontier({
    speculativeMode,
    draftKvOverheadRatio = 0,
    domainSamples = [],
    concurrencyLadder = []
}) {
    const validDomainAcceptance = domainSamples
        .map((d) => d.draftAcceptanceRate)
        .filter((r) => r !== null && Number.isFinite(r));
    const meanDomainAcceptanceRate = validDomainAcceptance.length > 0
        ? roundMetric(
              validDomainAcceptance.reduce((a, b) => a + b, 0) / validDomainAcceptance.length,
              4
          )
        : null;
    const minDomainAcceptanceRate = validDomainAcceptance.length > 0
        ? roundMetric(Math.min(...validDomainAcceptance), 4)
        : null;
    const maxDomainAcceptanceRate = validDomainAcceptance.length > 0
        ? roundMetric(Math.max(...validDomainAcceptance), 4)
        : null;

    const c1 = concurrencyLadder.find((s) => s.concurrency === 1 && s.completedRequests > 0) || null;
    const validSteps = concurrencyLadder.filter((s) => s.completedRequests > 0);
    const comparableSteps = validSteps.filter(
        (s) =>
            s.concurrency >= 2 &&
            s.completedRequests >= 2 &&
            typeof s.throughputGainVsC1X === 'number' &&
            Number.isFinite(s.throughputGainVsC1X) &&
            s.throughputGainVsC1X > 0 &&
            typeof s.p95QueueAmplificationX === 'number' &&
            Number.isFinite(s.p95QueueAmplificationX)
    );
    const fullComparableSteps = comparableSteps.filter((s) => s.completedRequests >= s.concurrency);
    const candidatePeakSteps =
        fullComparableSteps.length > 0
            ? fullComparableSteps
            : comparableSteps.length > 0
                ? comparableSteps
                : validSteps;
    const effectiveConcurrencyOf = (s) => Math.min(s.concurrency, s.completedRequests);
    const peakConcurrencyStep = candidatePeakSteps.reduce(
        (best, step) =>
            !best ||
            effectiveConcurrencyOf(step) > effectiveConcurrencyOf(best) ||
            (effectiveConcurrencyOf(step) === effectiveConcurrencyOf(best) &&
                step.concurrency > best.concurrency)
                ? step
                : best,
        null
    );
    const hasConcurrencyComparison =
        c1 !== null &&
        comparableSteps.length > 0 &&
        peakConcurrencyStep !== null;

    const validGains = comparableSteps
        .map((step) => step.throughputGainVsC1X)
        .filter((g) => typeof g === 'number' && Number.isFinite(g) && g > 0);
    const peakGainX =
        hasConcurrencyComparison && validGains.length > 0 ? Math.max(...validGains) : null;

    const slotSerialized =
        hasConcurrencyComparison &&
        peakConcurrencyStep.throughputGainVsC1X < 1.25 &&
        peakConcurrencyStep.p95QueueAmplificationX >=
            effectiveConcurrencyOf(peakConcurrencyStep) * 0.65;

    let regimeClassification = 'NON_SPECULATIVE_AUTOREGRESSIVE';
    if (speculativeMode === 'draft-mtp') {
        regimeClassification = !hasConcurrencyComparison
            ? 'IN_MODEL_KV_REUSE_MTP_INSUFFICIENT_CONCURRENCY_DATA'
            : slotSerialized
                ? 'IN_MODEL_KV_REUSE_MTP_SINGLE_SLOT_SERIALIZED'
                : 'IN_MODEL_KV_REUSE_MTP_BATCHED';
    } else if (speculativeMode === 'draft-dspark') {
        regimeClassification = !hasConcurrencyComparison
            ? 'SEPARATE_DRAFT_MODEL_INSUFFICIENT_CONCURRENCY_DATA'
            : slotSerialized
                ? 'SEPARATE_DRAFT_MODEL_SINGLE_SLOT_SERIALIZED'
                : 'SEPARATE_DRAFT_MODEL_BATCHED';
    }

    return {
        speculativeMode,
        draftKvOverheadRatio,
        regimeClassification,
        slotSerializedUnderConcurrency: hasConcurrencyComparison ? slotSerialized : null,
        meanDomainAcceptanceRate,
        acceptanceRange:
            minDomainAcceptanceRate !== null
                ? { min: minDomainAcceptanceRate, max: maxDomainAcceptanceRate }
                : null,
        c1AggregateTokPerSec: c1?.aggregateThroughputTokPerSec ?? null,
        peakAggregateTokPerSec:
            validSteps.length > 0
                ? validSteps.reduce(
                      (best, step) => Math.max(best, step.aggregateThroughputTokPerSec || 0),
                      0
                  )
                : null,
        peakThroughputGainVsC1X: peakGainX !== null ? roundMetric(peakGainX, 3) : null,
        dstreamerPublishedSpeedupX: DSTREAMER_REFERENCE_YARDSTICK.publishedMaxThroughputSpeedupX,
        gapToDstreamerBatchFrontierX:
            peakGainX !== null && peakGainX > 0
                ? roundMetric(DSTREAMER_REFERENCE_YARDSTICK.publishedMaxThroughputSpeedupX / peakGainX, 2)
                : null,
        peakConcurrencyP95AmplificationX: hasConcurrencyComparison
            ? (peakConcurrencyStep?.p95QueueAmplificationX ?? null)
            : null
    };
}

export function scrubReportStrings(obj) {
    const raw = JSON.stringify(obj, null, 2);
    const findings = scanTextForLeaks(raw, 'dstreamer_speculative_telemetry_report.json');
    if (findings.length > 0) {
        throw new Error(
            `Zero-leak guard triggered (${findings[0].rule}): sensitive string detected in serialized report`
        );
    }
    return raw;
}

async function isEndpointReachable(baseUrl, protocol) {
    const probeUrl = protocol === 'ollama' ? `${baseUrl}/api/tags` : `${baseUrl}/v1/models`;
    try {
        const res = await fetch(probeUrl, {
            method: 'GET',
            signal: AbortSignal.timeout(2500)
        });
        const ok = res.ok;
        await res.body?.cancel().catch(() => {});
        return ok;
    } catch {
        return false;
    }
}

async function fireBoundedCompletion({ chair, promptText, maxTokens = 96 }) {
    const t0 = performance.now();
    try {
        if (chair.protocol === 'ollama') {
            const res = await fetch(`${chair.baseUrl}/api/chat`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: chair.model,
                    messages: [{ role: 'user', content: promptText }],
                    think: false,
                    stream: false,
                    options: {
                        num_predict: maxTokens,
                        temperature: 0
                    }
                }),
                signal: AbortSignal.timeout(90000)
            });
            if (!res.ok) {
                await res.body?.cancel().catch(() => {});
                const wallMs = performance.now() - t0;
                return {
                    errorCode: `HTTP_${res.status}`,
                    clientWallMs: roundMetric(wallMs, 2)
                };
            }
            const json = await res.json();
            const wallMs = performance.now() - t0;
            return parseSpeculativeTimings(json, wallMs, 'ollama', chair.draftNMax);
        }

        const openaiPayload = {
            model: chair.model,
            messages: [{ role: 'user', content: promptText }],
            max_tokens: maxTokens,
            temperature: 0
        };
        if (/qwen4/i.test(chair.model)) {
            openaiPayload.chat_template_kwargs = {
                enable_thinking: false,
                reasoning_effort: 'off'
            };
        } else if (/inkling/i.test(chair.model)) {
            openaiPayload.reasoning_effort = 'low';
            openaiPayload.chat_template_kwargs = {
                enable_thinking: false,
                reasoning_effort: 'low'
            };
        }

        const res = await fetch(`${chair.baseUrl}/v1/chat/completions`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(openaiPayload),
            signal: AbortSignal.timeout(90000)
        });
        if (!res.ok) {
            await res.body?.cancel().catch(() => {});
            const wallMs = performance.now() - t0;
            return {
                errorCode: `HTTP_${res.status}`,
                clientWallMs: roundMetric(wallMs, 2)
            };
        }
        const json = await res.json();
        const wallMs = performance.now() - t0;
        return parseSpeculativeTimings(json, wallMs, 'openai', chair.draftNMax);
    } catch (err) {
        const SAFE_ERR_RE = /^(?:TimeoutError|AbortError|ECONNREFUSED|ECONNRESET|ETIMEDOUT|UND_ERR_[A-Z_]+)$/;
        const safeCode =
            [err?.cause?.code, err?.code, err?.name]
                .map((v) => String(v || ''))
                .find((v) => SAFE_ERR_RE.test(v)) || 'REQUEST_ERROR';
        return {
            errorCode: safeCode,
            clientWallMs: roundMetric(performance.now() - t0, 2)
        };
    }
}

export function runSelfTest() {
    // 1. Concurrency clamp invariant (AGENTS.md Rule 3: never flood > 8)
    assert.deepEqual(parseBoundedConcurrencyLevels('1,2,4,8,32,256'), [1, 2, 4, 8]);
    assert.deepEqual(parseBoundedConcurrencyLevels('invalid,0,-5'), [1, 2, 4, 8]);

    // 2. Endpoint URL validation + whitespace fallback + credential rejection
    assert.equal(
        parseSafeEndpointUrl('http://127.0.0.1:18080/', 'http://127.0.0.1:18080'),
        'http://127.0.0.1:18080'
    );
    assert.equal(
        parseSafeEndpointUrl('   ', 'http://127.0.0.1:18080/'),
        'http://127.0.0.1:18080'
    );
    assert.throws(
        () => parseSafeEndpointUrl('http://user:pass@127.0.0.1:18080'),
        /Credentials in endpoint URL/
    );
    assert.throws(
        () => parseSafeEndpointUrl('file:///etc/passwd'),
        /Unsupported endpoint protocol/
    );

    // 3. llama-server draft-mtp / draft-dspark timing parser + null coercion guard
    const mtpParsed = parseSpeculativeTimings(
        {
            usage: { prompt_tokens: 48, completion_tokens: 40 },
            timings: {
                cache_n: 0,
                prompt_n: 48,
                prompt_ms: 190.5,
                predicted_n: 40,
                predicted_ms: 500.0,
                predicted_per_second: 80.0,
                draft_n: 32,
                draft_n_accepted: 28
            }
        },
        700.0,
        'openai'
    );
    assert.equal(mtpParsed.draftTokens, 32);
    assert.equal(mtpParsed.draftAcceptedTokens, 28);
    assert.equal(mtpParsed.wastedDraftTokens, 4);
    assert.equal(mtpParsed.draftAcceptanceRate, 0.875);
    assert.equal(mtpParsed.speculativeTokenShare, 0.7);
    assert.equal(mtpParsed.hasSpeculativeTelemetry, true);

    const nullTimingsParsed = parseSpeculativeTimings(
        {
            usage: { prompt_tokens: 20, completion_tokens: 10 },
            timings: { prompt_ms: null, draft_n: null, draft_n_accepted: null }
        },
        310.0,
        'openai'
    );
    assert.equal(nullTimingsParsed.ttftMs, 310);
    assert.equal(nullTimingsParsed.draftTokens, 0);
    assert.equal(nullTimingsParsed.draftAcceptanceRate, null);
    assert.equal(nullTimingsParsed.hasSpeculativeTelemetry, false);

    // 4. Concurrency step summary + single-slot serialization detector
    const c1Step = summarizeConcurrencyStep({
        concurrency: 1,
        batchWallMs: 1000,
        samples: [
            {
                predictedTokens: 80,
                decodeTokPerSec: 80,
                clientWallMs: 1000,
                draftTokens: 60,
                draftAcceptedTokens: 48
            }
        ]
    });
    assert.equal(c1Step.aggregateThroughputTokPerSec, 80);
    assert.equal(c1Step.pooledDraftAcceptanceRate, 0.8);

    const c4Step = summarizeConcurrencyStep({
        concurrency: 4,
        batchWallMs: 3950,
        samples: [
            { predictedTokens: 80, decodeTokPerSec: 80, clientWallMs: 1000, draftTokens: 60, draftAcceptedTokens: 48 },
            { predictedTokens: 80, decodeTokPerSec: 80, clientWallMs: 1980, draftTokens: 60, draftAcceptedTokens: 47 },
            { predictedTokens: 80, decodeTokPerSec: 80, clientWallMs: 2960, draftTokens: 60, draftAcceptedTokens: 49 },
            { predictedTokens: 80, decodeTokPerSec: 80, clientWallMs: 3950, draftTokens: 60, draftAcceptedTokens: 48 }
        ],
        baselineC1Throughput: c1Step.aggregateThroughputTokPerSec,
        baselineC1P50WallMs: c1Step.p50ClientWallMs
    });
    assert.ok(c4Step.throughputGainVsC1X > 0.98 && c4Step.throughputGainVsC1X < 1.05);
    assert.ok(c4Step.p95QueueAmplificationX >= 3.8);

    const yardstick = compareAgainstDstreamerFrontier({
        speculativeMode: 'draft-mtp',
        draftKvOverheadRatio: 0,
        domainSamples: [{ draftAcceptanceRate: 0.85 }, { draftAcceptanceRate: 0.75 }],
        concurrencyLadder: [c1Step, c4Step]
    });
    assert.equal(yardstick.regimeClassification, 'IN_MODEL_KV_REUSE_MTP_SINGLE_SLOT_SERIALIZED');
    assert.equal(yardstick.slotSerializedUnderConcurrency, true);
    assert.equal(yardstick.meanDomainAcceptanceRate, 0.8);

    // 5. Whitespace numeric coercion + C=1 missing baseline guard + zero-leak scrubber
    const wsTimings = parseSpeculativeTimings(
        {
            usage: { prompt_tokens: 10, completion_tokens: 5 },
            timings: { prompt_ms: 0, cache_n: 10, prompt_n: 0, predicted_ms: 50, draft_n: '   ', draft_n_accepted: '\t' }
        },
        80.0,
        'openai'
    );
    assert.equal(wsTimings.draftTokens, 0);
    assert.equal(wsTimings.draftAcceptanceRate, null);
    assert.equal(wsTimings.ttftMs, 30);

    const noC1Frontier = compareAgainstDstreamerFrontier({
        speculativeMode: 'draft-mtp',
        domainSamples: [],
        concurrencyLadder: [{ concurrency: 2, completedRequests: 2, aggregateThroughputTokPerSec: 64, throughputGainVsC1X: null, p95QueueAmplificationX: null }]
    });
    assert.equal(noC1Frontier.c1AggregateTokPerSec, null);
    assert.equal(noC1Frontier.regimeClassification, 'IN_MODEL_KV_REUSE_MTP_INSUFFICIENT_CONCURRENCY_DATA');
    assert.equal(noC1Frontier.slotSerializedUnderConcurrency, null);
    assert.equal(noC1Frontier.peakThroughputGainVsC1X, null);

    const c2SerializedFrontier = compareAgainstDstreamerFrontier({
        speculativeMode: 'draft-dspark',
        domainSamples: [{ draftAcceptanceRate: 0.55 }],
        concurrencyLadder: [
            { concurrency: 1, completedRequests: 1, aggregateThroughputTokPerSec: 36, throughputGainVsC1X: 1.0, p95QueueAmplificationX: 1.0 },
            { concurrency: 2, completedRequests: 2, aggregateThroughputTokPerSec: 35, throughputGainVsC1X: 0.972, p95QueueAmplificationX: 1.98 },
            { concurrency: 8, completedRequests: 2, errorCount: 6, aggregateThroughputTokPerSec: 35, throughputGainVsC1X: 0.972, p95QueueAmplificationX: 1.98 }
        ]
    });
    assert.equal(c2SerializedFrontier.regimeClassification, 'SEPARATE_DRAFT_MODEL_SINGLE_SLOT_SERIALIZED');
    assert.equal(c2SerializedFrontier.slotSerializedUnderConcurrency, true);

    const multiWaveC2Serialized = compareAgainstDstreamerFrontier({
        speculativeMode: 'draft-mtp',
        domainSamples: [{ draftAcceptanceRate: 0.8 }],
        concurrencyLadder: [
            { concurrency: 1, completedRequests: 4, aggregateThroughputTokPerSec: 60, throughputGainVsC1X: 1.0, p95QueueAmplificationX: 1.0 },
            { concurrency: 2, completedRequests: 8, aggregateThroughputTokPerSec: 59, throughputGainVsC1X: 0.983, p95QueueAmplificationX: 1.96 }
        ]
    });
    assert.equal(multiWaveC2Serialized.regimeClassification, 'IN_MODEL_KV_REUSE_MTP_SINGLE_SLOT_SERIALIZED');
    assert.equal(multiWaveC2Serialized.slotSerializedUnderConcurrency, true);

    const c1OnlyFrontier = compareAgainstDstreamerFrontier({
        speculativeMode: 'draft-mtp',
        domainSamples: [],
        concurrencyLadder: [
            { concurrency: 1, completedRequests: 1, aggregateThroughputTokPerSec: 60, throughputGainVsC1X: 1.0, p95QueueAmplificationX: 1.0 },
            { concurrency: 2, completedRequests: 0, errorCount: 2, aggregateThroughputTokPerSec: 0, throughputGainVsC1X: null, p95QueueAmplificationX: null }
        ]
    });
    assert.equal(c1OnlyFrontier.regimeClassification, 'IN_MODEL_KV_REUSE_MTP_INSUFFICIENT_CONCURRENCY_DATA');
    assert.equal(c1OnlyFrontier.peakThroughputGainVsC1X, null);
    assert.equal(c1OnlyFrontier.peakConcurrencyP95AmplificationX, null);

    assert.throws(
        () => scrubReportStrings({ leakedUrl: 'http://' + ['192', '168', '1', '225'].join('.') }),
        /Zero-leak guard triggered/
    );

    // 6. LoopMax (arXiv:2612.11533) meanAcceptanceLength, non-inclusive usage.prompt_tokens, & failed prefix probe invariants
    const dsparkSample = parseSpeculativeTimings(
        {
            usage: { prompt_tokens: 30, completion_tokens: 45 },
            timings: {
                cache_n: 90,
                prompt_n: 30,
                prompt_ms: 42.0,
                predicted_n: 45,
                predicted_ms: 950.0,
                predicted_per_second: 47.37,
                draft_n: 45,
                draft_n_accepted: 36
            }
        },
        1005.0,
        'openai',
        5
    );
    assert.equal(dsparkSample.promptTokens, 120);
    assert.equal(dsparkSample.acceptedPrefixTokens, 90);
    assert.equal(dsparkSample.promptPrefixReuseRate, 0.75);
    assert.equal(dsparkSample.estimatedVerificationPasses, 9);
    assert.equal(dsparkSample.meanAcceptanceLength, 5.0);
    assert.equal(dsparkSample.meanAcceptedDraftPerPass, 4.0);

    const failedWarmProbe = buildPrefixReuseProbeSummary(
        dsparkSample,
        { errorCode: 'HTTP_503', clientWallMs: 12.4 }
    );
    assert.equal(failedWarmProbe.coldAcceptedPrefixTokens, 90);
    assert.equal(failedWarmProbe.warmErrorCode, 'HTTP_503');
    assert.equal(failedWarmProbe.warmAcceptedPrefixTokens, null);
    assert.equal(failedWarmProbe.warmPromptPrefixReuseRate, null);

    const failedProbeLoopMaxCmp = compareAgainstLoopMaxReference({
        speculativeMode: 'draft-dspark',
        draftNMax: 5,
        domainSamples: [dsparkSample],
        prefixReuseProbe: failedWarmProbe
    });
    assert.equal(failedProbeLoopMaxCmp.warmAcceptedPrefixTokens, null);
    assert.equal(failedProbeLoopMaxCmp.warmPromptPrefixReuseRate, null);

    const loopMaxCmp = compareAgainstLoopMaxReference({
        speculativeMode: 'draft-dspark',
        draftNMax: 5,
        domainSamples: [dsparkSample],
        prefixReuseProbe: {
            warmAcceptedPrefixTokens: dsparkSample.acceptedPrefixTokens,
            warmPromptPrefixReuseRate: dsparkSample.promptPrefixReuseRate
        }
    });
    assert.equal(loopMaxCmp.theoreticalSinglePassCeilingTokens, 6);
    assert.equal(loopMaxCmp.observedMeanAcceptanceLengthTokens, 5.0);
    assert.equal(loopMaxCmp.gapToLoopMaxMeanAcceptanceX, 3.2);
    assert.equal(loopMaxCmp.warmAcceptedPrefixTokens, 90);

    console.log('[benchmark_dstreamer_speculative_telemetry] --self-test: ALL 12 GATES PASSED');
}

export async function runLiveSpeculativeTelemetry() {
    const sessionNonce = crypto.randomBytes(4).toString('hex');
    const concurrencyLevels = parseBoundedConcurrencyLevels(
        process.env.DSTREAMER_CONCURRENCY || '1,2,4,8'
    );

    const firstChairUrl = parseSafeEndpointUrl(
        process.env.FIRST_CHAIR_URL,
        'http://127.0.0.1:18080'
    );
    const secondChairUrl = parseSafeEndpointUrl(
        process.env.SECOND_CHAIR_URL,
        'http://127.0.0.1:18080'
    );
    const thirdChairUrl = parseSafeEndpointUrl(
        process.env.THIRD_CHAIR_URL,
        'http://127.0.0.1:11434'
    );
    const firstChairModel = process.env.FIRST_CHAIR_MODEL || 'inkling-2-mini:ud-iq4_xs-dspark';
    const secondChairModel = process.env.SECOND_CHAIR_MODEL || 'qwen4-35b-a3b:arete-wave82';

    const chairs = [
        {
            chairId: 'first_chair_separate_draft_dspark',
            role: '1st Chair (Dual Turing 22.5GB, llama-server --spec-type draft-dspark n_max=5, --parallel 1)',
            protocol: 'openai',
            baseUrl: firstChairUrl,
            model: firstChairModel,
            speculativeMode: 'draft-dspark',
            draftNMax: 5,
            draftKvOverheadRatio: 0.16,
            explicitlyConfigured: true,
            maxTokens: 112
        },
        {
            chairId: 'second_chair_inmodel_mtp',
            role: '2nd Chair (Dual Ampere 24.5GB, llama-server --spec-type draft-mtp n_max=2, --parallel 1)',
            protocol: 'openai',
            baseUrl: secondChairUrl,
            model: secondChairModel,
            speculativeMode: 'draft-mtp',
            draftNMax: 2,
            draftKvOverheadRatio: 0,
            explicitlyConfigured: Boolean(
                (process.env.SECOND_CHAIR_URL && secondChairUrl !== firstChairUrl) ||
                    (process.env.SECOND_CHAIR_MODEL && secondChairModel !== firstChairModel)
            ),
            maxTokens: 128
        },
        {
            chairId: 'third_chair_autoregressive_e2b',
            role: '3rd Chair (Single Turing 11GB, Ollama gemma4:e2b non-speculative autoregressive)',
            protocol: 'ollama',
            baseUrl: thirdChairUrl,
            model: process.env.THIRD_CHAIR_MODEL || 'gemma4:e2b',
            speculativeMode: 'none',
            draftNMax: 0,
            draftKvOverheadRatio: 0,
            explicitlyConfigured: true,
            maxTokens: 96
        }
    ];

    const chairReports = {};

    for (const chair of chairs) {
        if (!chair.explicitlyConfigured) {
            chairReports[chair.chairId] = {
                role: chair.role,
                model: chair.model,
                status: 'SKIPPED_NOT_DISTINCTLY_CONFIGURED'
            };
            continue;
        }

        const reachable = await isEndpointReachable(chair.baseUrl, chair.protocol);
        if (!reachable) {
            chairReports[chair.chairId] = {
                role: chair.role,
                model: chair.model,
                status: 'OFFLINE_OR_DEDICATED_STAGING'
            };
            continue;
        }

        console.log(`\n[DStreamer Telemetry] Benchmarking ${chair.chairId} (${chair.model}, spec=${chair.speculativeMode})...`);

        // Suite A: Task-Domain Acceptance Sensitivity at C = 1
        const domainSamples = [];
        for (const workload of TASK_DOMAIN_WORKLOADS) {
            const coldPrompt = `[SESSION:${sessionNonce}:${chair.chairId}:${workload.domainId}]\n${workload.promptTemplate}`;
            const res = await fireBoundedCompletion({
                chair,
                promptText: coldPrompt,
                maxTokens: chair.maxTokens
            });
            const row = {
                domainId: workload.domainId,
                expectedEntropyClass: workload.expectedEntropyClass,
                ...res
            };
            domainSamples.push(row);
            console.log(
                `  [Domain C=1] ${workload.domainId} -> decode=${res.decodeTokPerSec ?? 'ERR'} tok/s | ` +
                `draft=${res.draftAcceptedTokens ?? 0}/${res.draftTokens ?? 0} ` +
                `(accept=${res.draftAcceptanceRate !== null && res.draftAcceptanceRate !== undefined ? (res.draftAcceptanceRate * 100).toFixed(1) + '%' : 'N/A'}, ` +
                `meanAcceptLen=${res.meanAcceptanceLength ?? 'N/A'} tok/pass, prefixAccepted=${res.acceptedPrefixTokens ?? 0})`
            );
        }

        // Suite A2: Shared-Prefix KV Reuse Probe (measures live `acceptedPrefixTokens` / `cache_n` on warm turn 2)
        const sharedPrefixContext =
            `[PREFIX_PROBE:${sessionNonce}:${chair.chairId}] ` +
            'Shared architectural context: A speculative decoding engine verifies K draft tokens against one target forward pass, ' +
            'committing between 1 and K+1 tokens per verification step while reusing identical prompt KV prefix blocks across consecutive turns. '.repeat(3);
        const coldPrefixRes = await fireBoundedCompletion({
            chair,
            promptText: `${sharedPrefixContext}\nQuestion 1: Return JSON {"turn": 1, "maxCommittedPerStep": "K+1"}.`,
            maxTokens: 64
        });
        const warmPrefixRes = await fireBoundedCompletion({
            chair,
            promptText: `${sharedPrefixContext}\nQuestion 2: Return JSON {"turn": 2, "prefixCached": true}.`,
            maxTokens: 64
        });
        const prefixReuseProbe = buildPrefixReuseProbeSummary(coldPrefixRes, warmPrefixRes);
        console.log(
            `  [Prefix Probe] coldPrefix=${prefixReuseProbe.coldAcceptedPrefixTokens ?? 'ERR'}/${prefixReuseProbe.coldPromptTokens ?? 'ERR'} (ttft=${prefixReuseProbe.coldTtftMs ?? 'ERR'}ms) -> ` +
            `warmPrefix=${prefixReuseProbe.warmAcceptedPrefixTokens ?? 'ERR'}/${prefixReuseProbe.warmPromptTokens ?? 'ERR'} ` +
            `(${prefixReuseProbe.warmPromptPrefixReuseRate !== null ? (prefixReuseProbe.warmPromptPrefixReuseRate * 100).toFixed(1) + '%' : 'ERR'}, ttft=${prefixReuseProbe.warmTtftMs ?? 'ERR'}ms)`
        );

        // Suite B: Bounded Rising-Concurrency Frontier C in {1, 2, 4, 8}
        const concurrencyLadder = [];
        let baselineC1Throughput = null;
        let baselineC1P50WallMs = null;

        for (const c of concurrencyLevels) {
            const prompts = Array.from({ length: c }, (_, idx) => (
                `[CONC_NONCE:${sessionNonce}:${chair.chairId}:c${c}:r${idx}] ` +
                `Write a compact JavaScript function \`parsePort_${c}_${idx}(val)\` that returns a valid TCP port (1..65535) or null. Code only.`
            ));
            const batchT0 = performance.now();
            const rawResults = await Promise.all(
                prompts.map((promptText) =>
                    fireBoundedCompletion({
                        chair,
                        promptText,
                        maxTokens: 96
                    })
                )
            );
            const batchWallMs = performance.now() - batchT0;
            const summary = summarizeConcurrencyStep({
                concurrency: c,
                batchWallMs,
                samples: rawResults,
                baselineC1Throughput,
                baselineC1P50WallMs
            });
            if (c === 1 && summary.completedRequests > 0 && batchWallMs > 0) {
                baselineC1Throughput = summary.totalPredictedTokens / (batchWallMs / 1000);
                baselineC1P50WallMs = summary.p50ClientWallMs;
            }
            concurrencyLadder.push(summary);
            console.log(
                `  [Concurrency C=${c}] agg=${summary.aggregateThroughputTokPerSec} tok/s (${summary.throughputGainVsC1X ?? 'N/A'}x vs C=1) | ` +
                `p50=${summary.p50ClientWallMs}ms p95=${summary.p95ClientWallMs}ms (${summary.p95QueueAmplificationX ?? 'N/A'}x) | ` +
                `accept=${summary.pooledDraftAcceptanceRate !== null ? (summary.pooledDraftAcceptanceRate * 100).toFixed(1) + '%' : 'N/A'}`
            );
        }

        const frontierAnalysis = compareAgainstDstreamerFrontier({
            speculativeMode: chair.speculativeMode,
            draftKvOverheadRatio: chair.draftKvOverheadRatio,
            domainSamples,
            concurrencyLadder
        });
        const loopMaxAnalysis = compareAgainstLoopMaxReference({
            speculativeMode: chair.speculativeMode,
            draftNMax: chair.draftNMax,
            domainSamples,
            prefixReuseProbe
        });

        chairReports[chair.chairId] = {
            role: chair.role,
            model: chair.model,
            status: 'COMPLETED',
            speculativeMode: chair.speculativeMode,
            draftNMax: chair.draftNMax,
            draftKvOverheadRatio: chair.draftKvOverheadRatio,
            domainSensitivityAtC1: domainSamples,
            sharedPrefixKvReuseProbe: prefixReuseProbe,
            risingConcurrencyLadder: concurrencyLadder,
            dstreamerFrontierComparison: frontierAnalysis,
            loopMaxReferenceComparison: loopMaxAnalysis
        };
    }

    const report = {
        benchmark: 'DStreamer & LoopMax Reference Speculative Acceptance, Prefix-Reuse & Concurrency Telemetry',
        papers: ['arXiv:2612.04814', 'arXiv:2612.11533'],
        date: '2026-12-08',
        constraints: {
            blackBoxHttpOnly: true,
            kernelSurgeryAttempted: false,
            maxConcurrencyHardCap: MAX_SAFE_CONCURRENCY,
            zeroMockedTelemetry: true,
            zeroMockedLoopMaxKernel: true
        },
        referenceYardstick: DSTREAMER_REFERENCE_YARDSTICK,
        loopMaxReferenceYardstick: LOOPMAX_REFERENCE_YARDSTICK,
        chairs: chairReports
    };

    const outPath = process.env.DSTREAMER_OUT || DEFAULT_OUT_PATH;
    const serialized = scrubReportStrings(report);
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, serialized + '\n', 'utf8');
    const relOut = path.relative(REPO_ROOT, outPath);
    const baseOut = path.basename(outPath);
    const safeOutLabel =
        !relOut.startsWith('..') &&
        !path.isAbsolute(relOut) &&
        scanTextForLeaks(relOut, 'stdout').length === 0
            ? relOut
            : (scanTextForLeaks(baseOut, 'stdout').length === 0
                ? baseOut
                : 'REDACTED_REPORT_FILENAME');
    console.log(`\n[DStreamer Telemetry] Saved zero-leak report -> ${safeOutLabel}`);
    return report;
}

function safeRealpathOrResolve(p) {
    try {
        return fs.realpathSync(p);
    } catch {
        return path.resolve(p);
    }
}

const isMain = Boolean(
    process.argv[1] &&
        safeRealpathOrResolve(process.argv[1]) === safeRealpathOrResolve(__filename)
);
if (isMain) {
    if (process.argv.includes('--self-test')) {
        runSelfTest();
    } else {
        runLiveSpeculativeTelemetry().catch((err) => {
            const msg = String(err?.message || 'Fatal error');
            const safeMsg = scanTextForLeaks(msg, 'stderr').length === 0 ? msg : 'Redacted error (zero-leak guard)';
            console.error('[DStreamer Telemetry] Fatal error:', safeMsg);
            process.exit(1);
        });
    }
}
