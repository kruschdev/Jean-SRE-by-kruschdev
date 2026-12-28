#!/usr/bin/env node
/**
 * @file eval_checkpoint_riemann.js
 * @description CLI driver for Riemann-8K Section 5.4 & Section 4.2 checkpoint evaluation
 * and paired base-vs-tuned attribution with strict validation and regression exit gating.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    evaluateProverAttempts,
    compareCheckpointsPaired,
} from '../src/eval-metrics.js';

const __filename = fileURLToPath(import.meta.url);

function requireFlagValue(argv, i, flag) {
    const val = argv[i + 1];
    if (val === undefined || val === '' || val.startsWith('--')) {
        throw new Error(`Flag ${flag} requires a non-empty value.`);
    }
    return val;
}

function parsePositiveInt(raw, flag) {
    if (!/^[1-9]\d*$/.test(raw)) {
        throw new Error(`Flag ${flag} requires a positive integer, got "${raw}".`);
    }
    const num = Number(raw);
    if (!Number.isSafeInteger(num)) {
        throw new Error(`Flag ${flag} exceeds safe integer bounds, got "${raw}".`);
    }
    return num;
}

function resolveCanonicalPath(targetPath) {
    const resolved = path.resolve(targetPath);
    let cur = resolved;
    while (!fs.existsSync(cur)) {
        const parent = path.dirname(cur);
        if (parent === cur) break;
        cur = parent;
    }
    const realAncestor = fs.realpathSync(cur);
    return path.resolve(realAncestor, path.relative(cur, resolved));
}

function resolveAlias(raw, camel, snake, lineNum, validateFn, normalizeCompare = (v) => v) {
    const hasCamel = Object.hasOwn(raw, camel);
    const hasSnake = Object.hasOwn(raw, snake);
    if (hasCamel) validateFn(raw[camel], camel, lineNum);
    if (hasSnake) validateFn(raw[snake], snake, lineNum);
    if (hasCamel && hasSnake) {
        if (normalizeCompare(raw[camel]) !== normalizeCompare(raw[snake])) {
            throw new Error(`Line ${lineNum}: conflicting values for "${camel}" and "${snake}".`);
        }
    }
    return {
        present: hasCamel || hasSnake,
        value: hasCamel ? raw[camel] : raw[snake],
    };
}

/**
 * Normalize and strictly validate a single attempt record (camelCase or snake_case).
 *
 * @param {object} raw
 * @param {number} lineNum
 * @returns {object}
 */
export function normalizeAttemptRecord(raw, lineNum = 1) {
    if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
        throw new Error(`Line ${lineNum}: expected JSON object for attempt record.`);
    }

    const problemIdField = resolveAlias(
        raw,
        'problemId',
        'problem_id',
        lineNum,
        (v, name, ln) => {
            if (typeof v !== 'string' || v.trim().length === 0) {
                throw new Error(`Line ${ln}: ${name} must be a non-empty string.`);
            }
        },
        (v) => v.trim()
    );
    if (!problemIdField.present) {
        throw new Error(`Line ${lineNum}: problemId/problem_id must be a non-empty string.`);
    }

    const drawField = resolveAlias(
        raw,
        'drawIndex',
        'draw_index',
        lineNum,
        (v, name, ln) => {
            if (typeof v !== 'number' || !Number.isSafeInteger(v) || v < 0) {
                throw new Error(`Line ${ln}: ${name} must be a non-negative safe integer.`);
            }
        }
    );
    if (!drawField.present) {
        throw new Error(`Line ${lineNum}: drawIndex/draw_index must be a non-negative safe integer.`);
    }

    if (typeof raw.submitted !== 'boolean') {
        throw new Error(`Line ${lineNum}: submitted must be a boolean.`);
    }
    if (typeof raw.accepted !== 'boolean') {
        throw new Error(`Line ${lineNum}: accepted must be a boolean.`);
    }
    if (raw.accepted && !raw.submitted) {
        throw new Error(`Line ${lineNum}: accepted cannot be true when submitted is false.`);
    }

    const tokensField = resolveAlias(
        raw,
        'outputTokens',
        'output_tokens',
        lineNum,
        (v, name, ln) => {
            if (typeof v !== 'number' || !Number.isFinite(v) || v < 0) {
                throw new Error(`Line ${ln}: ${name} must be a finite number >= 0.`);
            }
        }
    );
    if (!tokensField.present) {
        throw new Error(`Line ${lineNum}: outputTokens/output_tokens must be a finite number >= 0.`);
    }

    const out = {
        problemId: problemIdField.value.trim(),
        drawIndex: drawField.value,
        submitted: raw.submitted,
        accepted: raw.accepted,
        outputTokens: tokensField.value,
    };

    if (Object.hasOwn(raw, 'category') && raw.category !== undefined) {
        if (typeof raw.category !== 'string' || raw.category.trim().length === 0) {
            throw new Error(`Line ${lineNum}: category must be a non-empty string.`);
        }
        out.category = raw.category.trim();
    }

    const hitField = resolveAlias(
        raw,
        'hitTokenLimit',
        'hit_token_limit',
        lineNum,
        (v, name, ln) => {
            if (v !== undefined && typeof v !== 'boolean') {
                throw new Error(`Line ${ln}: ${name} must be a boolean.`);
            }
        }
    );
    if (hitField.present && hitField.value !== undefined) {
        out.hitTokenLimit = hitField.value;
    }

    return out;
}

/**
 * Parse a UTF-8 JSONL file of prover attempt records.
 *
 * @param {string} filePath
 * @returns {object[]}
 */
export function parseAttemptJsonl(filePath) {
    const resolved = path.resolve(filePath);
    const content = fs.readFileSync(resolved, 'utf8');
    const lines = content.split(/\r?\n/);
    const records = [];
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) continue;
        let parsed;
        try {
            parsed = JSON.parse(line);
        } catch (err) {
            throw new Error(`Line ${i + 1} in ${resolved}: invalid JSON (${err.message}).`);
        }
        records.push(normalizeAttemptRecord(parsed, i + 1));
    }
    return records;
}

function writeJsonAtomic(outPath, payload) {
    const resolved = path.resolve(outPath);
    if (fs.lstatSync(resolved, { throwIfNoEntry: false })?.isSymbolicLink()) {
        throw new Error(`Refusing to overwrite symlink destination: ${resolved}`);
    }
    const parentDir = path.dirname(resolved);
    fs.mkdirSync(parentDir, { recursive: true });
    const base = path.basename(resolved);
    const tmpPath = path.join(parentDir, `.${base}.${crypto.randomBytes(6).toString('hex')}.tmp`);
    const body = JSON.stringify(payload, null, 2) + '\n';
    try {
        fs.writeFileSync(tmpPath, body, { encoding: 'utf8', mode: 0o644 });
        fs.renameSync(tmpPath, resolved);
    } finally {
        try {
            if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
        } catch {
            // best-effort temp cleanup
        }
    }
}

function formatPct(val) {
    return val === null || val === undefined || !Number.isFinite(val)
        ? 'n/a'
        : `${(val * 100).toFixed(1)}%`;
}

function formatSingleReport(res) {
    return [
        `Riemann-8K Checkpoint Evaluation (k=${res.k}, tokenBudget=${res.tokenBudget})`,
        `  problems=${res.totalProblems} attempts=${res.totalAttempts} solved=${res.solvedProblems}`,
        `  pass@1=${formatPct(res.passAt1)} pass@${res.k}=${formatPct(res.passAtK)} unbiasedPass@${res.k}=${formatPct(res.unbiasedPassAtK)}`,
        `  submissionRate=${formatPct(res.submissionRate)} truncationRate=${formatPct(res.truncationRate)} conditionalPassRate=${formatPct(res.conditionalPassRate)}`,
        `  avgTokensPerAttempt=${res.avgTokensPerAttempt.toFixed(1)} avgTokensPerPass=${res.avgTokensPerPass === null ? 'n/a' : res.avgTokensPerPass.toFixed(1)}`,
    ].join('\n');
}

function formatPairedReport(res) {
    const tokDelta = res.tokenDeltaPct === null ? 'n/a' : `${res.tokenDeltaPct >= 0 ? '+' : ''}${res.tokenDeltaPct.toFixed(1)}%`;
    return [
        `Riemann-8K Paired Checkpoint Comparison (diagnosis=${res.diagnosis})`,
        `  pairedAttempts=${res.pairedCount} baseAccepted=${res.baseAcceptedInPairs} tunedAccepted=${res.tunedAcceptedInPairs} netDelta=${res.netAcceptedDelta >= 0 ? '+' : ''}${res.netAcceptedDelta}`,
        `  fromSubmissionGain=${res.fromSubmissionGain >= 0 ? '+' : ''}${res.fromSubmissionGain} fromConditionalQualityGain=${res.fromConditionalQualityGain >= 0 ? '+' : ''}${res.fromConditionalQualityGain}`,
        `  fromNewlySolvedProblems=${res.fromNewlySolvedProblems} newlySolvedGainShare=${formatPct(res.newlySolvedGainShare)}`,
        `  tokenDeltaPct=${tokDelta}`,
        `  base pass@1=${formatPct(res.base.passAt1)} submission=${formatPct(res.base.submissionRate)} truncation=${formatPct(res.base.truncationRate)}`,
        `  tuned pass@1=${formatPct(res.tuned.passAt1)} submission=${formatPct(res.tuned.submissionRate)} truncation=${formatPct(res.tuned.truncationRate)}`,
    ].join('\n');
}

/**
 * Execute the Riemann-8K evaluation CLI programmatically.
 *
 * @param {string[]} argv
 * @returns {{ mode: 'single'|'paired', result: object, exitCode: number, formatted: string }}
 */
export function runEvalCli(argv = []) {
    const opts = {
        attempts: '',
        base: '',
        tuned: '',
        k: 4,
        tokenBudget: 32_768,
        out: '',
        failOnRegression: false,
        json: false,
    };

    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === '--attempts') opts.attempts = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--base') opts.base = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--tuned') opts.tuned = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--k') opts.k = parsePositiveInt(requireFlagValue(argv, i++, arg), arg);
        else if (arg === '--token-budget') opts.tokenBudget = parsePositiveInt(requireFlagValue(argv, i++, arg), arg);
        else if (arg === '--out') opts.out = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--fail-on-regression') opts.failOnRegression = true;
        else if (arg === '--json') opts.json = true;
        else {
            throw new Error(`Unknown CLI argument: "${arg}".`);
        }
    }

    const hasSingle = Boolean(opts.attempts);
    const hasPair = Boolean(opts.base || opts.tuned);
    if (hasSingle && hasPair) {
        throw new Error('Cannot combine --attempts with --base/--tuned.');
    }
    if (!hasSingle && !(opts.base && opts.tuned)) {
        throw new Error('Specify either --attempts <file> or both --base <file> and --tuned <file>.');
    }
    if (hasSingle && opts.failOnRegression) {
        throw new Error('--fail-on-regression requires paired --base and --tuned inputs.');
    }

    if (opts.out) {
        const outLex = path.resolve(opts.out);
        const outCanon = resolveCanonicalPath(outLex);
        const inputs = hasSingle ? [opts.attempts] : [opts.base, opts.tuned];
        for (const inp of inputs) {
            const inLex = path.resolve(inp);
            const inCanon = resolveCanonicalPath(inLex);
            if (outLex === inLex || outCanon === inCanon) {
                throw new Error(`Refusing to overwrite input file with --out: ${opts.out}`);
            }
        }
    }

    let mode;
    let result;
    let exitCode = 0;
    let formatted;

    if (hasSingle) {
        mode = 'single';
        const attempts = parseAttemptJsonl(opts.attempts);
        result = evaluateProverAttempts(attempts, { k: opts.k, tokenBudget: opts.tokenBudget });
        formatted = opts.json ? JSON.stringify(result, null, 2) : formatSingleReport(result);
    } else {
        mode = 'paired';
        const baseAttempts = parseAttemptJsonl(opts.base);
        const tunedAttempts = parseAttemptJsonl(opts.tuned);
        result = compareCheckpointsPaired(baseAttempts, tunedAttempts, { k: opts.k, tokenBudget: opts.tokenBudget });
        if (opts.failOnRegression && (result.pairedCount === 0 || result.diagnosis === 'REGRESSION' || result.netAcceptedDelta < 0)) {
            exitCode = 2;
        }
        formatted = opts.json ? JSON.stringify(result, null, 2) : formatPairedReport(result);
    }

    if (opts.out) {
        writeJsonAtomic(opts.out, result);
    }

    return { mode, result, exitCode, formatted };
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    const { formatted, exitCode } = runEvalCli(process.argv.slice(2));
    console.log(formatted);
    process.exitCode = exitCode;
}
