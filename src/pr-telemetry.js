import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
    safeFetch,
    scrubSensitiveText,
    readJsonWithTimeout,
    readTextWithTimeout,
} from '@krusch/toolkit/security';
import { openSqliteDb } from '@krusch/toolkit/sqlite';

import {
    ensurePrMemorySchema,
    sanitizeMemoryField,
    resolveProjectForRepo,
    parseProjectMap,
    loadContextMemoryEngine,
    withTimeout,
    upsertLessonRow,
} from './pr-memory.js';
import { recordSymwalPrGuardrail } from './pr-symwal.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');

const GITHUB_API_BASE = 'https://api.github.com';
const GITHUB_API_VERSION = '2022-11-28';
const USER_AGENT = 'jean-sre-pr-reviewer/1.1';
const REPO_SLUG_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const DIRECTIVE_FP_RE = /@jean\s+(?:fp|false[-_ ]?positive)(?:\s*[:\-]\s*(.+))?/i;
const DIRECTIVE_TP_RE = /@jean\s+(?:tp|true[-_ ]?positive)(?:\s*[:\-]\s*(.+))?/i;
const DEFAULT_TELEMETRY_SECRET_RE = new RegExp(
    '(?:' +
        'AIza' + 'Sy[A-Za-z0-9_-]{33}' +
        '|sk-[A-Za-z0-9_-]{20,}' +
        '|ghp_[A-Za-z0-9]{20,}' +
        '|github_pat_[A-Za-z0-9_]{20,}' +
        '|xox[baprs]-[A-Za-z0-9-]{10,}' +
        '|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----' +
    ')'
);

/**
 * Create the local calibration & training-trajectory table idempotently.
 *
 * @param {object} stateDb
 */
export function ensurePrTelemetrySchema(stateDb) {
    if (!stateDb || typeof stateDb.exec !== 'function') {
        throw new TypeError('ensurePrTelemetrySchema requires a SQLite handle with exec()');
    }
    stateDb.exec(`
        CREATE TABLE IF NOT EXISTS pr_training_examples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            example_key TEXT NOT NULL UNIQUE,
            repo TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            head_sha TEXT NOT NULL,
            kind TEXT NOT NULL,
            file TEXT NOT NULL,
            line INTEGER,
            rule TEXT NOT NULL,
            addition_text TEXT,
            system_prompt TEXT NOT NULL,
            user_prompt TEXT NOT NULL,
            model_output_json TEXT NOT NULL,
            chosen_output_json TEXT,
            referee_verdict TEXT,
            prob_confirmed REAL,
            prob_dismissed REAL,
            prob_failure REAL,
            prob_guards REAL,
            outcome TEXT NOT NULL DEFAULT 'pending',
            outcome_source TEXT,
            outcome_reason TEXT,
            created_at INTEGER NOT NULL,
            labeled_at INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_pr_training_repo_pr_outcome
            ON pr_training_examples (repo, pr_number, outcome);
        CREATE INDEX IF NOT EXISTS idx_pr_training_kind_outcome
            ON pr_training_examples (kind, outcome);
    `);
}

/**
 * Parse an explicit `@jean fp[: <reason>]` or `@jean tp[: <reason>]` directive from a GitHub comment body.
 *
 * @param {string} body
 * @returns {{label: 'false_positive'|'true_positive', reason: string}|null}
 */
export function parseHumanFeedbackDirective(body) {
    const text = String(body ?? '');
    const fpMatch = text.match(DIRECTIVE_FP_RE);
    if (fpMatch) {
        return {
            label: 'false_positive',
            reason: sanitizeMemoryField(fpMatch[1] || '', 240),
        };
    }
    const tpMatch = text.match(DIRECTIVE_TP_RE);
    if (tpMatch) {
        return {
            label: 'true_positive',
            reason: sanitizeMemoryField(tpMatch[1] || '', 240),
        };
    }
    return null;
}

function clipText(raw, maxChars) {
    const scrubbed = scrubSensitiveText(String(raw ?? ''));
    if (scrubbed.length <= maxChars) return scrubbed;
    let end = maxChars;
    const code = scrubbed.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) end -= 1;
    return scrubbed.slice(0, end);
}

function containsSecret(secretRe, ...texts) {
    if (!secretRe) return false;
    return texts.some((t) => typeof t === 'string' && t.length > 0 && secretRe.test(t));
}

function toFiniteOrNull(v) {
    return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function makeExampleKey(parts) {
    return crypto.createHash('sha256').update(JSON.stringify(parts)).digest('hex').slice(0, 20);
}

/**
 * Record PR review candidate trajectories (auto-labeled dismissals/contradictions and pending
 * confirmed findings with System-1 confidence probabilities) for calibration and local DPO/SFT export.
 * Always fails open.
 *
 * @param {object} params
 * @returns {{recorded: number, autoLabeledFp: number, pending: number, uncertain: number}}
 */
export function recordReviewTelemetry({
    stateDb,
    repo,
    prNumber,
    headSha,
    primaryPrompt,
    primaryModel = 'qwen4-35b-a3b:arete-wave82',
    candidates = [],
    secretRe,
    symwalStoreDir,
    nowMs = Date.now(),
    log = console.error,
}) {
    const stats = { recorded: 0, autoLabeledFp: 0, pending: 0, uncertain: 0 };
    if (!stateDb || !repo || !Number.isInteger(Number(prNumber)) || !headSha) return stats;

    const prNum = Number(prNumber);
    try {
        ensurePrTelemetrySchema(stateDb);

        for (const cand of Array.isArray(candidates) ? candidates : []) {
            if (!cand || typeof cand !== 'object' || !cand.kind || !cand.file || !cand.rule) continue;
            const serializedFinding = JSON.stringify(cand.finding ?? {});
            if (containsSecret(secretRe, cand.windowPrompt, cand.additionText, serializedFinding)) {
                continue;
            }

            const line = Number.isInteger(cand.line) && cand.line > 0 ? cand.line : null;
            const rule = sanitizeMemoryField(cand.rule, 100);
            const file = sanitizeMemoryField(cand.file, 300);
            const additionText = cand.additionText ? clipText(cand.additionText, 500) : null;
            const systemPrompt = clipText(primaryPrompt || '', 4000);
            const userPrompt = clipText(cand.windowPrompt || '', 24_000);
            const modelOutputJson = clipText(
                JSON.stringify({ summary: 'Candidate review finding', findings: [cand.finding] }),
                8000
            );
            const exampleKey = makeExampleKey([repo, prNum, headSha, cand.kind, file, line ?? 0, rule]);

            const isAutoFp =
                cand.kind === 'primary_dismissed' || cand.kind === 'primary_arithmetic_contradiction';
            const isUncertain = cand.kind === 'primary_uncertain';
            const outcome = isAutoFp ? 'false_positive' : isUncertain ? 'uncertain' : 'pending';
            const outcomeSource =
                cand.kind === 'primary_dismissed'
                    ? 'referee_dismissed'
                    : cand.kind === 'primary_arithmetic_contradiction'
                        ? 'arithmetic_contradiction'
                        : isUncertain
                            ? 'referee_uncertain'
                            : null;
            const outcomeReason =
                isAutoFp || isUncertain ? sanitizeMemoryField(cand.finding?.reason || '', 240) : null;
            const chosenOutputJson = isAutoFp
                ? JSON.stringify({ summary: 'No blocking defects in reviewed window.', findings: [] })
                : null;
            const labeledAt = isAutoFp ? nowMs : null;

            const probs = cand.probs && typeof cand.probs === 'object' ? cand.probs : {};
            const info = stateDb.run(
                `INSERT OR IGNORE INTO pr_training_examples (
                    example_key, repo, pr_number, head_sha, kind, file, line, rule,
                    addition_text, system_prompt, user_prompt, model_output_json, chosen_output_json,
                    referee_verdict, prob_confirmed, prob_dismissed, prob_failure, prob_guards,
                    outcome, outcome_source, outcome_reason, created_at, labeled_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
                [
                    exampleKey,
                    repo,
                    prNum,
                    headSha,
                    cand.kind,
                    file,
                    line,
                    rule,
                    additionText,
                    systemPrompt,
                    userPrompt,
                    modelOutputJson,
                    chosenOutputJson,
                    cand.refereeVerdict ?? null,
                    toFiniteOrNull(probs.confirmed),
                    toFiniteOrNull(probs.dismissed),
                    toFiniteOrNull(probs.failure),
                    toFiniteOrNull(probs.guards),
                    outcome,
                    outcomeSource,
                    outcomeReason,
                    nowMs,
                    labeledAt,
                ]
            );

            if (info.changes > 0) {
                stats.recorded++;
                if (isAutoFp) stats.autoLabeledFp++;
                else if (isUncertain) stats.uncertain++;
                else stats.pending++;
            }

            if (cand.kind === 'primary_arithmetic_contradiction') {
                recordSymwalPrGuardrail({
                    modelId: primaryModel,
                    repo,
                    patternKey: `pr_arith_${rule}`,
                    category: 'pr_review_guard',
                    ruleText: `Arithmetic contradiction guard (${rule}): ${outcomeReason || 'Verify numeric/coordinate bounds before flagging.'}`,
                    source: 'jean_pr_reviewer',
                    storeDir: symwalStoreDir,
                    secretRe,
                });
            }
        }
        return stats;
    } catch (err) {
        log?.(`[jean-pr-telemetry] Non-fatal review telemetry error: ${err?.message || err}`);
        return stats;
    }
}

/**
 * Record verified PR fixer trajectories (`fixer_retry_pair` DPO or `fixer_verified` SFT).
 * Always fails open.
 *
 * @param {object} params
 * @returns {{recorded: number}}
 */
export function recordFixerTelemetry({
    stateDb,
    repo,
    prNumber,
    headSha,
    file,
    rule,
    systemPrompt,
    userPrompt,
    failedOutput = null,
    verifiedOutput,
    secretRe,
    nowMs = Date.now(),
    log = console.error,
}) {
    if (!stateDb || !repo || !Number.isInteger(Number(prNumber)) || !headSha || !file || !verifiedOutput) {
        return { recorded: 0 };
    }
    const prNum = Number(prNumber);
    try {
        if (containsSecret(secretRe, userPrompt, failedOutput, verifiedOutput)) {
            return { recorded: 0 };
        }
        ensurePrTelemetrySchema(stateDb);
        const hasRetry = typeof failedOutput === 'string' && failedOutput.trim().length > 0;
        const kind = hasRetry ? 'fixer_retry_pair' : 'fixer_verified';
        const cleanRule = sanitizeMemoryField(rule || 'FIX', 100);
        const cleanFile = sanitizeMemoryField(file, 300);
        const exampleKey = makeExampleKey([repo, prNum, headSha, kind, cleanFile, cleanRule]);
        const sys = clipText(systemPrompt || '', 4000);
        const usr = clipText(userPrompt || '', 24_000);
        const chosen = clipText(verifiedOutput, 12_000);
        const rejectedOrModel = hasRetry ? clipText(failedOutput, 12_000) : chosen;

        const info = stateDb.run(
            `INSERT OR IGNORE INTO pr_training_examples (
                example_key, repo, pr_number, head_sha, kind, file, line, rule,
                addition_text, system_prompt, user_prompt, model_output_json, chosen_output_json,
                outcome, outcome_source, created_at, labeled_at
            ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?, ?, ?, 'true_positive', ?, ?, ?)`,
            [
                exampleKey,
                repo,
                prNum,
                headSha,
                kind,
                cleanFile,
                cleanRule,
                sys,
                usr,
                rejectedOrModel,
                chosen,
                hasRetry ? 'verified_retry' : 'verified_first_shot',
                nowMs,
                nowMs,
            ]
        );
        return { recorded: info.changes > 0 ? 1 : 0 };
    } catch (err) {
        log?.(`[jean-pr-telemetry] Non-fatal fixer telemetry error: ${err?.message || err}`);
        return { recorded: 0 };
    }
}

function commentMatchesRow(comment, row, totalPending) {
    if (comment.path) {
        if (comment.path !== row.file) return false;
        return true;
    }
    const body = String(comment.body || '');
    if (body.includes(row.file) || body.toLowerCase().includes(String(row.rule || '').toLowerCase())) {
        return true;
    }
    return totalPending === 1 || /\ball\b/i.test(body);
}

/**
 * Poll GitHub PR comments, reactions, and merge state to label pending review findings
 * as `true_positive` or `false_positive`, updating `pr_findings`, `pr_lessons`,
 * `krusch-context-mcp`, and SymWAL `model_guardrails`.
 * Always fails open.
 *
 * @param {object} params
 * @returns {Promise<{labeledFp: number, labeledTp: number, guardsRecorded: number}>}
 */
export async function pollPrFeedbackAndOutcomes({
    stateDb,
    repo,
    prNumber,
    token,
    primaryModel = 'qwen4-35b-a3b:arete-wave82',
    fetchImpl = safeFetch,
    trustedAssociations = ['OWNER', 'MEMBER', 'COLLABORATOR'],
    contextEngine,
    projectMap = parseProjectMap(),
    symwalStoreDir,
    secretRe,
    nowMs = Date.now(),
    log = console.error,
}) {
    const stats = { labeledFp: 0, labeledTp: 0, guardsRecorded: 0 };
    if (!stateDb || !repo || !Number.isInteger(Number(prNumber)) || !REPO_SLUG_RE.test(repo) || repo.includes('..')) {
        return stats;
    }

    const prNum = Number(prNumber);
    const [owner, repoName] = repo.split('/');
    try {
        ensurePrTelemetrySchema(stateDb);
        ensurePrMemorySchema(stateDb);

        const pendingRows = stateDb.query(
            `SELECT id, repo, pr_number, head_sha, file, line, rule, addition_text, model_output_json
             FROM pr_training_examples
             WHERE repo = ? AND pr_number = ? AND outcome = 'pending'`,
            [repo, prNum]
        );
        if (!pendingRows || pendingRows.length === 0) return stats;

        const trustedSet = new Set(trustedAssociations.map((a) => String(a || '').toUpperCase()));
        const headers = {
            Accept: 'application/vnd.github+json',
            'User-Agent': USER_AGENT,
            'X-GitHub-Api-Version': GITHUB_API_VERSION,
            ...(token ? { Authorization: `Bearer ${token}` } : {}),
        };
        const unwrapFetch = async (url, init) => {
            const res = await fetchImpl(url, init);
            return res?.data?.response ?? res;
        };

        const labeledIds = new Set();
        const contextProject = resolveProjectForRepo(repo, projectMap);
        let loadedEngine = contextEngine ?? null;
        const getEngine = async () => {
            if (loadedEngine) return loadedEngine;
            if (!contextProject) return null;
            loadedEngine = await loadContextMemoryEngine();
            return loadedEngine;
        };

        const markHumanFalsePositive = async (row, source, reason) => {
            if (labeledIds.has(row.id)) return;
            labeledIds.add(row.id);

            const cleanReason = sanitizeMemoryField(reason || '', 240);
            const chosenJson = JSON.stringify({
                summary: cleanReason || 'Dismissed as false positive.',
                findings: [],
            });
            stateDb.run(
                `UPDATE pr_training_examples
                 SET outcome = 'false_positive', outcome_source = ?, outcome_reason = ?, chosen_output_json = ?, labeled_at = ?
                 WHERE id = ? AND outcome = 'pending'`,
                [source, cleanReason || null, chosenJson, nowMs, row.id]
            );
            stats.labeledFp++;

            const linkedRows = stateDb.query(
                `SELECT id, context_memory_id, context_project
                 FROM pr_findings
                 WHERE repo = ? AND pr_number = ? AND file = ? AND rule = ? AND status = 'open'`,
                [repo, prNum, row.file, row.rule]
            );
            stateDb.run(
                `UPDATE pr_findings
                 SET status = 'false_positive', resolved_at = ?
                 WHERE repo = ? AND pr_number = ? AND file = ? AND rule = ? AND status = 'open'`,
                [nowMs, repo, prNum, row.file, row.rule]
            );

            const engine = await getEngine();
            if (engine?.invalidateMemory) {
                for (const fr of linkedRows) {
                    const proj = fr.context_project || contextProject;
                    if (!fr.context_memory_id || !proj) continue;
                    try {
                        await withTimeout(
                            engine.invalidateMemory({
                                id: fr.context_memory_id,
                                project: proj,
                                reason: `False positive on ${repo}#${prNum} (${source}): ${cleanReason || row.rule}`,
                            })
                        );
                    } catch (err) {
                        log?.(`[jean-pr-telemetry] Failed invalidating FP memory #${fr.context_memory_id}: ${err?.message || err}`);
                    }
                }
            }

            const lessonSummary = sanitizeMemoryField(
                `Human false-positive guard in ${row.file} (${row.rule}): ${cleanReason || 'Verified safe pattern by reviewer feedback'}`,
                320
            );
            upsertLessonRow(stateDb, {
                repo,
                lessonKey: `human_fp:${row.rule}:${row.file}`,
                kind: 'human_fp_guard',
                rule: row.rule,
                prNumber: prNum,
                summary: lessonSummary,
                nowMs,
            });
            stats.guardsRecorded++;

            recordSymwalPrGuardrail({
                modelId: primaryModel,
                repo,
                patternKey: `pr_fp_${row.rule}`,
                category: 'pr_false_positive',
                ruleText: sanitizeMemoryField(
                    `Avoid false-positive [${row.rule}] on ${row.file}: ${cleanReason || 'Verify caller/schema guards before flagging.'}`,
                    320
                ),
                source: 'jean_pr_reviewer',
                storeDir: symwalStoreDir,
                secretRe,
            });
        };

        const markTruePositive = (row, source, reason = '') => {
            if (labeledIds.has(row.id)) return;
            labeledIds.add(row.id);
            const cleanReason = sanitizeMemoryField(reason || '', 240);
            stateDb.run(
                `UPDATE pr_training_examples
                 SET outcome = 'true_positive', outcome_source = ?, outcome_reason = ?, chosen_output_json = model_output_json, labeled_at = ?
                 WHERE id = ? AND outcome = 'pending'`,
                [source, cleanReason || null, nowMs, row.id]
            );
            stats.labeledTp++;
        };

        // A. Fetch issue comments and inline PR review comments
        const [issueRes, reviewRes] = await Promise.all([
            unwrapFetch(`${GITHUB_API_BASE}/repos/${owner}/${repoName}/issues/${prNum}/comments?per_page=100`, {
                method: 'GET',
                headers,
            }).catch(() => null),
            unwrapFetch(`${GITHUB_API_BASE}/repos/${owner}/${repoName}/pulls/${prNum}/comments?per_page=100`, {
                method: 'GET',
                headers,
            }).catch(() => null),
        ]);

        const issueComments = issueRes?.ok ? await readJsonWithTimeout(issueRes, 10_000).catch(() => []) : [];
        const reviewComments = reviewRes?.ok ? await readJsonWithTimeout(reviewRes, 10_000).catch(() => []) : [];
        const allComments = [
            ...(Array.isArray(issueComments) ? issueComments : []),
            ...(Array.isArray(reviewComments) ? reviewComments : []),
        ];

        for (const comment of allComments) {
            if (!comment || typeof comment !== 'object') continue;
            const assoc = String(comment.author_association || '').toUpperCase();
            if (trustedSet.has(assoc)) {
                const directive = parseHumanFeedbackDirective(comment.body);
                if (directive) {
                    const matched = pendingRows.filter((row) =>
                        !labeledIds.has(row.id) && commentMatchesRow(comment, row, pendingRows.length)
                    );
                    for (const row of matched) {
                        if (directive.label === 'false_positive') {
                            await markHumanFalsePositive(row, 'human_directive', directive.reason);
                        } else {
                            markTruePositive(row, 'human_directive', directive.reason);
                        }
                    }
                }
            }

            // Net reactions on Jean's inline review comments
            const bodyTrimmed = String(comment.body || '').trim();
            if (comment.path && /^\*\*\[(?:CRITICAL|WARNING)\]\*\*/.test(bodyTrimmed)) {
                const up = Number(comment.reactions?.['+1'] ?? 0);
                const down = Number(comment.reactions?.['-1'] ?? 0);
                const fileMatches = pendingRows.filter((r) => !labeledIds.has(r.id) && r.file === comment.path);
                const exactLine = Number.isInteger(comment.line)
                    ? fileMatches.filter((r) => r.line === comment.line)
                    : [];
                const targets = exactLine.length > 0 ? exactLine : fileMatches;
                if (down > 0 && up === 0) {
                    for (const row of targets) {
                        await markHumanFalsePositive(row, 'reaction_thumbs_down', 'Thumbs-down reaction on inline finding');
                    }
                } else if (up > 0 && down === 0) {
                    for (const row of targets) {
                        markTruePositive(row, 'reaction_thumbs_up', 'Thumbs-up reaction on inline finding');
                    }
                }
            }
        }

        // B. Implicit merge ground truth for remaining pending rows
        const remaining = pendingRows.filter((r) => !labeledIds.has(r.id));
        if (remaining.length > 0) {
            const prRes = await unwrapFetch(`${GITHUB_API_BASE}/repos/${owner}/${repoName}/pulls/${prNum}`, {
                method: 'GET',
                headers,
            }).catch(() => null);
            const pr = prRes?.ok ? await readJsonWithTimeout(prRes, 10_000).catch(() => null) : null;
            if (pr?.merged === true && pr?.merge_commit_sha) {
                for (const row of remaining) {
                    const needle = String(row.addition_text || '').trim();
                    if (!needle) continue;
                    const encoded = row.file.split('/').map(encodeURIComponent).join('/');
                    const fileRes = await unwrapFetch(
                        `${GITHUB_API_BASE}/repos/${owner}/${repoName}/contents/${encoded}?ref=${encodeURIComponent(pr.merge_commit_sha)}`,
                        {
                            method: 'GET',
                            headers: { ...headers, Accept: 'application/vnd.github.raw+json' },
                        }
                    ).catch(() => null);
                    if (!fileRes) continue;
                    if (fileRes.status === 404) {
                        markTruePositive(row, 'merged_file_removed', 'Flagged file removed before merge');
                        continue;
                    }
                    if (!fileRes.ok) continue;
                    const rawText = await readTextWithTimeout(fileRes, 8_000).catch(() => null);
                    if (typeof rawText !== 'string') continue;
                    const lines = rawText.split(/\r?\n/);
                    const stillPresent = lines.some((l) => l.trim() === needle);
                    if (stillPresent) {
                        labeledIds.add(row.id);
                        const chosenJson = JSON.stringify({
                            summary: 'Merged without changing flagged code.',
                            findings: [],
                        });
                        stateDb.run(
                            `UPDATE pr_training_examples
                             SET outcome = 'false_positive', outcome_source = 'merged_unchanged',
                                 outcome_reason = 'PR merged with flagged line unchanged',
                                 chosen_output_json = ?, labeled_at = ?
                             WHERE id = ? AND outcome = 'pending'`,
                            [chosenJson, nowMs, row.id]
                        );
                        stats.labeledFp++;
                        recordSymwalPrGuardrail({
                            modelId: primaryModel,
                            repo,
                            patternKey: `pr_merged_${row.rule}`,
                            category: 'pr_review_guard',
                            ruleText: sanitizeMemoryField(
                                `Caution on [${row.rule}] in ${row.file}: prior PR merged with flagged line unchanged.`,
                                320
                            ),
                            source: 'jean_pr_reviewer',
                            storeDir: symwalStoreDir,
                            secretRe,
                        });
                    } else {
                        markTruePositive(row, 'merged_changed', 'Flagged line modified before merge');
                    }
                }
            }
        }

        return stats;
    } catch (err) {
        log?.(`[jean-pr-telemetry] Non-fatal feedback polling error: ${err?.message || err}`);
        return stats;
    }
}

function confidenceBucketFor(prob) {
    if (typeof prob !== 'number' || !Number.isFinite(prob)) return null;
    if (prob < 0.65) return '<0.65';
    if (prob < 0.75) return '0.65-0.75';
    if (prob < 0.85) return '0.75-0.85';
    if (prob < 0.95) return '0.85-0.95';
    return '0.95-1.00';
}

function uncertainBucketFor(prob) {
    if (typeof prob !== 'number' || !Number.isFinite(prob)) return 'unknown';
    if (prob < 0.50) return '<0.50';
    if (prob < 0.55) return '0.50-0.55';
    if (prob < 0.65) return '0.55-0.65';
    if (prob < 0.75) return '0.65-0.75';
    if (prob < 0.85) return '0.75-0.85';
    return '>=0.85';
}

function meanOrNull(sum, count) {
    return count > 0 ? Number((sum / count).toFixed(4)) : null;
}

/**
 * Compute offline precision & System-1 confidence calibration statistics from `pr_training_examples`.
 *
 * @param {object} stateDb
 * @param {object} [options]
 * @returns {object}
 */
export function buildCalibrationReport(stateDb, { repo = null } = {}) {
    ensurePrTelemetrySchema(stateDb);
    const rows = repo
        ? stateDb.query('SELECT * FROM pr_training_examples WHERE repo = ? ORDER BY id ASC', [repo])
        : stateDb.query('SELECT * FROM pr_training_examples ORDER BY id ASC');

    const byKind = {};
    const byOutcome = {};
    const bySource = {};
    const bucketOrder = ['<0.65', '0.65-0.75', '0.75-0.85', '0.85-0.95', '0.95-1.00'];
    const bucketMap = new Map(bucketOrder.map((b) => [b, { bucket: b, total: 0, truePositives: 0, falsePositives: 0, precision: null }]));
    const uncertainOrder = ['<0.50', '0.50-0.55', '0.55-0.65', '0.65-0.75', '0.75-0.85', '>=0.85', 'unknown'];
    const uncertainMap = new Map(
        uncertainOrder.map((b) => [
            b,
            {
                bucket: b,
                count: 0,
                confSum: 0,
                confCount: 0,
                failSum: 0,
                failCount: 0,
                guardsSum: 0,
                guardsCount: 0,
            },
        ])
    );

    let exportableSft = 0;
    let exportableDpo = 0;
    let uncertainTotal = 0;

    for (const row of rows) {
        byKind[row.kind] = (byKind[row.kind] || 0) + 1;
        byOutcome[row.outcome] = (byOutcome[row.outcome] || 0) + 1;
        if (row.outcome_source) {
            bySource[row.outcome_source] = (bySource[row.outcome_source] || 0) + 1;
        }

        if (row.kind === 'primary_confirmed' && (row.outcome === 'true_positive' || row.outcome === 'false_positive')) {
            const bKey = confidenceBucketFor(row.prob_confirmed);
            if (bKey && bucketMap.has(bKey)) {
                const b = bucketMap.get(bKey);
                b.total++;
                if (row.outcome === 'true_positive') b.truePositives++;
                else b.falsePositives++;
            }
        }

        if (row.kind === 'primary_uncertain') {
            uncertainTotal++;
            const uKey = uncertainBucketFor(row.prob_confirmed);
            const ub = uncertainMap.get(uKey);
            if (ub) {
                ub.count++;
                if (typeof row.prob_confirmed === 'number' && Number.isFinite(row.prob_confirmed)) {
                    ub.confSum += row.prob_confirmed;
                    ub.confCount++;
                }
                if (typeof row.prob_failure === 'number' && Number.isFinite(row.prob_failure)) {
                    ub.failSum += row.prob_failure;
                    ub.failCount++;
                }
                if (typeof row.prob_guards === 'number' && Number.isFinite(row.prob_guards)) {
                    ub.guardsSum += row.prob_guards;
                    ub.guardsCount++;
                }
            }
        }

        if (row.outcome === 'true_positive' && row.chosen_output_json) {
            exportableSft++;
        }
        if (
            (row.outcome === 'false_positive' || row.kind === 'fixer_retry_pair') &&
            row.chosen_output_json &&
            row.chosen_output_json !== row.model_output_json
        ) {
            exportableDpo++;
        }
    }

    const confidenceBuckets = [];
    for (const b of bucketMap.values()) {
        if (b.bucket === '<0.65' && b.total === 0) continue;
        b.precision = b.total > 0 ? Number((b.truePositives / b.total).toFixed(4)) : null;
        confidenceBuckets.push(b);
    }

    const uncertainBuckets = [];
    for (const ub of uncertainMap.values()) {
        if (ub.bucket === 'unknown' && ub.count === 0) continue;
        uncertainBuckets.push({
            bucket: ub.bucket,
            count: ub.count,
            avgConfirmedProb: meanOrNull(ub.confSum, ub.confCount),
            avgFailureProb: meanOrNull(ub.failSum, ub.failCount),
            avgGuardsProb: meanOrNull(ub.guardsSum, ub.guardsCount),
        });
    }

    return {
        repo: repo || 'all',
        totalExamples: rows.length,
        byKind,
        byOutcome,
        bySource,
        confidenceBuckets,
        uncertainBoundary: {
            total: uncertainTotal,
            buckets: uncertainBuckets,
        },
        exportableSft,
        exportableDpo,
    };
}

/**
 * Export scrubbed, strictly local ChatML SFT and `trl.DPOTrainer` JSONL datasets from labeled trajectories.
 *
 * @param {object} stateDb
 * @param {object} [options]
 * @returns {{sftCount: number, dpoCount: number, sftPath: string, dpoPath: string, skippedSecrets: number}}
 */
export function exportLocalTrainingDatasets(
    stateDb,
    {
        repo = null,
        outDir = path.join(PROJECT_ROOT, 'data', 'distillation'),
        secretRe,
    } = {}
) {
    ensurePrTelemetrySchema(stateDb);
    const rows = repo
        ? stateDb.query('SELECT * FROM pr_training_examples WHERE repo = ? ORDER BY id ASC', [repo])
        : stateDb.query('SELECT * FROM pr_training_examples ORDER BY id ASC');

    const sftLines = [];
    const dpoLines = [];
    let skippedSecrets = 0;

    for (const row of rows) {
        const sys = scrubSensitiveText(row.system_prompt || '');
        const usr = scrubSensitiveText(row.user_prompt || '');
        const modelOut = scrubSensitiveText(row.model_output_json || '');
        const chosenOut = row.chosen_output_json ? scrubSensitiveText(row.chosen_output_json) : '';

        if (containsSecret(secretRe, sys, usr, modelOut, chosenOut)) {
            skippedSecrets++;
            continue;
        }

        if (row.outcome === 'true_positive' && chosenOut) {
            sftLines.push(
                JSON.stringify({
                    id: `pr-sft-${row.example_key}`,
                    timestamp: new Date(row.labeled_at || row.created_at || Date.now()).toISOString(),
                    source: 'jean-pr-reviewer',
                    teacher_model: 'human+systemone',
                    student_target: 'qwen4-35b-a3b',
                    project: row.repo,
                    phase: row.kind,
                    verification_status: row.outcome_source || row.outcome,
                    elitist_score: 5,
                    messages: [
                        { role: 'system', content: sys },
                        { role: 'user', content: usr },
                        { role: 'assistant', content: chosenOut },
                    ],
                })
            );
        }

        if (
            (row.outcome === 'false_positive' || row.kind === 'fixer_retry_pair') &&
            chosenOut &&
            modelOut &&
            chosenOut !== modelOut
        ) {
            dpoLines.push(
                JSON.stringify({
                    id: `pr-dpo-${row.example_key}`,
                    mode: row.kind === 'fixer_retry_pair' ? 'fixer_dpo' : 'precision_dpo',
                    project: row.repo,
                    invariant: row.rule,
                    prompt: [
                        { role: 'system', content: sys },
                        { role: 'user', content: usr },
                    ],
                    chosen: [{ role: 'assistant', content: chosenOut }],
                    rejected: [{ role: 'assistant', content: modelOut }],
                })
            );
        }
    }

    fs.mkdirSync(outDir, { recursive: true });
    const sftPath = path.join(outDir, 'pr_review_sft_local.jsonl');
    const dpoPath = path.join(outDir, 'pr_review_dpo_local.jsonl');

    fs.writeFileSync(sftPath, sftLines.length ? sftLines.join('\n') + '\n' : '', { encoding: 'utf8', mode: 0o600 });
    fs.writeFileSync(dpoPath, dpoLines.length ? dpoLines.join('\n') + '\n' : '', { encoding: 'utf8', mode: 0o600 });

    return {
        sftCount: sftLines.length,
        dpoCount: dpoLines.length,
        sftPath,
        dpoPath,
        skippedSecrets,
    };
}

/**
 * Daily non-fatal export bridge for `scripts/optimize_jean_daily.js`.
 * Reads `data/pr-reviewer.sqlite` (read-only during `dryRun`) and exports
 * scrubbed local ChatML SFT and DPO datasets into `data/distillation/`.
 *
 * @param {object} [options]
 * @returns {object}
 */
export function runDailyPrTrainingExport({
    dbPath = path.join(PROJECT_ROOT, 'data', 'pr-reviewer.sqlite'),
    outDir = path.join(PROJECT_ROOT, 'data', 'distillation'),
    dryRun = false,
    secretRe = DEFAULT_TELEMETRY_SECRET_RE,
} = {}) {
    if (!dbPath || !fs.existsSync(dbPath)) {
        return { ok: true, skipped: true, reason: 'PR reviewer DB not present' };
    }
    let stateDb = null;
    try {
        stateDb = openSqliteDb(dbPath, dryRun ? { readOnly: true } : {});
        if (dryRun) {
            const table = stateDb.queryOne(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'pr_training_examples'"
            );
            if (!table) {
                return {
                    ok: true,
                    skipped: true,
                    dryRun: true,
                    reason: 'pr_training_examples table not initialized',
                };
            }
            const report = buildCalibrationReport({
                query: (...args) => stateDb.query(...args),
                exec: () => {},
            });
            return {
                ok: true,
                skipped: false,
                dryRun: true,
                totalExamples: report.totalExamples,
                uncertainTotal: report.uncertainBoundary.total,
                exportableSft: report.exportableSft,
                exportableDpo: report.exportableDpo,
            };
        }
        const report = buildCalibrationReport(stateDb);
        const exported = exportLocalTrainingDatasets(stateDb, { outDir, secretRe });
        return {
            ok: true,
            skipped: false,
            dryRun: false,
            totalExamples: report.totalExamples,
            uncertainTotal: report.uncertainBoundary.total,
            exportableSft: report.exportableSft,
            exportableDpo: report.exportableDpo,
            sftCount: exported.sftCount,
            dpoCount: exported.dpoCount,
            skippedSecrets: exported.skippedSecrets,
            sftPath: exported.sftPath,
            dpoPath: exported.dpoPath,
        };
    } catch (err) {
        return {
            ok: true,
            skipped: true,
            reason: `Non-fatal PR training export error: ${String(err?.message || err).slice(0, 140)}`,
        };
    } finally {
        stateDb?.close?.();
    }
}
