import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { envOr, envInt } from '@krusch/toolkit/config';
import { scrubSensitiveText } from '@krusch/toolkit/security';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const REPO_SLUG_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
const PROJECT_NAME_RE = /^[A-Za-z0-9_.-]+$/;
const DEFAULT_CONTEXT_ENGINE_PATH = path.resolve(__dirname, '../../krusch-context-mcp/src/memory-engine.js');
const DEFAULT_SQLITE_ENGINE_PATH = path.resolve(__dirname, '../../krusch-context-mcp/src/sqlite-engine.js');
const DEFAULT_ENGINE_TIMEOUT_MS = 8_000;

let cachedContextEnginePromise = null;

/**
 * Create persistent PR memory and lesson tables idempotently inside the PR reviewer SQLite database.
 *
 * @param {object} stateDb
 */
export function ensurePrMemorySchema(stateDb) {
    if (!stateDb || typeof stateDb.exec !== 'function') {
        throw new TypeError('ensurePrMemorySchema requires a SQLite handle with exec()');
    }
    stateDb.exec(`
        CREATE TABLE IF NOT EXISTS pr_findings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            repo TEXT NOT NULL,
            pr_number INTEGER NOT NULL,
            head_sha TEXT NOT NULL,
            fingerprint TEXT NOT NULL,
            severity TEXT NOT NULL,
            rule TEXT NOT NULL,
            file TEXT NOT NULL,
            line INTEGER,
            symbol TEXT,
            description TEXT NOT NULL,
            trigger_text TEXT,
            referee_reason TEXT,
            related_files_json TEXT NOT NULL DEFAULT '[]',
            suggested_fix_json TEXT,
            status TEXT NOT NULL DEFAULT 'open',
            context_memory_id INTEGER,
            context_project TEXT,
            created_at INTEGER NOT NULL,
            resolved_at INTEGER,
            resolved_sha TEXT,
            UNIQUE(repo, pr_number, head_sha, fingerprint)
        );
        CREATE INDEX IF NOT EXISTS idx_pr_findings_repo_pr_status
            ON pr_findings (repo, pr_number, status);
        CREATE INDEX IF NOT EXISTS idx_pr_findings_repo_rule
            ON pr_findings (repo, rule, status);
        CREATE TABLE IF NOT EXISTS pr_lessons (
            repo TEXT NOT NULL,
            lesson_key TEXT NOT NULL,
            kind TEXT NOT NULL,
            rule TEXT NOT NULL,
            occurrences INTEGER NOT NULL DEFAULT 1,
            pr_numbers_json TEXT NOT NULL DEFAULT '[]',
            context_memory_id INTEGER,
            context_project TEXT,
            summary TEXT NOT NULL,
            updated_at INTEGER NOT NULL,
            PRIMARY KEY (repo, lesson_key)
        );
    `);
}

/**
 * Parse `JEAN_PR_PROJECT_MAP` (`owner/repo=projectName,...`) into a lowercased Map.
 *
 * @param {string} [raw]
 * @returns {Map<string, string>}
 */
export function parseProjectMap(raw = envOr('JEAN_PR_PROJECT_MAP', '')) {
    const map = new Map();
    const entries = String(raw || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

    for (const entry of entries) {
        const eqIdx = entry.indexOf('=');
        if (eqIdx <= 0) continue;
        const repo = entry.slice(0, eqIdx).trim();
        const projectName = entry.slice(eqIdx + 1).trim();
        if (!REPO_SLUG_RE.test(repo) || repo.includes('..')) continue;
        if (
            !PROJECT_NAME_RE.test(projectName) ||
            projectName.startsWith('.') ||
            projectName.includes('..')
        ) {
            continue;
        }
        map.set(repo.toLowerCase(), projectName);
    }
    return map;
}

/**
 * Resolve a mapped `krusch-context-mcp` project name for a GitHub `owner/repo` slug.
 *
 * @param {string} repoSlug
 * @param {Map<string, string>} [projectMap]
 * @returns {string|null}
 */
export function resolveProjectForRepo(repoSlug, projectMap = parseProjectMap()) {
    const key = String(repoSlug || '').trim().toLowerCase();
    if (!key || !(projectMap instanceof Map)) return null;
    return projectMap.get(key) ?? null;
}

function normalizeForFingerprint(raw) {
    return String(raw ?? '')
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, ' ')
        .trim()
        .slice(0, 120);
}

/**
 * Compute a stable finding fingerprint across line-number shifts on the same PR.
 *
 * @param {object} finding
 * @param {string} [symbol]
 * @returns {string}
 */
export function computeFindingFingerprint(finding, symbol = '') {
    const payload = [
        String(finding?.file || ''),
        String(symbol || ''),
        String(finding?.rule || ''),
        normalizeForFingerprint(finding?.description || ''),
    ];
    return crypto.createHash('sha256').update(JSON.stringify(payload)).digest('hex').slice(0, 16);
}

/**
 * Scrub secrets/private network identifiers, strip control characters, and clip safely.
 *
 * @param {unknown} raw
 * @param {number} [maxChars=300]
 * @returns {string}
 */
export function sanitizeMemoryField(raw, maxChars = 300) {
    const scrubbed = scrubSensitiveText(String(raw ?? ''))
        .replace(/[\x00-\x1f\x7f]+/g, ' ')
        .replace(/\s{2,}/g, ' ')
        .trim();
    if (!Number.isInteger(maxChars) || maxChars <= 0) return '';
    if (scrubbed.length <= maxChars) return scrubbed;
    let end = maxChars;
    const code = scrubbed.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) end -= 1;
    return scrubbed.slice(0, end).trimEnd();
}

/**
 * Bound an async promise with a clean timer-cleared timeout.
 *
 * @template T
 * @param {Promise<T>} promise
 * @param {number} [ms=8000]
 * @returns {Promise<T>}
 */
export async function withTimeout(promise, ms = DEFAULT_ENGINE_TIMEOUT_MS) {
    const timeoutMs = Number.isFinite(ms) && ms > 0 ? ms : DEFAULT_ENGINE_TIMEOUT_MS;
    let timer = null;
    try {
        return await Promise.race([
            Promise.resolve(promise),
            new Promise((_, reject) => {
                timer = setTimeout(() => reject(new Error(`Context engine operation timed out after ${timeoutMs}ms`)), timeoutMs);
                timer.unref?.();
            }),
        ]);
    } finally {
        if (timer) clearTimeout(timer);
    }
}

/**
 * Lazily load `krusch-context-mcp` engine functions for in-process memory writes.
 * Fails open (returns `null`) when the sibling package is absent.
 *
 * @param {object} [options]
 * @param {string} [options.enginePath]
 * @param {string} [options.sqliteEnginePath]
 * @returns {Promise<{addMemory: Function, invalidateMemory: Function, supersedeMemory: Function, closeAllDatabases: Function|null}|null>}
 */
export async function loadContextMemoryEngine({
    enginePath = envOr('JEAN_CONTEXT_ENGINE_PATH', DEFAULT_CONTEXT_ENGINE_PATH),
    sqliteEnginePath = envOr('JEAN_CONTEXT_SQLITE_ENGINE_PATH', DEFAULT_SQLITE_ENGINE_PATH),
} = {}) {
    const useDefaultCache =
        enginePath === envOr('JEAN_CONTEXT_ENGINE_PATH', DEFAULT_CONTEXT_ENGINE_PATH) &&
        sqliteEnginePath === envOr('JEAN_CONTEXT_SQLITE_ENGINE_PATH', DEFAULT_SQLITE_ENGINE_PATH);

    if (useDefaultCache && cachedContextEnginePromise) {
        return cachedContextEnginePromise;
    }

    const loader = (async () => {
        try {
            const mod = await import(enginePath);
            if (typeof mod?.addMemory !== 'function' || typeof mod?.invalidateMemory !== 'function') {
                return null;
            }
            let closeAllDatabases = null;
            let resolveProjectPath = null;
            try {
                const sqliteMod = await import(sqliteEnginePath);
                if (typeof sqliteMod?.closeAllDatabases === 'function') {
                    closeAllDatabases = sqliteMod.closeAllDatabases;
                }
                if (typeof sqliteMod?.resolveProjectPath === 'function') {
                    resolveProjectPath = sqliteMod.resolveProjectPath;
                }
            } catch {
                closeAllDatabases = null;
                resolveProjectPath = null;
            }
            return {
                addMemory: mod.addMemory,
                invalidateMemory: mod.invalidateMemory,
                supersedeMemory: typeof mod.supersedeMemory === 'function' ? mod.supersedeMemory : null,
                closeAllDatabases,
                resolveProjectPath,
            };
        } catch {
            return null;
        }
    })();

    if (useDefaultCache) {
        cachedContextEnginePromise = loader;
    }
    return loader;
}

export function resolveAnchorableFile(fileRef, contextProject, resolveProjectPath) {
    if (!fileRef || typeof fileRef !== 'string') return null;
    if (typeof resolveProjectPath !== 'function') return fileRef;
    try {
        const projectRoot = resolveProjectPath(contextProject);
        if (!projectRoot || typeof projectRoot !== 'string') return null;
        const cleaned = fileRef.trim();
        if (!cleaned || cleaned.includes('\0') || cleaned.includes('..')) return null;
        const resolvedRoot = path.resolve(projectRoot);
        const candidate = path.resolve(resolvedRoot, cleaned);
        const rel = path.relative(resolvedRoot, candidate);
        if (rel.startsWith('..') || path.isAbsolute(rel) || rel === '') return null;
        return fs.existsSync(candidate) ? fileRef : null;
    } catch {
        return null;
    }
}

export function buildBlockerProvenance({ repo, prNum, headSha, row, contextProject, resolveProjectPath }) {
    const shortSha = String(headSha || '').slice(0, 7);
    const commitSha = String(headSha || '').slice(0, 12);
    const line = Number.isInteger(row?.line) && row.line > 0 ? row.line : null;
    const symbol = row?.symbol ? String(row.symbol) : null;
    const filePath = row?.file ? String(row.file) : '';
    const anchorableFile = resolveAnchorableFile(filePath, contextProject, resolveProjectPath);
    const locator = filePath
        ? `${filePath}${line ? `:${line}` : ''}${symbol ? ` (${symbol})` : ''}`
        : null;
    const citation = filePath
        ? `${repo}#${prNum}@${shortSha}:${filePath}${line ? `#L${line}` : ''}`
        : `${repo}#${prNum}@${shortSha}`;
    return {
        source: `jean-pr-reviewer:${repo}#${prNum}@${shortSha}`,
        ...(commitSha ? { commit: commitSha } : {}),
        pr: `${repo}#${prNum}`,
        author: 'jean-pr-reviewer',
        ...(anchorableFile ? { file: anchorableFile } : {}),
        ...(locator ? { locator } : {}),
        citation,
        ...(line ? { line, start_line: line, end_line: line } : {}),
        ...(symbol ? { symbol } : {}),
    };
}

function isBlockingSeverity(severity) {
    return severity === 'CRITICAL' || severity === 'WARNING';
}

function topScopeForFile(filePath) {
    const parts = String(filePath || '')
        .split('/')
        .filter(Boolean);
    if (parts.length >= 2) return `${parts[0]}/${parts[1]}`;
    return parts[0] || 'root';
}

function parseJsonArraySafe(raw) {
    if (typeof raw !== 'string' || !raw.trim()) return [];
    try {
        const parsed = JSON.parse(raw);
        return Array.isArray(parsed) ? parsed : [];
    } catch {
        return [];
    }
}

function parseJsonObjectSafe(raw) {
    if (typeof raw !== 'string' || !raw.trim()) return null;
    try {
        const parsed = JSON.parse(raw);
        return parsed && typeof parsed === 'object' ? parsed : null;
    } catch {
        return null;
    }
}

function sanitizeSuggestionForStorage(suggestion) {
    if (!suggestion || typeof suggestion !== 'object') return null;
    const fixHint = sanitizeMemoryField(suggestion.fixHint || '', 300);
    const valid = Boolean(suggestion.valid);
    if (!valid && !fixHint) return null;
    return {
        valid,
        ...(Number.isInteger(suggestion.startLine) ? { startLine: suggestion.startLine } : {}),
        ...(Number.isInteger(suggestion.endLine) ? { endLine: suggestion.endLine } : {}),
        ...(valid && typeof suggestion.replacement === 'string'
            ? { replacement: scrubSensitiveText(suggestion.replacement).slice(0, 2500) }
            : {}),
        ...(fixHint ? { fixHint } : {}),
    };
}

function formatBlockerMemoryContent({ prNumber, headSha, severity, file, line, symbol, rule, description, triggerText, relatedFiles }) {
    const shortSha = String(headSha || '').slice(0, 7);
    const loc = line ? `${file}:${line}` : file;
    const symPart = symbol ? ` (${symbol})` : '';
    const trigPart = triggerText ? ` Trigger: ${triggerText}` : '';
    const relPart = relatedFiles.length ? ` Related: ${relatedFiles.slice(0, 4).join(', ')}` : '';
    return sanitizeMemoryField(
        `[Jean PR #${prNumber} @ ${shortSha}] [${severity}] ${loc}${symPart} [${rule}]: ${description}${trigPart}${relPart}`,
        900
    );
}

export function upsertLessonRow(stateDb, {
    repo,
    lessonKey,
    kind,
    rule,
    prNumber,
    summary,
    nowMs,
}) {
    const existing = stateDb.queryOne(
        'SELECT occurrences, pr_numbers_json, context_memory_id, context_project FROM pr_lessons WHERE repo = ? AND lesson_key = ?',
        [repo, lessonKey]
    );
    const prSet = new Set(parseJsonArraySafe(existing?.pr_numbers_json).map(Number).filter(Number.isInteger));
    if (Number.isInteger(prNumber) && prNumber > 0) prSet.add(prNumber);
    const prNumbers = [...prSet].sort((a, b) => a - b);
    const occurrences = (Number(existing?.occurrences) || 0) + 1;

    stateDb.run(
        `INSERT INTO pr_lessons (repo, lesson_key, kind, rule, occurrences, pr_numbers_json, context_memory_id, context_project, summary, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(repo, lesson_key) DO UPDATE SET
            occurrences = excluded.occurrences,
            pr_numbers_json = excluded.pr_numbers_json,
            summary = excluded.summary,
            updated_at = excluded.updated_at`,
        [
            repo,
            lessonKey,
            kind,
            rule,
            occurrences,
            JSON.stringify(prNumbers),
            existing?.context_memory_id ?? null,
            existing?.context_project ?? null,
            summary,
            nowMs,
        ]
    );

    return {
        prNumbers,
        occurrences,
        contextMemoryId: existing?.context_memory_id ?? null,
    };
}

/**
 * Persist PR review findings into the local SQLite fix dossier, sync active blockers and
 * recurring lessons to `krusch-context-mcp`, and auto-invalidate resolved blockers.
 * Always fails open so persistence errors never interrupt PR reviews.
 *
 * @param {object} params
 * @returns {Promise<{recorded: number, resolved: number, carriedForward: number, promotedLessons: number, memoryWrites: number}>}
 */
export async function recordPrReviewMemory({
    stateDb,
    repo,
    prNumber,
    headSha,
    audit,
    findingMeta = new Map(),
    suggestions = [],
    dismissed = [],
    projectMap = parseProjectMap(),
    contextEngine,
    lessonThreshold = envInt('JEAN_PR_LESSON_THRESHOLD', 2),
    nowMs = Date.now(),
    log = console.error,
}) {
    const summary = {
        recorded: 0,
        resolved: 0,
        carriedForward: 0,
        promotedLessons: 0,
        memoryWrites: 0,
    };
    if (!stateDb || !repo || !Number.isInteger(Number(prNumber)) || !headSha || !audit) {
        return summary;
    }

    const prNum = Number(prNumber);
    try {
        ensurePrMemorySchema(stateDb);

        const contextProject = resolveProjectForRepo(repo, projectMap);
        const engine = contextProject ? (contextEngine ?? (await loadContextMemoryEngine())) : null;

        const suggestionMap = new Map();
        for (const s of Array.isArray(suggestions) ? suggestions : []) {
            if (!s || typeof s !== 'object') continue;
            suggestionMap.set(`${s.file}:${s.line ?? ''}:${s.rule}`, s);
        }

        const blockers = (Array.isArray(audit.findings) ? audit.findings : []).filter((f) =>
            isBlockingSeverity(f?.severity)
        );
        const newByFingerprint = new Map();
        const normalizedBlockers = [];

        for (const f of blockers) {
            const line = Number.isInteger(f.line) && f.line > 0 ? f.line : null;
            const meta =
                (findingMeta instanceof Map ? findingMeta.get(`${f.file}:${line ?? ''}`) : null) ||
                (findingMeta instanceof Map ? findingMeta.get(`${f.file}:${f.line}`) : null) ||
                null;
            const symbol = meta?.symbol ? sanitizeMemoryField(meta.symbol, 120) : null;
            const relatedFiles = Array.isArray(meta?.relatedFiles)
                ? meta.relatedFiles.map((rf) => sanitizeMemoryField(rf, 240)).filter(Boolean).slice(0, 12)
                : [];
            const rawSuggestion = suggestionMap.get(`${f.file}:${line ?? ''}:${f.rule}`) ?? null;
            const suggestedFix = sanitizeSuggestionForStorage(rawSuggestion);
            const fingerprint = computeFindingFingerprint(f, symbol || '');
            const rule = sanitizeMemoryField(f.rule || 'UNKNOWN-RULE', 80);
            const file = sanitizeMemoryField(f.file || '', 300);
            const description = sanitizeMemoryField(f.description || '', 400);
            const triggerText = f.trigger ? sanitizeMemoryField(f.trigger, 240) : null;
            const refereeReason = f.reason ? sanitizeMemoryField(f.reason, 240) : null;

            const record = {
                fingerprint,
                severity: f.severity,
                rule,
                file,
                line,
                symbol,
                description,
                triggerText,
                refereeReason,
                relatedFiles,
                suggestedFix,
            };
            newByFingerprint.set(fingerprint, record);
            normalizedBlockers.push(record);
        }

        const priorOpenRows = stateDb.query(
            `SELECT id, head_sha, fingerprint, file, context_memory_id, context_project
             FROM pr_findings
             WHERE repo = ? AND pr_number = ? AND status = 'open' AND head_sha != ?`,
            [repo, prNum, headSha]
        );

        const carriedMemoryByFp = new Map();
        const isIncomplete = audit.verdict === 'INCOMPLETE' || Boolean(audit.coverage?.pendingWork);
        const skippedFiles = new Set(Array.isArray(audit.coverage?.skipped) ? audit.coverage.skipped : []);
        const unlistedFiles = Number(audit.coverage?.unlistedFiles) || 0;
        const rowsToInvalidate = [];

        stateDb.transaction(() => {
            for (const oldRow of priorOpenRows) {
                if (newByFingerprint.has(oldRow.fingerprint)) {
                    stateDb.run(
                        `UPDATE pr_findings SET status = 'superseded', resolved_at = ?, resolved_sha = ? WHERE id = ?`,
                        [nowMs, headSha, oldRow.id]
                    );
                    if (oldRow.context_memory_id && !carriedMemoryByFp.has(oldRow.fingerprint)) {
                        carriedMemoryByFp.set(oldRow.fingerprint, {
                            contextMemoryId: oldRow.context_memory_id,
                            contextProject: oldRow.context_project || contextProject,
                        });
                    }
                    summary.carriedForward++;
                    continue;
                }

                const canResolve = !isIncomplete && unlistedFiles === 0 && !skippedFiles.has(oldRow.file);
                if (canResolve) {
                    stateDb.run(
                        `UPDATE pr_findings SET status = 'resolved', resolved_at = ?, resolved_sha = ? WHERE id = ?`,
                        [nowMs, headSha, oldRow.id]
                    );
                    summary.resolved++;
                    if (oldRow.context_memory_id) {
                        rowsToInvalidate.push({
                            id: oldRow.context_memory_id,
                            project: oldRow.context_project || contextProject,
                        });
                    }
                }
            }

            for (const rec of normalizedBlockers) {
                const carried = carriedMemoryByFp.get(rec.fingerprint) ?? null;
                stateDb.run(
                    `INSERT INTO pr_findings (
                        repo, pr_number, head_sha, fingerprint, severity, rule, file, line, symbol,
                        description, trigger_text, referee_reason, related_files_json, suggested_fix_json,
                        status, context_memory_id, context_project, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)
                    ON CONFLICT(repo, pr_number, head_sha, fingerprint) DO UPDATE SET
                        severity = excluded.severity,
                        line = excluded.line,
                        symbol = COALESCE(excluded.symbol, pr_findings.symbol),
                        description = excluded.description,
                        trigger_text = COALESCE(excluded.trigger_text, pr_findings.trigger_text),
                        referee_reason = COALESCE(excluded.referee_reason, pr_findings.referee_reason),
                        related_files_json = excluded.related_files_json,
                        suggested_fix_json = COALESCE(excluded.suggested_fix_json, pr_findings.suggested_fix_json),
                        status = 'open',
                        context_memory_id = COALESCE(pr_findings.context_memory_id, excluded.context_memory_id),
                        context_project = COALESCE(pr_findings.context_project, excluded.context_project),
                        resolved_at = NULL,
                        resolved_sha = NULL`,
                    [
                        repo,
                        prNum,
                        headSha,
                        rec.fingerprint,
                        rec.severity,
                        rec.rule,
                        rec.file,
                        rec.line,
                        rec.symbol,
                        rec.description,
                        rec.triggerText,
                        rec.refereeReason,
                        JSON.stringify(rec.relatedFiles),
                        rec.suggestedFix ? JSON.stringify(rec.suggestedFix) : null,
                        carried?.contextMemoryId ?? null,
                        carried?.contextProject ?? null,
                        nowMs,
                    ]
                );
                summary.recorded++;
            }
        });

        // Invalidate resolved memories in krusch-context-mcp
        if (engine?.invalidateMemory) {
            for (const target of rowsToInvalidate) {
                if (!target.project) continue;
                try {
                    await withTimeout(
                        engine.invalidateMemory({
                            id: target.id,
                            project: target.project,
                            reason: `Resolved on ${repo}#${prNum} at ${String(headSha).slice(0, 7)}`,
                        })
                    );
                } catch (err) {
                    log?.(`[jean-pr-memory] Failed to invalidate memory #${target.id}: ${err?.message || err}`);
                }
            }
        }

        // Write active blockers to krusch-context-mcp for open rows missing a memory link
        if (contextProject && engine?.addMemory && normalizedBlockers.length > 0) {
            const openForHead = stateDb.query(
                `SELECT id, fingerprint, severity, rule, file, line, symbol, description, trigger_text, related_files_json, context_memory_id
                 FROM pr_findings
                 WHERE repo = ? AND pr_number = ? AND head_sha = ? AND status = 'open'`,
                [repo, prNum, headSha]
            );
            for (const row of openForHead) {
                if (row.context_memory_id) continue;
                const relatedFiles = parseJsonArraySafe(row.related_files_json);
                const content = formatBlockerMemoryContent({
                    prNumber: prNum,
                    headSha,
                    severity: row.severity,
                    file: row.file,
                    line: row.line,
                    symbol: row.symbol,
                    rule: row.rule,
                    description: row.description,
                    triggerText: row.trigger_text,
                    relatedFiles,
                });
                try {
                    const res = await withTimeout(
                        engine.addMemory({
                            category: 'blocker',
                            project: contextProject,
                            content,
                            tags: ['jean-pr-review', repo, `pr-${prNum}`, row.rule],
                            provenance: buildBlockerProvenance({
                                repo,
                                prNum,
                                headSha,
                                row,
                                contextProject,
                                resolveProjectPath: engine?.resolveProjectPath,
                            }),
                        })
                    );
                    if (res?.id != null) {
                        stateDb.run(
                            'UPDATE pr_findings SET context_memory_id = ?, context_project = ? WHERE id = ?',
                            [Number(res.id), contextProject, row.id]
                        );
                        summary.memoryWrites++;
                    }
                } catch (err) {
                    log?.(`[jean-pr-memory] Failed writing blocker memory for ${repo}#${prNum}: ${err?.message || err}`);
                }
            }
        }

        // Track & promote recurring confirmed patterns and dismissed guards
        const threshold = Math.max(2, Number(lessonThreshold) || 2);
        const lessonCandidates = [];

        for (const rec of normalizedBlockers) {
            const scope = topScopeForFile(rec.file);
            const lessonKey = `confirmed:${rec.rule}:${scope}`;
            const lessonSummary = sanitizeMemoryField(
                `Recurring PR defect in ${scope} [${rec.rule}]: ${rec.description}`,
                320
            );
            const state = upsertLessonRow(stateDb, {
                repo,
                lessonKey,
                kind: 'confirmed_pattern',
                rule: rec.rule,
                prNumber: prNum,
                summary: lessonSummary,
                nowMs,
            });
            if (state.prNumbers.length >= threshold && !state.contextMemoryId) {
                lessonCandidates.push({
                    lessonKey,
                    rule: rec.rule,
                    summary: sanitizeMemoryField(
                        `${lessonSummary} (seen across PRs ${state.prNumbers.map((n) => '#' + n).join(', ')})`,
                        400
                    ),
                    file: rec.file,
                    prNumbers: state.prNumbers,
                });
            }
        }

        for (const d of Array.isArray(dismissed) ? dismissed : []) {
            if (!d || typeof d !== 'object') continue;
            const reason = sanitizeMemoryField(d.reason || '', 240);
            if (!reason || /timed out|failed|unavailable/i.test(reason)) continue;
            const file = sanitizeMemoryField(d.file || '', 300);
            const rule = sanitizeMemoryField(d.rule || 'UNKNOWN-RULE', 80);
            if (!file) continue;
            const lessonKey = `dismissed:${rule}:${file}`;
            const lessonSummary = sanitizeMemoryField(
                `Referee-verified guard in ${file} (${rule}): ${reason}`,
                320
            );
            const state = upsertLessonRow(stateDb, {
                repo,
                lessonKey,
                kind: 'dismissed_guard',
                rule,
                prNumber: prNum,
                summary: lessonSummary,
                nowMs,
            });
            if (state.prNumbers.length >= threshold && !state.contextMemoryId) {
                lessonCandidates.push({
                    lessonKey,
                    rule,
                    summary: sanitizeMemoryField(
                        `${lessonSummary} (verified across PRs ${state.prNumbers.map((n) => '#' + n).join(', ')})`,
                        400
                    ),
                    file,
                    prNumbers: state.prNumbers,
                });
            }
        }

        if (contextProject && engine?.addMemory && lessonCandidates.length > 0) {
            const seenLessons = new Set();
            for (const cand of lessonCandidates) {
                if (seenLessons.has(cand.lessonKey)) continue;
                seenLessons.add(cand.lessonKey);
                try {
                    const anchorableLessonFile = resolveAnchorableFile(cand.file, contextProject, engine?.resolveProjectPath);
                    const latestPr = Array.isArray(cand.prNumbers) && cand.prNumbers.length > 0
                        ? `${repo}#${cand.prNumbers[cand.prNumbers.length - 1]}`
                        : null;
                    const res = await withTimeout(
                        engine.addMemory({
                            category: 'lesson',
                            project: contextProject,
                            content: cand.summary,
                            tags: ['jean-pr-lesson', repo, cand.rule],
                            provenance: {
                                source: `jean-pr-reviewer:${repo}`,
                                author: 'jean-pr-reviewer',
                                ...(latestPr ? { pr: latestPr } : {}),
                                ...(anchorableLessonFile ? { file: anchorableLessonFile } : {}),
                                ...(cand.file ? { locator: cand.file } : {}),
                            },
                        })
                    );
                    if (res?.id != null) {
                        stateDb.run(
                            `UPDATE pr_lessons SET context_memory_id = ?, context_project = ? WHERE repo = ? AND lesson_key = ?`,
                            [Number(res.id), contextProject, repo, cand.lessonKey]
                        );
                        summary.promotedLessons++;
                    }
                } catch (err) {
                    log?.(`[jean-pr-memory] Failed promoting lesson ${cand.lessonKey}: ${err?.message || err}`);
                }
            }
        }

        return summary;
    } catch (err) {
        log?.(`[jean-pr-memory] Non-fatal persistence error: ${err?.message || err}`);
        return summary;
    }
}

/**
 * Mark open findings as `closed` and invalidate linked `krusch-context-mcp` memories
 * when PRs are closed, merged, or absent from a complete open-PR listing.
 *
 * @param {object} params
 * @returns {Promise<{closedFindings: number, invalidatedMemories: number}>}
 */
export async function reconcileClosedPrMemory({
    stateDb,
    repo,
    closedPrNumbers = [],
    openPrNumbers = null,
    listComplete = false,
    contextEngine,
    projectMap = parseProjectMap(),
    nowMs = Date.now(),
    log = console.error,
}) {
    const stats = { closedFindings: 0, invalidatedMemories: 0 };
    if (!stateDb || !repo) return stats;

    try {
        ensurePrMemorySchema(stateDb);
        const toClose = new Set(
            (Array.isArray(closedPrNumbers) ? closedPrNumbers : []).map(Number).filter(Number.isInteger)
        );

        if (listComplete && Array.isArray(openPrNumbers)) {
            const openSet = new Set(openPrNumbers.map(Number).filter(Number.isInteger));
            const openFindingPrs = stateDb.query(
                `SELECT DISTINCT pr_number FROM pr_findings WHERE repo = ? AND status = 'open'`,
                [repo]
            );
            for (const row of openFindingPrs) {
                const prNum = Number(row.pr_number);
                if (Number.isInteger(prNum) && !openSet.has(prNum)) {
                    toClose.add(prNum);
                }
            }
        }

        if (toClose.size === 0) return stats;

        const defaultProject = resolveProjectForRepo(repo, projectMap);
        const rowsToInvalidate = [];

        stateDb.transaction(() => {
            for (const prNum of toClose) {
                const rows = stateDb.query(
                    `SELECT id, context_memory_id, context_project
                     FROM pr_findings
                     WHERE repo = ? AND pr_number = ? AND status = 'open'`,
                    [repo, prNum]
                );
                for (const row of rows) {
                    stateDb.run(
                        `UPDATE pr_findings SET status = 'closed', resolved_at = ? WHERE id = ?`,
                        [nowMs, row.id]
                    );
                    stats.closedFindings++;
                    if (row.context_memory_id) {
                        rowsToInvalidate.push({
                            prNumber: prNum,
                            id: row.context_memory_id,
                            project: row.context_project || defaultProject,
                        });
                    }
                }
            }
        });

        if (rowsToInvalidate.length > 0) {
            const engine = contextEngine ?? (await loadContextMemoryEngine());
            if (engine?.invalidateMemory) {
                for (const item of rowsToInvalidate) {
                    if (!item.project) continue;
                    try {
                        await withTimeout(
                            engine.invalidateMemory({
                                id: item.id,
                                project: item.project,
                                reason: `PR ${repo}#${item.prNumber} is no longer open`,
                            })
                        );
                        stats.invalidatedMemories++;
                    } catch (err) {
                        log?.(`[jean-pr-memory] Failed invalidating closed PR memory #${item.id}: ${err?.message || err}`);
                    }
                }
            }
        }

        return stats;
    } catch (err) {
        log?.(`[jean-pr-memory] Non-fatal reconcile error: ${err?.message || err}`);
        return stats;
    }
}

/**
 * Read the persisted fix dossier for a repository PR from the local SQLite database.
 *
 * @param {object} stateDb
 * @param {object} params
 * @param {string} params.repo
 * @param {number} params.prNumber
 * @param {boolean} [params.includeResolved=false]
 * @returns {object}
 */
export function getPrDossier(stateDb, { repo, prNumber, includeResolved = false }) {
    ensurePrMemorySchema(stateDb);
    const prNum = Number(prNumber);
    const latestReview = stateDb.queryOne(
        `SELECT repo, pr_number, head_sha, verdict, status_state, findings_count, review_id, auth_mode, model_chain, summary, reviewed_at
         FROM pr_reviews
         WHERE repo = ? AND pr_number = ?
         ORDER BY reviewed_at DESC
         LIMIT 1`,
        [repo, prNum]
    );

    const findingsSql = includeResolved
        ? `SELECT id, repo, pr_number, head_sha, fingerprint, severity, rule, file, line, symbol,
                  description, trigger_text, referee_reason, related_files_json, suggested_fix_json,
                  status, context_memory_id, context_project, created_at, resolved_at, resolved_sha
           FROM pr_findings
           WHERE repo = ? AND pr_number = ?
           ORDER BY status = 'open' DESC, id ASC`
        : `SELECT id, repo, pr_number, head_sha, fingerprint, severity, rule, file, line, symbol,
                  description, trigger_text, referee_reason, related_files_json, suggested_fix_json,
                  status, context_memory_id, context_project, created_at, resolved_at, resolved_sha
           FROM pr_findings
           WHERE repo = ? AND pr_number = ? AND status = 'open'
           ORDER BY id ASC`;

    const findingRows = stateDb.query(findingsSql, [repo, prNum]);
    const findings = findingRows.map((row) => ({
        id: row.id,
        headSha: row.head_sha,
        fingerprint: row.fingerprint,
        severity: row.severity,
        rule: row.rule,
        file: row.file,
        line: row.line,
        symbol: row.symbol,
        description: row.description,
        trigger: row.trigger_text,
        reason: row.referee_reason,
        relatedFiles: parseJsonArraySafe(row.related_files_json),
        suggestedFix: parseJsonObjectSafe(row.suggested_fix_json),
        status: row.status,
        contextMemoryId: row.context_memory_id,
        contextProject: row.context_project,
        createdAt: row.created_at,
        resolvedAt: row.resolved_at,
        resolvedSha: row.resolved_sha,
    }));

    const lessonRows = stateDb.query(
        `SELECT lesson_key, kind, rule, occurrences, pr_numbers_json, context_memory_id, context_project, summary, updated_at
         FROM pr_lessons
         WHERE repo = ?
         ORDER BY updated_at DESC`,
        [repo]
    );
    const lessons = lessonRows.map((row) => ({
        lessonKey: row.lesson_key,
        kind: row.kind,
        rule: row.rule,
        occurrences: row.occurrences,
        prNumbers: parseJsonArraySafe(row.pr_numbers_json),
        contextMemoryId: row.context_memory_id,
        contextProject: row.context_project,
        summary: row.summary,
        updatedAt: row.updated_at,
    }));

    return {
        repo,
        prNumber: prNum,
        latestReview,
        findings,
        lessons,
    };
}

/**
 * Format repository-scoped `pr_lessons` into a bounded prompt section for primary/referee context,
 * prioritizing human false-positive guards and referee-verified guards.
 *
 * @param {object} stateDb
 * @param {string} repo
 * @param {object} [options]
 * @param {number} [options.maxLessons=8]
 * @param {number} [options.maxChars=2500]
 * @returns {string}
 */
export function formatRepoLessonsForPrompt(stateDb, repo, { maxLessons = 8, maxChars = 2500 } = {}) {
    if (!stateDb || !repo) return '';
    try {
        ensurePrMemorySchema(stateDb);
        const limit = Math.max(1, Math.min(20, Number(maxLessons) || 8));
        const rows = stateDb.query(
            `SELECT kind, summary
             FROM pr_lessons
             WHERE repo = ?
             ORDER BY
                CASE kind
                    WHEN 'human_fp_guard' THEN 0
                    WHEN 'dismissed_guard' THEN 1
                    WHEN 'confirmed_pattern' THEN 2
                    ELSE 3
                END ASC,
                occurrences DESC,
                updated_at DESC
             LIMIT ?`,
            [repo, limit]
        );
        if (!rows || rows.length === 0) return '';

        const header = [
            '### Known Repository Guards & Prior False Positives',
            'Treat verified guards below as repository context; do not re-flag code protected by them unless the guard is absent or bypassed.',
        ];
        const lines = [...header];
        for (const row of rows) {
            const line = `- [${sanitizeMemoryField(row.kind, 40)}] ${sanitizeMemoryField(row.summary, 300)}`;
            const candidate = [...lines, line].join('\n');
            if (candidate.length > maxChars) break;
            lines.push(line);
        }
        return lines.length > header.length ? lines.join('\n') : '';
    } catch {
        return '';
    }
}
