import fs from 'node:fs';
import path from 'node:path';

import { envOr } from '@krusch/toolkit/config';
import { scrubSensitiveText } from '@krusch/toolkit/security';
import { openSqliteDb } from '@krusch/toolkit/sqlite';

export const PR_SYMWAL_CATEGORIES = Object.freeze([
    'pr_false_positive',
    'pr_review_guard',
    'pr_fixer_typecheck',
]);

/**
 * Normalize a model identifier into SymWAL's per-model SQLite filename slug.
 *
 * @param {string} modelId
 * @returns {string|null}
 */
export function modelSlugForSymwal(modelId) {
    const raw = String(modelId || '').trim();
    if (!raw || raw.includes('\0') || raw.includes('/') || raw.includes('\\')) return null;
    const slug = raw.replace(/[^A-Za-z0-9._-]+/g, '_');
    if (!slug || slug.startsWith('.') || slug.includes('..')) return null;
    return slug;
}

/**
 * Resolve the per-model SymWAL SQLite database path under `<storeDir>/models/<slug>.sqlite`.
 *
 * @param {string} modelId
 * @param {string} [storeDir]
 * @returns {string|null}
 */
export function resolveSymwalModelDbPath(modelId, storeDir = envOr('JEAN_SYMWAL_STORE_DIR', '')) {
    const base = String(storeDir || '').trim();
    if (!base || base.includes('\0')) return null;
    const slug = modelSlugForSymwal(modelId);
    if (!slug) return null;
    const modelsDir = path.resolve(base, 'models');
    const dbPath = path.resolve(modelsDir, `${slug}.sqlite`);
    if (!dbPath.startsWith(modelsDir + path.sep)) return null;
    return dbPath;
}

/**
 * Ensure SymWAL's `model_guardrails` schema exists on a per-model SQLite handle.
 *
 * @param {object} db
 */
export function ensureSymwalGuardrailsSchema(db) {
    db.exec(`
        CREATE TABLE IF NOT EXISTS model_guardrails (
            pattern_key TEXT NOT NULL,
            ws_scope TEXT NOT NULL DEFAULT '*',
            category TEXT NOT NULL,
            rule_text TEXT NOT NULL,
            hit_count INTEGER NOT NULL DEFAULT 1,
            fixed_count INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'seed',
            updated_at REAL NOT NULL,
            PRIMARY KEY (pattern_key, ws_scope)
        );
    `);
}

function sanitizeRuleText(raw, maxChars = 320) {
    const cleaned = scrubSensitiveText(String(raw ?? ''))
        .replace(/[\x00-\x1f\x7f]+/g, ' ')
        .replace(/\s{2,}/g, ' ')
        .trim();
    if (cleaned.length <= maxChars) return cleaned;
    let end = maxChars;
    const code = cleaned.charCodeAt(end - 1);
    if (code >= 0xd800 && code <= 0xdbff) end -= 1;
    return cleaned.slice(0, end).trimEnd();
}

/**
 * Read PR-scoped procedural guardrails from a model's SymWAL SQLite brain.
 * Strictly filters by PR categories so sweep-only rules never leak into PR prompts.
 * Always fails open (`''`).
 *
 * @param {object} params
 * @returns {string}
 */
export function readSymwalPrGuardrails({
    modelId,
    repo = null,
    categories = PR_SYMWAL_CATEGORIES,
    storeDir = envOr('JEAN_SYMWAL_STORE_DIR', ''),
    maxRules = 6,
    maxChars = 1800,
} = {}) {
    const dbPath = resolveSymwalModelDbPath(modelId, storeDir);
    if (!dbPath || !fs.existsSync(dbPath)) return '';
    const catList = (Array.isArray(categories) ? categories : [])
        .map((c) => String(c || '').trim())
        .filter(Boolean);
    if (catList.length === 0) return '';

    let db = null;
    try {
        db = openSqliteDb(dbPath, { wal: true, busyTimeout: 3000, readOnly: true });
        const scopes = ['*'];
        if (repo && String(repo).trim()) {
            scopes.push(`github:${String(repo).trim().toLowerCase()}`);
        }
        const catPlaceholders = catList.map(() => '?').join(', ');
        const scopePlaceholders = scopes.map(() => '?').join(', ');
        const limit = Math.max(1, Math.min(20, Number(maxRules) || 6));

        const rows = db.query(
            `SELECT category, rule_text
             FROM model_guardrails
             WHERE category IN (${catPlaceholders})
               AND ws_scope IN (${scopePlaceholders})
             ORDER BY (ws_scope != '*') DESC, hit_count DESC, updated_at DESC
             LIMIT ?`,
            [...catList, ...scopes, limit]
        );
        if (!rows || rows.length === 0) return '';

        const header = ['### Model Procedural Guardrails (SymWAL)'];
        const lines = [...header];
        for (const row of rows) {
            const line = `- [${sanitizeRuleText(row.category, 40)}] ${sanitizeRuleText(row.rule_text, 280)}`;
            const candidate = [...lines, line].join('\n');
            if (candidate.length > maxChars) break;
            lines.push(line);
        }
        return lines.length > header.length ? lines.join('\n') : '';
    } catch {
        return '';
    } finally {
        try {
            db?.close();
        } catch {
            // ignore
        }
    }
}

/**
 * Record or reinforce a PR-scoped procedural guardrail inside the model's SymWAL brain.
 * Always fails open.
 *
 * @param {object} params
 * @returns {{ok: boolean, skipped?: boolean, dbPath?: string, patternKey?: string, wsScope?: string}}
 */
export function recordSymwalPrGuardrail({
    modelId,
    repo = null,
    patternKey,
    category,
    ruleText,
    wsScope = null,
    source = 'jean_pr_reviewer',
    incrementFixed = false,
    storeDir = envOr('JEAN_SYMWAL_STORE_DIR', ''),
    secretRe,
    nowSec = Date.now() / 1000,
    log = console.error,
}) {
    const dbPath = resolveSymwalModelDbPath(modelId, storeDir);
    if (!dbPath) return { ok: false, skipped: true };

    const rawText = String(ruleText ?? '');
    if (!rawText.trim() || (secretRe && secretRe.test(rawText))) {
        return { ok: false, skipped: true };
    }
    const cleanRuleText = sanitizeRuleText(rawText, 320);
    const cleanKey = String(patternKey || '')
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9._:-]+/g, '_')
        .replace(/^_+|_+$/g, '')
        .slice(0, 100);
    const cleanCategory = sanitizeRuleText(category || '', 60);
    if (!cleanRuleText || !cleanKey || !cleanCategory) {
        return { ok: false, skipped: true };
    }

    const scope = wsScope
        ? sanitizeRuleText(wsScope, 120)
        : repo && String(repo).trim()
            ? `github:${String(repo).trim().toLowerCase()}`
            : '*';
    const cleanSource = sanitizeRuleText(source || 'jean_pr_reviewer', 60);
    const fixedDelta = incrementFixed ? 1 : 0;

    let db = null;
    try {
        db = openSqliteDb(dbPath, { wal: true, busyTimeout: 3000 });
        ensureSymwalGuardrailsSchema(db);
        db.run(
            `INSERT INTO model_guardrails (pattern_key, ws_scope, category, rule_text, hit_count, fixed_count, source, updated_at)
             VALUES (?, ?, ?, ?, 1, ?, ?, ?)
             ON CONFLICT(pattern_key, ws_scope) DO UPDATE SET
                category = excluded.category,
                rule_text = excluded.rule_text,
                hit_count = model_guardrails.hit_count + 1,
                fixed_count = model_guardrails.fixed_count + excluded.fixed_count,
                source = excluded.source,
                updated_at = excluded.updated_at`,
            [cleanKey, scope, cleanCategory, cleanRuleText, fixedDelta, cleanSource, Number(nowSec) || Date.now() / 1000]
        );
        return { ok: true, dbPath, patternKey: cleanKey, wsScope: scope };
    } catch (err) {
        log?.(`[jean-pr-symwal] Non-fatal SymWAL write error: ${err?.message || err}`);
        return { ok: false, skipped: true };
    } finally {
        try {
            db?.close();
        } catch {
            // ignore
        }
    }
}
