/**
 * @file verified-exercise-miner.js
 * @description Verifier-gated exercise miner implementing the Riemann-8K methodology
 * for both Lean 4 (`pascal-formal-kernel`, local-only) and test-backed JS/TS repositories.
 *
 * Capabilities:
 *   - Comment/string-aware extraction of theorem/function parents into `whole`, `plan`,
 *     `resume`, and `repair` exercises sharing a single `parentId`.
 *   - Deterministic verification gates:
 *       * Lean 4: `lake env lean` + strict `#print axioms` verification with statement lock.
 *       * JS/TS: isolated temp-sandbox syntax + optional unit-test command (never mutates live repo).
 *   - Multi-solution canonical deduplication (keeps distinct verified approaches per exercise).
 *   - Deterministic parent-grouped `train`/`val`/`test` splitting with zero-leakage assertion.
 *   - ChatML formatting and fail-closed local-only privacy writer (`*_local.jsonl`, `0o600`).
 */

import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { normalizePortableSftText } from './harness.js';

export const ALLOWED_LEAN_AXIOMS = new Set(['propext', 'Classical.choice', 'Quot.sound']);
export const BANNED_LEAN_AXIOMS = new Set(['sorryAx', 'Lean.ofReduceBool', 'Lean.trustCompiler']);

const BANNED_LEAN_TOKENS_RE = /\b(?:sorry|admit|axiom|native_decide|implemented_by|extern)\b/;
const EXTRA_LEAN_DECL_LINE_RE = /^[ \t]*(?:import|axiom|theorem|lemma|opaque|unsafe|partial|end|namespace)\b/m;
const LEAN_TOP_LEVEL_DECL_RE = /^(?:(?:private|protected)\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_']*)\b/;
const LEAN_NAMESPACE_RE = /^namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)\b/;
const LEAN_SECTION_RE = /^section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b/;
const LEAN_END_RE = /^end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\s*$/;
const LEAN_BOUNDARY_RE = /^(?:theorem|lemma|def|abbrev|structure|inductive|instance|class|namespace|end|section|variable|open|private|protected|axiom|example|noncomputable|mutual|unsafe|partial|attribute|set_option|import|export|syntax|macro|elab|notation|infix|prefix|postfix|local|scoped|@\[|#\[|#)/;

const LEAN_STOP_TOKENS = new Set([
    'by', 'have', 'let', 'in', 'at', 'with', 'fun', 'match', 'if', 'then', 'else',
    'do', 'return', 'show', 'from', 'where', 'end', 'and', 'or', 'not', 'true',
    'false', 'this', 'calc', 'suffices', 'all_goals', 'first', 'repeat', 'try',
    'Type', 'Prop', 'Nat', 'Int', 'Bool', 'String', 'List', 'Option',
]);

const JS_STOP_CALLS = new Set([
    'if', 'for', 'while', 'switch', 'catch', 'return', 'typeof', 'new', 'await',
    'function', 'class', 'super', 'import', 'export', 'yield', 'delete', 'void',
    'throw', 'else', 'try', 'finally', 'case', 'default', 'in', 'of', 'instanceof',
]);

const JS_STUB_PLACEHOLDER_RE = /\/\*\s*\?IMPL\s*\*\/|throw\s+new\s+Error\(\s*['"]Not implemented['"]\s*\)/;
const SECRET_SCRUB_RE = new RegExp(
    '(?:' +
        'AIza' + 'Sy[A-Za-z0-9_-]{33}' +
        '|sk-[A-Za-z0-9_-]{20,}' +
        '|ghp_[A-Za-z0-9]{20,}' +
        '|github_pat_[A-Za-z0-9_]{20,}' +
        '|xox[baprs]-[A-Za-z0-9-]{10,}' +
        '|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----[\\s\\S]*?-----END (?:RSA |OPENSSH |EC )?PRIVATE KEY-----' +
    ')',
    'g'
);

const SKIP_DIRS = new Set(['.git', '.lake', 'node_modules', 'dist', 'data']);

/**
 * Strip Lean 4 line comments (`--`), nested block comments (`/- ... -/`),
 * and string literals (`"..."`) while preserving exact character offsets and newlines.
 *
 * @param {string} source
 * @returns {string}
 */
export function stripLeanCommentsAndStrings(source) {
    const src = String(source ?? '');
    const chars = new Array(src.length);
    let i = 0;
    let blockDepth = 0;
    let inLineComment = false;
    let inString = false;

    const blank = (idx) => {
        chars[idx] = src[idx] === '\n' ? '\n' : ' ';
    };

    while (i < src.length) {
        const ch = src[i];
        const next = i + 1 < src.length ? src[i + 1] : '';

        if (inLineComment) {
            if (ch === '\n') {
                inLineComment = false;
                chars[i] = '\n';
            } else {
                chars[i] = ' ';
            }
            i++;
            continue;
        }

        if (blockDepth > 0) {
            if (ch === '/' && next === '-') {
                blockDepth++;
                blank(i);
                blank(i + 1);
                i += 2;
                continue;
            }
            if (ch === '-' && next === '/') {
                blockDepth--;
                blank(i);
                blank(i + 1);
                i += 2;
                continue;
            }
            blank(i);
            i++;
            continue;
        }

        if (inString) {
            if (ch === '\\' && i + 1 < src.length) {
                blank(i);
                blank(i + 1);
                i += 2;
                continue;
            }
            if (ch === '"') {
                inString = false;
                chars[i] = ' ';
                i++;
                continue;
            }
            blank(i);
            i++;
            continue;
        }

        if (ch === '-' && next === '-') {
            inLineComment = true;
            chars[i] = ' ';
            chars[i + 1] = ' ';
            i += 2;
            continue;
        }

        if (ch === '/' && next === '-') {
            blockDepth = 1;
            chars[i] = ' ';
            chars[i + 1] = ' ';
            i += 2;
            continue;
        }

        if (ch === '"') {
            inString = true;
            chars[i] = ' ';
            i++;
            continue;
        }

        chars[i] = ch;
        i++;
    }

    return chars.join('');
}

const REGEX_PREV_KEYWORDS = new Set([
    'return', 'throw', 'case', 'in', 'of', 'typeof', 'void', 'delete', 'new', 'await', 'yield',
]);

function canStartRegexLiteral(prevSigChar, prevWord) {
    if (!prevSigChar) return true;
    if ('([{:;,!&|?+-*%^~<>=}\n'.includes(prevSigChar)) return true;
    if (REGEX_PREV_KEYWORDS.has(prevWord)) return true;
    return false;
}

/**
 * Strip JS/TS comments (`//`, `/* *\/`), regex literals, single/double-quoted strings,
 * and template literals (tracking `${ ... }` expressions) while preserving exact
 * character offsets and newlines.
 *
 * @param {string} source
 * @returns {string}
 */
export function stripJsCommentsAndStrings(source) {
    const src = String(source ?? '');
    const chars = new Array(src.length);
    let i = 0;
    let inLineComment = false;
    let inBlockComment = false;
    let inRegex = false;
    let inRegexCharClass = false;
    let quote = null; // "'" | '"' | null
    const templateBraceStack = []; // brace depth inside active ${ ... }
    let inTemplate = false;
    let prevSigChar = '';
    let prevWord = '';

    const blank = (idx) => {
        chars[idx] = src[idx] === '\n' ? '\n' : ' ';
    };

    const recordToken = (ch) => {
        if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') return;
        prevSigChar = ch;
        if (/[A-Za-z0-9_$]/.test(ch)) {
            prevWord += ch;
        } else {
            prevWord = '';
        }
    };

    while (i < src.length) {
        const ch = src[i];
        const next = i + 1 < src.length ? src[i + 1] : '';

        if (inLineComment) {
            if (ch === '\n') {
                inLineComment = false;
                chars[i] = '\n';
            } else {
                chars[i] = ' ';
            }
            i++;
            continue;
        }

        if (inBlockComment) {
            if (ch === '*' && next === '/') {
                inBlockComment = false;
                chars[i] = ' ';
                chars[i + 1] = ' ';
                i += 2;
                continue;
            }
            blank(i);
            i++;
            continue;
        }

        if (inRegex) {
            if (ch === '\\' && i + 1 < src.length && src[i + 1] !== '\n') {
                blank(i);
                blank(i + 1);
                i += 2;
                continue;
            }
            if (ch === '\n') {
                // Defensive bailout if '/' was actually division
                inRegex = false;
                inRegexCharClass = false;
                chars[i] = '\n';
                i++;
                continue;
            }
            if (ch === '[' && !inRegexCharClass) {
                inRegexCharClass = true;
                blank(i);
                i++;
                continue;
            }
            if (ch === ']' && inRegexCharClass) {
                inRegexCharClass = false;
                blank(i);
                i++;
                continue;
            }
            if (ch === '/' && !inRegexCharClass) {
                inRegex = false;
                blank(i);
                i++;
                while (i < src.length && /[a-z]/i.test(src[i])) {
                    blank(i);
                    i++;
                }
                prevSigChar = ')';
                prevWord = '';
                continue;
            }
            blank(i);
            i++;
            continue;
        }

        if (quote) {
            if (ch === '\\' && i + 1 < src.length) {
                blank(i);
                blank(i + 1);
                i += 2;
                continue;
            }
            if (ch === quote) {
                quote = null;
                chars[i] = ' ';
                prevSigChar = ')';
                prevWord = '';
                i++;
                continue;
            }
            blank(i);
            i++;
            continue;
        }

        if (inTemplate) {
            if (ch === '\\' && i + 1 < src.length) {
                blank(i);
                blank(i + 1);
                i += 2;
                continue;
            }
            if (ch === '`') {
                inTemplate = false;
                chars[i] = ' ';
                prevSigChar = ')';
                prevWord = '';
                i++;
                continue;
            }
            if (ch === '$' && next === '{') {
                inTemplate = false;
                templateBraceStack.push(0);
                chars[i] = ' ';
                chars[i + 1] = ' ';
                prevSigChar = '{';
                prevWord = '';
                i += 2;
                continue;
            }
            blank(i);
            i++;
            continue;
        }

        if (ch === '/' && next === '/') {
            inLineComment = true;
            chars[i] = ' ';
            chars[i + 1] = ' ';
            i += 2;
            continue;
        }

        if (ch === '/' && next === '*') {
            inBlockComment = true;
            chars[i] = ' ';
            chars[i + 1] = ' ';
            i += 2;
            continue;
        }

        if (ch === '/' && canStartRegexLiteral(prevSigChar, prevWord)) {
            inRegex = true;
            inRegexCharClass = false;
            chars[i] = ' ';
            i++;
            continue;
        }

        if (ch === "'" || ch === '"') {
            quote = ch;
            chars[i] = ' ';
            i++;
            continue;
        }

        if (ch === '`') {
            inTemplate = true;
            chars[i] = ' ';
            i++;
            continue;
        }

        if (templateBraceStack.length > 0) {
            if (ch === '{') {
                templateBraceStack[templateBraceStack.length - 1]++;
            } else if (ch === '}') {
                const top = templateBraceStack[templateBraceStack.length - 1];
                if (top === 0) {
                    templateBraceStack.pop();
                    inTemplate = true;
                    chars[i] = ' ';
                    i++;
                    continue;
                }
                templateBraceStack[templateBraceStack.length - 1] = top - 1;
            }
        }

        chars[i] = ch;
        recordToken(ch);
        i++;
    }

    return chars.join('');
}

function computeLineOffsets(source) {
    const offsets = [0];
    for (let i = 0; i < source.length; i++) {
        if (source[i] === '\n') offsets.push(i + 1);
    }
    return offsets;
}

function resolveLeanNamespace(stack) {
    const parts = [];
    for (const entry of stack) {
        if (entry.kind === 'namespace' && entry.name) parts.push(entry.name);
    }
    return parts.join('.');
}

function findLeanProofSeparator(stripped, startOffset) {
    let parenDepth = 0;
    let bracketDepth = 0;
    let braceDepth = 0;

    for (let i = startOffset; i < stripped.length - 1; i++) {
        const ch = stripped[i];
        const next = stripped[i + 1];

        if (ch === '(') parenDepth++;
        else if (ch === ')') parenDepth = Math.max(0, parenDepth - 1);
        else if (ch === '[') bracketDepth++;
        else if (ch === ']') bracketDepth = Math.max(0, bracketDepth - 1);
        else if (ch === '{') braceDepth++;
        else if (ch === '}') braceDepth = Math.max(0, braceDepth - 1);
        else if (ch === ':' && next === '=' && parenDepth === 0 && bracketDepth === 0 && braceDepth === 0) {
            return i;
        }
    }
    return -1;
}

function extractLeanPlanHints(strippedProof) {
    const seen = new Set();
    const hints = [];
    const tokens = strippedProof.match(/[A-Za-z_][A-Za-z0-9_.']*/g) || [];
    for (const tok of tokens) {
        const cleaned = tok.replace(/^\.+|\.+$/g, '');
        if (cleaned.length < 2) continue;
        if (LEAN_STOP_TOKENS.has(cleaned)) continue;
        if (!seen.has(cleaned)) {
            seen.add(cleaned);
            hints.push(cleaned);
        }
        if (hints.length >= 16) break;
    }
    return hints;
}

function splitLeanResumeProof(referenceProof) {
    const byMatch = referenceProof.match(/^by\b([^\n]*\n)([\s\S]+)$/);
    if (!byMatch) return null;

    const header = `by${byMatch[1]}`;
    const rest = byMatch[2];
    const lines = rest.split('\n');
    const nonEmptyIndices = [];
    for (let i = 0; i < lines.length; i++) {
        if (lines[i].trim().length > 0) nonEmptyIndices.push(i);
    }
    if (nonEmptyIndices.length < 2) return null;

    const splitCount = Math.floor(nonEmptyIndices.length / 2);
    const lastPrefixLineIdx = nonEmptyIndices[splitCount - 1];
    const proofPrefix = header + lines.slice(0, lastPrefixLineIdx + 1).join('\n') + '\n';
    const referenceCompletion = lines.slice(lastPrefixLineIdx + 1).join('\n');
    if (referenceCompletion.trim().length === 0) return null;

    return { proofPrefix, referenceCompletion };
}

function trimLeanProofTail(rawProof, strippedProofSlice) {
    const rawLines = rawProof.split('\n');
    const strippedLines = strippedProofSlice.split('\n');
    let end = rawLines.length;
    while (end > 0) {
        const sLine = (strippedLines[end - 1] ?? '').trim();
        const rLine = (rawLines[end - 1] ?? '').trim();
        if (sLine.length === 0 && (rLine.length === 0 || rLine.startsWith('--'))) {
            end--;
        } else {
            break;
        }
    }
    return rawLines.slice(0, end).join('\n').trimStart();
}

/**
 * Extract `whole`, `plan`, and `resume` exercises from a Lean 4 source file.
 *
 * @param {string} source
 * @param {object} options
 * @param {string} options.relPath
 * @param {'local'|'portable'} [options.privacyScope='local']
 * @param {string[]} [options.includeFormats=['whole','plan','resume']]
 * @returns {{ parents: object[], exercises: object[] }}
 */
export function extractLeanExercisesFromSource(source, {
    relPath,
    privacyScope = 'local',
    includeFormats = ['whole', 'plan', 'resume'],
} = {}) {
    if (!relPath) throw new TypeError('extractLeanExercisesFromSource requires relPath');
    const normalizedRel = String(relPath).replace(/\\/g, '/');
    const src = String(source ?? '').replace(/\r\n/g, '\n');
    const stripped = stripLeanCommentsAndStrings(src);
    const rawLines = src.split('\n');
    const strippedLines = stripped.split('\n');
    const lineOffsets = computeLineOffsets(src);
    const formatSet = new Set(includeFormats);

    const scopeStack = [];
    const parents = [];
    const exercises = [];

    for (let lineIdx = 0; lineIdx < strippedLines.length; lineIdx++) {
        const sLine = strippedLines[lineIdx];

        const nsMatch = sLine.match(LEAN_NAMESPACE_RE);
        if (nsMatch) {
            scopeStack.push({ kind: 'namespace', name: nsMatch[1] });
            continue;
        }
        const secMatch = sLine.match(LEAN_SECTION_RE);
        if (secMatch) {
            scopeStack.push({ kind: 'section', name: secMatch[1] || '' });
            continue;
        }
        const endMatch = sLine.match(LEAN_END_RE);
        if (endMatch) {
            const target = endMatch[1] || '';
            if (scopeStack.length > 0) {
                if (!target || scopeStack[scopeStack.length - 1].name === target) {
                    scopeStack.pop();
                } else {
                    for (let j = scopeStack.length - 1; j >= 0; j--) {
                        if (scopeStack[j].name === target) {
                            scopeStack.splice(j);
                            break;
                        }
                    }
                }
            }
            continue;
        }

        const declMatch = sLine.match(LEAN_TOP_LEVEL_DECL_RE);
        if (!declMatch) continue;

        const localName = declMatch[1];
        const nsPrefix = resolveLeanNamespace(scopeStack);
        const qualifiedName = nsPrefix ? `${nsPrefix}.${localName}` : localName;
        const declStartOffset = lineOffsets[lineIdx];
        const eqOffset = findLeanProofSeparator(stripped, declStartOffset + declMatch[0].length);
        if (eqOffset < 0) continue;

        const eqLineIdx = stripped.slice(0, eqOffset).split('\n').length - 1;
        let endLineIdx = strippedLines.length;
        for (let k = eqLineIdx + 1; k < strippedLines.length; k++) {
            const candidateStripped = strippedLines[k];
            const candidateRaw = rawLines[k];
            if (
                LEAN_BOUNDARY_RE.test(candidateStripped) ||
                candidateRaw.startsWith('/-!') ||
                candidateRaw.startsWith('/--')
            ) {
                // Only treat doc comment as a boundary if we are not inside a block comment.
                if (
                    (candidateRaw.startsWith('/-!') || candidateRaw.startsWith('/--')) &&
                    candidateStripped.trim().length > 0
                ) {
                    continue;
                }
                endLineIdx = k;
                break;
            }
        }

        const proofEndOffset = endLineIdx < lineOffsets.length ? lineOffsets[endLineIdx] : src.length;
        const prefixBeforeProof = src.slice(0, eqOffset + 2);
        const rawProofSlice = src.slice(eqOffset + 2, proofEndOffset);
        const strippedProofSlice = stripped.slice(eqOffset + 2, proofEndOffset);
        const referenceProof = trimLeanProofTail(rawProofSlice, strippedProofSlice);
        if (!referenceProof) continue;

        const parentId = `lean:${normalizedRel}::${qualifiedName}`;
        const promptSource = `${prefixBeforeProof} ?PROOF`;

        parents.push({
            parentId,
            domain: 'lean',
            relPath: normalizedRel,
            localName,
            targetName: qualifiedName,
            line: lineIdx + 1,
            privacyScope,
        });

        let wholeEx = null;
        if (formatSet.has('whole')) {
            wholeEx = {
                exerciseId: `${parentId}#whole`,
                parentId,
                domain: 'lean',
                relPath: normalizedRel,
                localName,
                targetName: qualifiedName,
                format: 'whole',
                expectedFormat: 'lean_proof_term',
                privacyScope,
                prefixBeforeProof,
                promptSource,
                promptPayload: `\`\`\`lean\n${promptSource}\n\`\`\``,
                referenceSolution: referenceProof,
                referenceAnswer: referenceProof,
            };
            exercises.push(wholeEx);
        }

        if (formatSet.has('plan')) {
            const strippedRef = stripLeanCommentsAndStrings(referenceProof);
            const hints = extractLeanPlanHints(strippedRef);
            if (hints.length >= 2) {
                const payload = {
                    task: 'plan',
                    target_theorem: qualifiedName,
                    context: promptSource,
                    hints,
                };
                exercises.push({
                    exerciseId: `${parentId}#plan`,
                    parentId,
                    domain: 'lean',
                    relPath: normalizedRel,
                    localName,
                    targetName: qualifiedName,
                    format: 'plan',
                    expectedFormat: 'json_proof',
                    privacyScope,
                    prefixBeforeProof,
                    promptSource,
                    hints,
                    promptPayload: `Use the context and any helpful hints to prove the theorem. Return JSON with only the string key "proof".\n\nTask input (data):\n${JSON.stringify(payload)}`,
                    referenceSolution: referenceProof,
                    referenceAnswer: JSON.stringify({ proof: referenceProof }),
                });
            }
        }

        if (formatSet.has('resume')) {
            const split = splitLeanResumeProof(referenceProof);
            if (split) {
                const payload = {
                    task: 'resume',
                    target_theorem: qualifiedName,
                    context: prefixBeforeProof,
                    proof_prefix: split.proofPrefix,
                };
                exercises.push({
                    exerciseId: `${parentId}#resume`,
                    parentId,
                    domain: 'lean',
                    relPath: normalizedRel,
                    localName,
                    targetName: qualifiedName,
                    format: 'resume',
                    expectedFormat: 'json_completion',
                    privacyScope,
                    prefixBeforeProof,
                    promptSource,
                    proofPrefix: split.proofPrefix,
                    promptPayload: `Continue the fixed proof_prefix, preserving its indentation. Return JSON with only the string key "completion". It is appended verbatim; do not repeat the prefix or start another by block.\n\nTask input (data):\n${JSON.stringify(payload)}`,
                    referenceSolution: split.referenceCompletion,
                    referenceAnswer: JSON.stringify({ completion: split.referenceCompletion }),
                });
            }
        }
    }

    return { parents, exercises };
}

/**
 * Derive a `repair` exercise from a `whole` Lean exercise, faulty proof, and Lean diagnostic.
 *
 * @param {object} wholeExercise
 * @param {{ faultyProof: string, diagnostic: string }} params
 * @returns {object}
 */
export function buildLeanRepairExercise(wholeExercise, { faultyProof, diagnostic }) {
    if (!wholeExercise || wholeExercise.domain !== 'lean') {
        throw new TypeError('buildLeanRepairExercise requires a Lean exercise object');
    }
    const payload = {
        task: 'repair',
        target_theorem: wholeExercise.targetName,
        context: wholeExercise.promptSource,
        faulty_proof: String(faultyProof ?? ''),
        diagnostic: String(diagnostic ?? ''),
    };
    return {
        exerciseId: `${wholeExercise.parentId}#repair`,
        parentId: wholeExercise.parentId,
        domain: 'lean',
        relPath: wholeExercise.relPath,
        localName: wholeExercise.localName,
        targetName: wholeExercise.targetName,
        format: 'repair',
        expectedFormat: 'json_proof',
        privacyScope: wholeExercise.privacyScope || 'local',
        prefixBeforeProof: wholeExercise.prefixBeforeProof,
        promptSource: wholeExercise.promptSource,
        faultyProof: payload.faulty_proof,
        diagnostic: payload.diagnostic,
        promptPayload: `Repair the faulty Lean 4 proof using the compiler diagnostic. Return JSON with only the string key "proof" containing the complete corrected proof term.\n\nTask input (data):\n${JSON.stringify(payload)}`,
        referenceSolution: wholeExercise.referenceSolution,
        referenceAnswer: JSON.stringify({ proof: wholeExercise.referenceSolution }),
    };
}

function collectFilesSorted(rootDir, exts) {
    if (!fs.existsSync(rootDir)) return [];
    const results = [];
    const walk = (dir) => {
        const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
        for (const entry of entries) {
            if (entry.isDirectory()) {
                if (SKIP_DIRS.has(entry.name)) continue;
                walk(path.join(dir, entry.name));
            } else if (entry.isFile() && exts.some((ext) => entry.name.endsWith(ext))) {
                results.push(path.join(dir, entry.name));
            }
        }
    };
    walk(rootDir);
    return results.sort();
}

/**
 * Recursively extract Lean 4 exercises from a directory.
 *
 * @param {string} dirPath
 * @param {object} [options]
 * @param {string} [options.baseDir]
 * @param {'local'|'portable'} [options.privacyScope='local']
 * @param {string[]} [options.includeFormats]
 * @param {number} [options.limitParents]
 * @param {number} [options.limitExercises]
 * @returns {{ parents: object[], exercises: object[], filesScanned: number }}
 */
export function extractLeanExercisesFromDir(dirPath, options = {}) {
    const absRoot = path.resolve(dirPath);
    const baseDir = options.baseDir ? path.resolve(options.baseDir) : absRoot;
    const files = collectFilesSorted(absRoot, ['.lean']);
    const parents = [];
    const exercises = [];
    let filesScanned = 0;

    for (const file of files) {
        if (options.limitParents && parents.length >= options.limitParents) break;
        if (options.limitExercises && exercises.length >= options.limitExercises) break;
        filesScanned++;
        const source = fs.readFileSync(file, 'utf8');
        const relPath = path.relative(baseDir, file).replace(/\\/g, '/');
        const res = extractLeanExercisesFromSource(source, {
            relPath,
            privacyScope: options.privacyScope ?? 'local',
            includeFormats: options.includeFormats,
        });
        for (const p of res.parents) {
            if (options.limitParents && parents.length >= options.limitParents) break;
            parents.push(p);
        }
        const allowedParents = new Set(parents.map((p) => p.parentId));
        for (const ex of res.exercises) {
            if (!allowedParents.has(ex.parentId)) continue;
            if (options.limitExercises && exercises.length >= options.limitExercises) break;
            exercises.push(ex);
        }
    }

    return { parents, exercises, filesScanned };
}

function resolveLakeBinary() {
    const localBin = path.join(os.homedir(), '.local', 'bin', 'lake');
    if (fs.existsSync(localBin)) return localBin;
    return 'lake';
}

function unwrapCandidatePayload(exercise, rawCandidate, allowRawFallback = false) {
    let text = String(rawCandidate ?? '').trim();
    const fenceMatch = text.match(/^```(?:lean|lean4|json|js|javascript|ts|typescript)?\s*\n([\s\S]*?)\n```$/);
    if (fenceMatch) {
        text = fenceMatch[1];
    }

    if (exercise.format === 'whole') {
        return { ok: true, value: text };
    }

    if (exercise.format === 'resume') {
        try {
            const parsed = JSON.parse(text);
            if (parsed && typeof parsed.completion === 'string') {
                return { ok: true, value: parsed.completion };
            }
            return { ok: false, reason: 'missing_completion_field' };
        } catch {
            if (allowRawFallback) return { ok: true, value: String(rawCandidate ?? '') };
            return { ok: false, reason: 'invalid_json_completion' };
        }
    }

    if (exercise.format === 'plan' || exercise.format === 'repair') {
        const key = exercise.domain === 'lean' ? 'proof' : 'body';
        try {
            const parsed = JSON.parse(text);
            if (parsed && typeof parsed[key] === 'string') {
                return { ok: true, value: parsed[key] };
            }
            return { ok: false, reason: `missing_${key}_field` };
        } catch {
            if (allowRawFallback) return { ok: true, value: text };
            return { ok: false, reason: `invalid_json_${key}` };
        }
    }

    return { ok: true, value: text };
}

function parseLeanAxiomsOutput(output, targetName) {
    const noAxiomsMatch = output.match(/'[^']+'\s+does not depend on any axioms/);
    if (noAxiomsMatch) {
        return { found: true, axioms: [] };
    }
    const depMatch = output.match(/'[^']+'\s+depends on axioms:\s*\[([^\]]*)\]/);
    if (depMatch) {
        const axioms = depMatch[1]
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean);
        return { found: true, axioms };
    }
    // Check target-scoped line defensively if Lean ever formats differently
    if (targetName && output.includes(targetName) && output.includes('does not depend on any axioms')) {
        return { found: true, axioms: [] };
    }
    return { found: false, axioms: [] };
}

/**
 * Deterministically verify a Lean 4 candidate proof using `lake env lean` and `#print axioms`.
 *
 * @param {object} exercise
 * @param {string} candidate
 * @param {object} options
 * @param {string} options.projectRoot
 * @param {number} [options.timeoutMs=60000]
 * @param {boolean} [options.allowRawFallback=true]
 * @param {string} [options.lakeBin]
 * @returns {{ ok: boolean, reason?: string, diagnostic?: string, axioms: string[], reconstructedProof: string, durationMs: number, verifier: 'lean4' }}
 */
export function verifyLeanCandidate(exercise, candidate, {
    projectRoot,
    timeoutMs = 60_000,
    allowRawFallback = true,
    lakeBin,
} = {}) {
    const start = Date.now();
    if (!projectRoot) throw new TypeError('verifyLeanCandidate requires projectRoot');

    const unwrapped = unwrapCandidatePayload(exercise, candidate, allowRawFallback);
    if (!unwrapped.ok) {
        return {
            ok: false,
            reason: unwrapped.reason,
            diagnostic: `Failed to parse candidate payload: ${unwrapped.reason}`,
            axioms: [],
            reconstructedProof: '',
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    const reconstructedProof = exercise.format === 'resume'
        ? `${exercise.proofPrefix}${unwrapped.value}`
        : unwrapped.value;

    if (!reconstructedProof.trim()) {
        return {
            ok: false,
            reason: 'empty_proof',
            diagnostic: 'Candidate proof is empty.',
            axioms: [],
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    const strippedProof = stripLeanCommentsAndStrings(reconstructedProof);
    if (BANNED_LEAN_TOKENS_RE.test(strippedProof)) {
        return {
            ok: false,
            reason: 'banned_token',
            diagnostic: 'Candidate proof contains a forbidden token (sorry, admit, axiom, native_decide, implemented_by, or extern).',
            axioms: [],
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    if (EXTRA_LEAN_DECL_LINE_RE.test(strippedProof)) {
        return {
            ok: false,
            reason: 'extra_declaration',
            diagnostic: 'Candidate proof injects a forbidden top-level declaration or import.',
            axioms: [],
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    const tmpFile = path.join(os.tmpdir(), `riemann_verify_${crypto.randomBytes(8).toString('hex')}.lean`);
    const fileBody = `${exercise.prefixBeforeProof} ${reconstructedProof}\n\n#print axioms ${exercise.localName}\n`;
    const bin = lakeBin || resolveLakeBinary();

    try {
        fs.writeFileSync(tmpFile, fileBody, 'utf8');
        let stdout = '';
        try {
            stdout = execFileSync(bin, ['env', 'lean', tmpFile], {
                cwd: projectRoot,
                encoding: 'utf8',
                timeout: timeoutMs,
                stdio: ['ignore', 'pipe', 'pipe'],
            });
        } catch (err) {
            if (err && err.code === 'ENOENT' && bin === 'lake') {
                const fallback = path.join(os.homedir(), '.local', 'bin', 'lake');
                if (fs.existsSync(fallback)) {
                    stdout = execFileSync(fallback, ['env', 'lean', tmpFile], {
                        cwd: projectRoot,
                        encoding: 'utf8',
                        timeout: timeoutMs,
                        stdio: ['ignore', 'pipe', 'pipe'],
                    });
                } else {
                    throw err;
                }
            } else {
                const combined = `${err?.stdout ?? ''}\n${err?.stderr ?? ''}`.trim() || String(err?.message || err);
                const reason = /unknown module prefix|object file.*does not exist/i.test(combined)
                    ? 'missing_olean'
                    : 'lean_error';
                return {
                    ok: false,
                    reason,
                    diagnostic: combined,
                    axioms: [],
                    reconstructedProof,
                    durationMs: Date.now() - start,
                    verifier: 'lean4',
                };
            }
        }

        if (/declaration uses ['`]sorry['`]/i.test(stdout)) {
            return {
                ok: false,
                reason: 'sorry_used',
                diagnostic: stdout.trim(),
                axioms: ['sorryAx'],
                reconstructedProof,
                durationMs: Date.now() - start,
                verifier: 'lean4',
            };
        }

        const axiomInfo = parseLeanAxiomsOutput(stdout, exercise.localName);
        if (!axiomInfo.found) {
            return {
                ok: false,
                reason: 'missing_axiom_report',
                diagnostic: stdout.trim() || 'Missing #print axioms output.',
                axioms: [],
                reconstructedProof,
                durationMs: Date.now() - start,
                verifier: 'lean4',
            };
        }

        for (const ax of axiomInfo.axioms) {
            if (BANNED_LEAN_AXIOMS.has(ax) || !ALLOWED_LEAN_AXIOMS.has(ax)) {
                return {
                    ok: false,
                    reason: 'disallowed_axiom',
                    diagnostic: `Disallowed axiom dependency: ${ax}`,
                    axioms: axiomInfo.axioms,
                    reconstructedProof,
                    durationMs: Date.now() - start,
                    verifier: 'lean4',
                };
            }
        }

        return {
            ok: true,
            axioms: axiomInfo.axioms,
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    } finally {
        try {
            if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);
        } catch {
            // best-effort temp cleanup
        }
    }
}

function findMatchingBrace(stripped, openBraceOffset) {
    let depth = 0;
    for (let i = openBraceOffset; i < stripped.length; i++) {
        const ch = stripped[i];
        if (ch === '{') depth++;
        else if (ch === '}') {
            depth--;
            if (depth === 0) return i;
        }
    }
    return -1;
}

function findFunctionOpenBrace(stripped, paramsStartOffset) {
    let parenDepth = 0;
    let angleDepth = 0;
    let braceDepth = 0;
    let sawCloseParen = false;

    for (let i = paramsStartOffset; i < stripped.length; i++) {
        const ch = stripped[i];
        if (ch === '(') parenDepth++;
        else if (ch === ')') {
            parenDepth = Math.max(0, parenDepth - 1);
            if (parenDepth === 0) sawCloseParen = true;
        } else if (ch === '<' && sawCloseParen) angleDepth++;
        else if (ch === '>' && sawCloseParen && angleDepth > 0) angleDepth--;
        else if (ch === '{') {
            if (sawCloseParen && parenDepth === 0 && angleDepth === 0 && braceDepth === 0) {
                return i;
            }
            braceDepth++;
        } else if (ch === '}') {
            braceDepth = Math.max(0, braceDepth - 1);
        } else if (ch === ';' && sawCloseParen && parenDepth === 0 && braceDepth === 0) {
            return -1; // declaration/overload without body
        }
    }
    return -1;
}

function extractJsPlanHints(strippedBody) {
    const seen = new Set();
    const hints = [];
    const callRe = /\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/g;
    let m;
    while ((m = callRe.exec(strippedBody)) !== null) {
        const name = m[1];
        if (name.length < 2 || JS_STOP_CALLS.has(name)) continue;
        if (!seen.has(name)) {
            seen.add(name);
            hints.push(name);
        }
        if (hints.length >= 16) break;
    }
    return hints;
}

function splitJsResumeBody(referenceBody) {
    const lines = referenceBody.split('\n');
    const nonEmptyIndices = [];
    for (let i = 0; i < lines.length; i++) {
        if (lines[i].trim().length > 0) nonEmptyIndices.push(i);
    }
    if (nonEmptyIndices.length < 4) return null;

    const splitCount = Math.floor(nonEmptyIndices.length / 2);
    const lastPrefixIdx = nonEmptyIndices[splitCount - 1];
    const bodyPrefix = lines.slice(0, lastPrefixIdx + 1).join('\n') + '\n';
    const referenceCompletion = lines.slice(lastPrefixIdx + 1).join('\n');
    if (referenceCompletion.trim().length === 0) return null;

    return { bodyPrefix, referenceCompletion };
}

/**
 * Extract `whole`, `plan`, and `resume` exercises from exported JS/TS functions.
 *
 * @param {string} source
 * @param {object} options
 * @param {string} options.relPath
 * @param {'local'|'portable'} [options.privacyScope='portable']
 * @param {string[]} [options.includeFormats=['whole','plan','resume']]
 * @returns {{ parents: object[], exercises: object[] }}
 */
export function extractJsTsExercisesFromSource(source, {
    relPath,
    privacyScope = 'portable',
    includeFormats = ['whole', 'plan', 'resume'],
} = {}) {
    if (!relPath) throw new TypeError('extractJsTsExercisesFromSource requires relPath');
    const normalizedRel = String(relPath).replace(/\\/g, '/');
    const src = String(source ?? '').replace(/\r\n/g, '\n');
    const stripped = stripJsCommentsAndStrings(src);
    const formatSet = new Set(includeFormats);

    const parents = [];
    const exercises = [];
    const fnRe = /^export\s+(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\(/gm;
    let m;

    while ((m = fnRe.exec(stripped)) !== null) {
        const fnName = m[1];
        const paramsStart = m.index + m[0].length - 1;
        const openBraceOffset = findFunctionOpenBrace(stripped, paramsStart);
        if (openBraceOffset < 0) continue;
        const closeBraceOffset = findMatchingBrace(stripped, openBraceOffset);
        if (closeBraceOffset < 0) continue;

        const prefixBeforeBody = src.slice(0, openBraceOffset + 1);
        const referenceBody = src.slice(openBraceOffset + 1, closeBraceOffset);
        const suffixAfterBody = src.slice(closeBraceOffset);
        const nonEmptyBodyLines = referenceBody.split('\n').filter((l) => l.trim().length > 0);
        if (nonEmptyBodyLines.length < 2) continue;

        const line = src.slice(0, m.index).split('\n').length;
        const parentId = `jsts:${normalizedRel}::${fnName}`;
        const lang = /\.(?:ts|tsx|mts|cts)$/.test(normalizedRel) ? 'ts' : 'js';
        const promptSource = `${prefixBeforeBody}\n  /* ?IMPL */\n${suffixAfterBody}`;

        parents.push({
            parentId,
            domain: 'jsts',
            relPath: normalizedRel,
            localName: fnName,
            targetName: fnName,
            line,
            privacyScope,
        });

        if (formatSet.has('whole')) {
            exercises.push({
                exerciseId: `${parentId}#whole`,
                parentId,
                domain: 'jsts',
                relPath: normalizedRel,
                localName: fnName,
                targetName: fnName,
                format: 'whole',
                expectedFormat: 'js_function_body',
                privacyScope,
                prefixBeforeBody,
                suffixAfterBody,
                promptSource,
                promptPayload: `Implement the body of \`${fnName}\` inside the \`/* ?IMPL */\` block without changing the signature.\n\n\`\`\`${lang}\n${promptSource}\n\`\`\``,
                referenceSolution: referenceBody,
                referenceAnswer: referenceBody,
            });
        }

        if (formatSet.has('plan')) {
            const strippedBody = stripJsCommentsAndStrings(referenceBody);
            const hints = extractJsPlanHints(strippedBody);
            if (hints.length >= 2) {
                const payload = {
                    task: 'plan',
                    target_function: fnName,
                    context: promptSource,
                    hints,
                };
                exercises.push({
                    exerciseId: `${parentId}#plan`,
                    parentId,
                    domain: 'jsts',
                    relPath: normalizedRel,
                    localName: fnName,
                    targetName: fnName,
                    format: 'plan',
                    expectedFormat: 'json_body',
                    privacyScope,
                    prefixBeforeBody,
                    suffixAfterBody,
                    promptSource,
                    hints,
                    promptPayload: `Implement the body of \`${fnName}\` using any helpful function hints. Return JSON with only the string key "body".\n\nTask input (data):\n${JSON.stringify(payload)}`,
                    referenceSolution: referenceBody,
                    referenceAnswer: JSON.stringify({ body: referenceBody }),
                });
            }
        }

        if (formatSet.has('resume')) {
            const split = splitJsResumeBody(referenceBody);
            if (split) {
                const payload = {
                    task: 'resume',
                    target_function: fnName,
                    context: prefixBeforeBody,
                    body_prefix: split.bodyPrefix,
                };
                exercises.push({
                    exerciseId: `${parentId}#resume`,
                    parentId,
                    domain: 'jsts',
                    relPath: normalizedRel,
                    localName: fnName,
                    targetName: fnName,
                    format: 'resume',
                    expectedFormat: 'json_completion',
                    privacyScope,
                    prefixBeforeBody,
                    suffixAfterBody,
                    promptSource,
                    bodyPrefix: split.bodyPrefix,
                    promptPayload: `Continue the fixed body_prefix inside \`${fnName}\`, preserving indentation. Return JSON with only the string key "completion". It is appended verbatim before the closing brace.\n\nTask input (data):\n${JSON.stringify(payload)}`,
                    referenceSolution: split.referenceCompletion,
                    referenceAnswer: JSON.stringify({ completion: split.referenceCompletion }),
                });
            }
        }
    }

    return { parents, exercises };
}

/**
 * Derive a `repair` exercise from a `whole` JS/TS exercise, faulty body, and diagnostic output.
 *
 * @param {object} wholeExercise
 * @param {{ faultyBody: string, diagnostic: string }} params
 * @returns {object}
 */
export function buildJsTsRepairExercise(wholeExercise, { faultyBody, diagnostic }) {
    if (!wholeExercise || wholeExercise.domain !== 'jsts') {
        throw new TypeError('buildJsTsRepairExercise requires a JS/TS exercise object');
    }
    const payload = {
        task: 'repair',
        target_function: wholeExercise.targetName,
        context: wholeExercise.promptSource,
        faulty_body: String(faultyBody ?? ''),
        diagnostic: String(diagnostic ?? ''),
    };
    return {
        exerciseId: `${wholeExercise.parentId}#repair`,
        parentId: wholeExercise.parentId,
        domain: 'jsts',
        relPath: wholeExercise.relPath,
        localName: wholeExercise.localName,
        targetName: wholeExercise.targetName,
        format: 'repair',
        expectedFormat: 'json_body',
        privacyScope: wholeExercise.privacyScope || 'portable',
        prefixBeforeBody: wholeExercise.prefixBeforeBody,
        suffixAfterBody: wholeExercise.suffixAfterBody,
        promptSource: wholeExercise.promptSource,
        faultyBody: payload.faulty_body,
        diagnostic: payload.diagnostic,
        promptPayload: `Repair the faulty body of \`${wholeExercise.targetName}\` using the diagnostic. Return JSON with only the string key "body".\n\nTask input (data):\n${JSON.stringify(payload)}`,
        referenceSolution: wholeExercise.referenceSolution,
        referenceAnswer: JSON.stringify({ body: wholeExercise.referenceSolution }),
    };
}

/**
 * Recursively extract JS/TS exercises from a directory (skipping test files by default).
 *
 * @param {string} dirPath
 * @param {object} [options]
 * @returns {{ parents: object[], exercises: object[], filesScanned: number }}
 */
export function extractJsTsExercisesFromDir(dirPath, options = {}) {
    const absRoot = path.resolve(dirPath);
    const baseDir = options.baseDir ? path.resolve(options.baseDir) : absRoot;
    const includeTests = Boolean(options.includeTests);
    const files = collectFilesSorted(absRoot, ['.js', '.mjs', '.cjs', '.ts']).filter((f) => {
        if (includeTests) return true;
        const base = path.basename(f);
        return !/(?:^test[-_.]|\.test\.|\.spec\.)/.test(base) && !f.endsWith('.d.ts');
    });

    const parents = [];
    const exercises = [];
    let filesScanned = 0;

    for (const file of files) {
        if (options.limitParents && parents.length >= options.limitParents) break;
        if (options.limitExercises && exercises.length >= options.limitExercises) break;
        filesScanned++;
        const source = fs.readFileSync(file, 'utf8');
        const relPath = path.relative(baseDir, file).replace(/\\/g, '/');
        const res = extractJsTsExercisesFromSource(source, {
            relPath,
            privacyScope: options.privacyScope ?? 'portable',
            includeFormats: options.includeFormats,
        });
        for (const p of res.parents) {
            if (options.limitParents && parents.length >= options.limitParents) break;
            parents.push(p);
        }
        const allowedParents = new Set(parents.map((p) => p.parentId));
        for (const ex of res.exercises) {
            if (!allowedParents.has(ex.parentId)) continue;
            if (options.limitExercises && exercises.length >= options.limitExercises) break;
            exercises.push(ex);
        }
    }

    return { parents, exercises, filesScanned };
}

function copyDirForSandbox(srcDir, dstDir) {
    fs.mkdirSync(dstDir, { recursive: true });
    for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
        if (entry.isDirectory()) {
            if (SKIP_DIRS.has(entry.name)) continue;
            copyDirForSandbox(path.join(srcDir, entry.name), path.join(dstDir, entry.name));
        } else if (entry.isFile()) {
            fs.copyFileSync(path.join(srcDir, entry.name), path.join(dstDir, entry.name));
        }
    }
}

function resolveNode22Binary() {
    if (fs.existsSync('/usr/bin/node')) return '/usr/bin/node';
    return process.execPath;
}

/**
 * Deterministically verify a JS/TS candidate body inside an isolated temp sandbox.
 * Never mutates the live repository.
 *
 * @param {object} exercise
 * @param {string} candidate
 * @param {object} [options]
 * @param {string} [options.verifyDir]
 * @param {string} [options.relPath]
 * @param {{ bin: string, args: string[] }} [options.testCommand]
 * @param {number} [options.timeoutMs=30000]
 * @param {boolean} [options.allowRawFallback=true]
 * @returns {{ ok: boolean, reason?: string, diagnostic?: string, reconstructedFile: string, durationMs: number, verifier: 'jsts-syntax'|'jsts+test' }}
 */
export function verifyJsTsCandidate(exercise, candidate, {
    verifyDir,
    relPath,
    testCommand,
    timeoutMs = 30_000,
    allowRawFallback = true,
} = {}) {
    const start = Date.now();
    const verifier = testCommand ? 'jsts+test' : 'jsts-syntax';
    const unwrapped = unwrapCandidatePayload(exercise, candidate, allowRawFallback);
    if (!unwrapped.ok) {
        return {
            ok: false,
            reason: unwrapped.reason,
            diagnostic: `Failed to parse candidate payload: ${unwrapped.reason}`,
            reconstructedFile: '',
            durationMs: Date.now() - start,
            verifier,
        };
    }

    const candidateBody = exercise.format === 'resume'
        ? `${exercise.bodyPrefix}${unwrapped.value}`
        : unwrapped.value;

    if (!candidateBody.trim()) {
        return {
            ok: false,
            reason: 'empty_body',
            diagnostic: 'Candidate function body is empty.',
            reconstructedFile: '',
            durationMs: Date.now() - start,
            verifier,
        };
    }

    if (JS_STUB_PLACEHOLDER_RE.test(candidateBody)) {
        return {
            ok: false,
            reason: 'stub_placeholder',
            diagnostic: 'Candidate body contains a stub placeholder.',
            reconstructedFile: '',
            durationMs: Date.now() - start,
            verifier,
        };
    }

    const reconstructedFile = `${exercise.prefixBeforeBody}${candidateBody}${exercise.suffixAfterBody}`;
    if (!reconstructedFile.startsWith(exercise.prefixBeforeBody)) {
        return {
            ok: false,
            reason: 'signature_modified',
            diagnostic: 'Function signature lock violated.',
            reconstructedFile,
            durationMs: Date.now() - start,
            verifier,
        };
    }

    const sandboxDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann_jsts_'));
    const effectiveRel = relPath || exercise.relPath || 'candidate.mjs';
    const nodeBin = resolveNode22Binary();

    try {
        let targetFile;
        if (verifyDir) {
            const absVerifyDir = path.resolve(verifyDir);
            copyDirForSandbox(absVerifyDir, sandboxDir);
            const srcNodeModules = path.join(absVerifyDir, 'node_modules');
            if (fs.existsSync(srcNodeModules)) {
                fs.symlinkSync(srcNodeModules, path.join(sandboxDir, 'node_modules'), 'dir');
            }
            targetFile = path.resolve(sandboxDir, effectiveRel);
            if (!targetFile.startsWith(sandboxDir + path.sep)) {
                throw new Error(`Refusing path traversal outside sandbox: ${effectiveRel}`);
            }
            fs.mkdirSync(path.dirname(targetFile), { recursive: true });
            fs.writeFileSync(targetFile, reconstructedFile, 'utf8');
        } else {
            const ext = path.extname(effectiveRel) || '.mjs';
            const checkName = ext === '.js' ? 'candidate.mjs' : `candidate${ext}`;
            targetFile = path.join(sandboxDir, checkName);
            fs.writeFileSync(targetFile, reconstructedFile, 'utf8');
        }

        // 1. Syntax gate
        const isTs = /\.(?:ts|tsx|mts|cts)$/.test(effectiveRel);
        const checkArgs = isTs
            ? ['--experimental-strip-types', '--check', targetFile]
            : ['--check', targetFile];
        try {
            execFileSync(nodeBin, checkArgs, {
                cwd: sandboxDir,
                encoding: 'utf8',
                timeout: timeoutMs,
                stdio: ['ignore', 'pipe', 'pipe'],
            });
        } catch (err) {
            const diag = `${err?.stdout ?? ''}\n${err?.stderr ?? ''}`.trim() || String(err?.message || err);
            return {
                ok: false,
                reason: 'syntax_error',
                diagnostic: diag,
                reconstructedFile,
                durationMs: Date.now() - start,
                verifier,
            };
        }

        // 2. Optional isolated unit-test gate
        if (testCommand && testCommand.bin) {
            const childEnv = { ...process.env };
            // Prevent outer `node --test` runner from forcing child into exit-0 TAP subtest mode.
            delete childEnv.NODE_TEST_CONTEXT;
            try {
                execFileSync(testCommand.bin, testCommand.args || [], {
                    cwd: sandboxDir,
                    env: childEnv,
                    encoding: 'utf8',
                    timeout: timeoutMs,
                    stdio: ['ignore', 'pipe', 'pipe'],
                });
            } catch (err) {
                const diag = `${err?.stdout ?? ''}\n${err?.stderr ?? ''}`.trim() || String(err?.message || err);
                return {
                    ok: false,
                    reason: 'test_failure',
                    diagnostic: diag,
                    reconstructedFile,
                    durationMs: Date.now() - start,
                    verifier,
                };
            }
        }

        return {
            ok: true,
            reconstructedFile,
            durationMs: Date.now() - start,
            verifier,
        };
    } finally {
        try {
            fs.rmSync(sandboxDir, { recursive: true, force: true });
        } catch {
            // best-effort sandbox cleanup
        }
    }
}

/**
 * Canonicalize a solution string for whitespace-insensitive deduplication.
 *
 * @param {string} text
 * @returns {string}
 */
export function canonicalizeSolution(text) {
    const normalized = String(text ?? '')
        .replace(/\r\n/g, '\n')
        .split('\n')
        .map((line) => line.replace(/[ \t]+$/g, ''))
        .join('\n')
        .trim()
        .replace(/\n{2,}/g, '\n');
    return crypto.createHash('sha256').update(normalized).digest('hex');
}

/**
 * Deduplicate verified demonstrations on `(exerciseId, canonicalSolutionHash)` while
 * preserving multiple distinct solutions for the same exercise.
 *
 * @param {Array<{ exerciseId: string, solution: string }>} demos
 * @returns {{ unique: object[], droppedDuplicates: number, multiSolutionExerciseCount: number }}
 */
export function deduplicateDemonstrations(demos) {
    const seenKeys = new Set();
    const solutionsPerExercise = new Map();
    const unique = [];
    let droppedDuplicates = 0;

    for (const demo of demos || []) {
        const key = `${demo.exerciseId}::${canonicalizeSolution(demo.solution)}`;
        if (seenKeys.has(key)) {
            droppedDuplicates++;
            continue;
        }
        seenKeys.add(key);
        unique.push(demo);
        solutionsPerExercise.set(demo.exerciseId, (solutionsPerExercise.get(demo.exerciseId) || 0) + 1);
    }

    let multiSolutionExerciseCount = 0;
    for (const count of solutionsPerExercise.values()) {
        if (count > 1) multiSolutionExerciseCount++;
    }

    return { unique, droppedDuplicates, multiSolutionExerciseCount };
}

function hashToUnitFloat(input) {
    const digest = crypto.createHash('sha256').update(input).digest();
    const uint32 = digest.readUInt32BE(0);
    return uint32 / 0x100000000;
}

/**
 * Assign rows deterministically to `train`, `val`, and `test` grouped strictly by `parentId`.
 *
 * @param {object[]} rows
 * @param {{ valRatio?: number, testRatio?: number, seed?: string }} [options]
 * @returns {{ train: object[], val: object[], test: object[] }}
 */
export function splitByParentGroup(rows, {
    valRatio = 0.1,
    testRatio = 0.1,
    seed = 'riemann-8k-v1',
} = {}) {
    if (valRatio < 0 || testRatio < 0 || valRatio + testRatio >= 1) {
        throw new RangeError('splitByParentGroup requires valRatio >= 0, testRatio >= 0, and valRatio + testRatio < 1');
    }

    const bucketByParent = new Map();
    const train = [];
    const val = [];
    const test = [];

    for (const row of rows || []) {
        const parentId = row?.parentId || row?.parent_id;
        if (!parentId || typeof parentId !== 'string') {
            throw new Error('splitByParentGroup requires every row to have a non-empty parentId/parent_id');
        }
        let bucket = bucketByParent.get(parentId);
        if (!bucket) {
            const u = hashToUnitFloat(`${seed}::${parentId}`);
            if (u < testRatio) bucket = 'test';
            else if (u < testRatio + valRatio) bucket = 'val';
            else bucket = 'train';
            bucketByParent.set(parentId, bucket);
        }
        if (bucket === 'test') test.push(row);
        else if (bucket === 'val') val.push(row);
        else train.push(row);
    }

    return { train, val, test };
}

/**
 * Assert zero overlap of `parentId`/`parent_id` across `train`, `val`, and `test` splits.
 *
 * @param {{ train?: object[], val?: object[], test?: object[] }} splits
 * @returns {{ ok: true, counts: { train: number, val: number, test: number }, uniqueParents: { train: number, val: number, test: number } }}
 */
export function assertZeroParentLeakage({ train = [], val = [], test = [] } = {}) {
    const collect = (arr) => {
        const s = new Set();
        for (const r of arr) {
            const pid = r?.parentId || r?.parent_id;
            if (!pid) throw new Error('assertZeroParentLeakage encountered row without parentId/parent_id');
            s.add(pid);
        }
        return s;
    };

    const pTrain = collect(train);
    const pVal = collect(val);
    const pTest = collect(test);

    const leaked = [];
    for (const pid of pTrain) {
        if (pVal.has(pid) || pTest.has(pid)) leaked.push(pid);
    }
    for (const pid of pVal) {
        if (pTest.has(pid) && !leaked.includes(pid)) leaked.push(pid);
    }

    if (leaked.length > 0) {
        throw new Error(`Parent leakage detected across splits (${leaked.length}): ${leaked.slice(0, 5).join(', ')}`);
    }

    return {
        ok: true,
        counts: { train: train.length, val: val.length, test: test.length },
        uniqueParents: { train: pTrain.size, val: pVal.size, test: pTest.size },
    };
}

function scrubSecretsOnly(text) {
    return String(text ?? '').replace(SECRET_SCRUB_RE, '[REDACTED_SECRET]');
}

/**
 * Format a verified demonstration into a ChatML SFT row.
 * Defaults to `preserveThinking: false` to avoid synthetic-CoT collapse (Memory #1160).
 *
 * @param {object} exercise
 * @param {object} verification
 * @param {object} [options]
 * @returns {object}
 */
export function formatDemonstrationToChatMl(exercise, verification, {
    teacherModel = 'reference',
    project = 'homelab',
    preserveThinking = false,
    reasoning = '',
    answer,
} = {}) {
    const privacyScope = exercise.privacyScope || 'local';
    const isLocal = privacyScope === 'local';

    const sanitize = (s) => (isLocal ? scrubSecretsOnly(s) : normalizePortableSftText(scrubSecretsOnly(s), project));

    const systemPrompt = exercise.domain === 'lean'
        ? 'You are a Lean 4 theorem prover. Return only the requested proof or JSON completion using the supplied context. Do not change the statement, add imports, or use sorry, admit, axioms, or native_decide.'
        : 'You are a Principal JS/TS Engineer. Implement the requested function body or JSON completion without altering the signature or adding placeholders.';

    const finalAnswer = answer !== undefined ? String(answer) : String(exercise.referenceAnswer ?? exercise.referenceSolution ?? '');
    const assistantContent = preserveThinking && reasoning
        ? `<think>\n${sanitize(reasoning)}\n</think>\n${sanitize(finalAnswer)}`
        : sanitize(finalAnswer);

    const idHash = crypto
        .createHash('sha256')
        .update(`${exercise.exerciseId}::${finalAnswer}`)
        .digest('hex')
        .slice(0, 16);

    return {
        id: `${exercise.exerciseId}:${idHash}`,
        parent_id: exercise.parentId,
        exercise_id: exercise.exerciseId,
        exercise_type: exercise.format,
        domain: exercise.domain,
        project,
        source: 'riemann8k_verified_miner',
        teacher_model: teacherModel,
        verification_status: verification?.ok ? 'VERIFIED' : 'UNVERIFIED',
        verifier: verification?.verifier || exercise.domain,
        axioms: Array.isArray(verification?.axioms) ? verification.axioms : [],
        privacy_scope: privacyScope,
        messages: [
            { role: 'system', content: sanitize(systemPrompt) },
            { role: 'user', content: sanitize(exercise.promptPayload || exercise.promptSource || '') },
            { role: 'assistant', content: assistantContent },
        ],
    };
}

/**
 * Write verified dataset rows to JSONL with a fail-closed privacy gate.
 * Local/proprietary splits must end in `_local.jsonl`, stay outside `/public/`, and use mode `0o600`.
 *
 * @param {string} outPath
 * @param {object[]} rows
 * @param {{ privacyScope?: 'local'|'portable' }} [options]
 * @returns {{ written: number, outPath: string, mode: number }}
 */
export function writeVerifiedDatasetJsonl(outPath, rows, { privacyScope = 'local' } = {}) {
    const resolved = path.resolve(outPath);
    const normalized = resolved.replace(/\\/g, '/');
    const base = path.basename(resolved);

    if (privacyScope === 'local') {
        if (/\/public\//i.test(normalized)) {
            throw new Error(`Refusing to write local/proprietary dataset inside public directory: ${resolved}`);
        }
        if (!base.endsWith('_local.jsonl')) {
            throw new Error(`Local/proprietary dataset filename must end with _local.jsonl: ${base}`);
        }
    }

    fs.mkdirSync(path.dirname(resolved), { recursive: true });
    const body = rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length > 0 ? '\n' : '');
    const mode = privacyScope === 'local' ? 0o600 : 0o644;
    fs.writeFileSync(resolved, body, { encoding: 'utf8', mode });
    if (privacyScope === 'local') {
        fs.chmodSync(resolved, 0o600);
    }
    return { written: rows.length, outPath: resolved, mode };
}
