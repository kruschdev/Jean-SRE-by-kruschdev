/**
 * @file verified-exercise-miner.js
 * @description Verifier-gated exercise miner implementing the Riemann-8K methodology
 * for both Lean 4 (`pascal-formal-kernel`, local-only) and test-backed JS/TS repositories.
 *
 * Capabilities:
 *   - Comment/string/char-aware Lean 4 & comment/string/template/regex-aware JS/TS extraction
 *     of theorem/function parents into `whole`, `plan`, `resume`, and `repair` exercises.
 *   - Deterministic verification gates:
 *       * Lean 4: isolated `elan run <toolchain> lean` (never writes to source tree) +
 *         target-bound `#print axioms` verification + strict single-proof-term & `+native` guards.
 *       * JS/TS: brace-escape & executable-body check + `stripTypeScriptTypes` for `.ts`/`.mts`/`.cts` +
 *         isolated temp-sandbox syntax + optional unit-test command (symlink-safe, strips `NODE_TEST_CONTEXT`).
 *   - Conservative semantic-preserving deduplication (`canonicalizeSolution`, `deduplicateDemonstrations`).
 *   - Leak-free splitting grouped by `file` (default, prevents sibling-prompt leakage) or `parent`.
 *   - ChatML formatting (checks portable normalization invariance before stamping `VERIFIED`)
 *     and fail-closed atomic local-only privacy writer (`*_local.jsonl`, `0o600`, no symlinks).
 */

import crypto from 'node:crypto';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { normalizePortableSftText } from './harness.js';

export const ALLOWED_LEAN_AXIOMS = new Set(['propext', 'Classical.choice', 'Quot.sound']);
export const BANNED_LEAN_AXIOMS = new Set(['sorryAx', 'Lean.ofReduceBool', 'Lean.trustCompiler']);

const BANNED_LEAN_TOKENS_RE = /\b(?:sorry|admit|axiom|native_decide|implemented_by|extern|run_cmd|initialize|builtin_initialize)\b|\+\s*native\b/;
const FORBIDDEN_LEAN_CMD_LINE_RE = /^[ \t]*(?:#(?!\[)|@\[|(?:import|export|axiom|theorem|lemma|def|abbrev|noncomputable|private|protected|instance|example|inductive|structure|class|coinductive|opaque|unsafe|partial|mutual|open|section|end|namespace|variable|attribute|set_option|syntax|macro|macro_rules|elab|elab_rules|binder_predicate|local|scoped|run_cmd|initialize|builtin_initialize)\b)/m;
const LEAN_TOP_LEVEL_DECL_RE = /^(?:(?:private|protected)\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)(?=\s|$|:|\(|\[|\{)/;
const LEAN_NAMESPACE_RE = /^namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)\s*$/;
const LEAN_SECTION_RE = /^section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\s*$/;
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

const REGEX_PREV_KEYWORDS = new Set([
    'return', 'throw', 'case', 'in', 'of', 'typeof', 'void', 'delete', 'new', 'await', 'yield',
]);

const CONTROL_PAREN_KEYWORDS = new Set(['if', 'while', 'for', 'with']);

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

function isLeanIdentChar(ch) {
    return Boolean(ch && /[\p{L}\p{N}_'₀-₉⁰-⁹ₐ-ₜᵢ-ᵪ]/u.test(ch));
}

function tryConsumeLeanCharLiteral(src, i) {
    // Only treat `'` as a char literal start if not immediately preceded by an identifier char (e.g., `h'`, `x'`).
    if (i > 0 && isLeanIdentChar(src[i - 1])) return 0;
    if (i + 2 >= src.length) return 0;
    if (src[i + 1] === '\\') {
        if (src[i + 2] === 'x' && i + 5 < src.length && src[i + 5] === "'") return 6;
        if (src[i + 2] === 'u') {
            if (src[i + 3] === '{') {
                const close = src.indexOf("}'", i + 4);
                if (close > i + 4 && close - i <= 12) return close + 2 - i;
            } else if (i + 7 < src.length && src[i + 7] === "'") {
                return 8;
            }
        }
        if (i + 3 < src.length && src[i + 3] === "'") return 4;
        return 0;
    }
    if (src[i + 1] !== '\n' && src[i + 1] !== "'" && src[i + 2] === "'") return 3;
    return 0;
}

function stripLeanInternal(source) {
    const src = String(source ?? '');
    const chars = new Array(src.length);
    const lineStartBlockDepth = [0];
    const lineStartSafe = [true];
    let i = 0;
    let blockDepth = 0;
    let inLineComment = false;
    let inString = false;

    const blank = (idx) => {
        if (src[idx] === '\n') {
            chars[idx] = '\n';
            lineStartBlockDepth.push(blockDepth);
            lineStartSafe.push(blockDepth === 0 && !inString);
        } else {
            chars[idx] = ' ';
        }
    };

    while (i < src.length) {
        const ch = src[i];
        const next = i + 1 < src.length ? src[i + 1] : '';

        if (inLineComment) {
            if (ch === '\n') {
                inLineComment = false;
                chars[i] = '\n';
                lineStartBlockDepth.push(blockDepth);
                lineStartSafe.push(blockDepth === 0 && !inString);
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

        if (ch === "'") {
            const consumed = tryConsumeLeanCharLiteral(src, i);
            if (consumed > 0) {
                for (let k = 0; k < consumed; k++) blank(i + k);
                i += consumed;
                continue;
            }
        }

        if (ch === '"') {
            inString = true;
            chars[i] = ' ';
            i++;
            continue;
        }

        chars[i] = ch;
        if (ch === '\n') {
            lineStartBlockDepth.push(blockDepth);
            lineStartSafe.push(blockDepth === 0 && !inString);
        }
        i++;
    }

    return { stripped: chars.join(''), lineStartBlockDepth, lineStartSafe };
}

/**
 * Strip Lean 4 line comments (`--`), nested block comments (`/- ... -/`),
 * character literals (`'"'`, `'\n'`), and string literals (`"..."`) while
 * preserving exact character offsets and newlines.
 *
 * @param {string} source
 * @returns {string}
 */
export function stripLeanCommentsAndStrings(source) {
    return stripLeanInternal(source).stripped;
}

function canStartRegexLiteral(prevSigChar, prevWord, closedControlParen) {
    if (closedControlParen) return true;
    if (!prevSigChar) return true;
    if ('([{:;,!&|?+-*%^~<>=}\n'.includes(prevSigChar)) return true;
    if (REGEX_PREV_KEYWORDS.has(prevWord)) return true;
    return false;
}

/**
 * Strip JS/TS comments (`//`, `/* *\/`), regex literals (including control-flow
 * header awareness for `if (x) /}/`), single/double-quoted strings, and template
 * literals (tracking `${ ... }` expressions) while preserving exact character offsets
 * and newlines.
 *
 * @param {string} source
 * @returns {string}
 */
function stripJsInternal(source) {
    const src = String(source ?? '');
    const chars = new Array(src.length);
    const lineStartSafe = [true];
    let i = 0;
    let inLineComment = false;
    let inBlockComment = false;
    let inRegex = false;
    let inRegexCharClass = false;
    let quote = null; // "'" | '"' | null
    const templateBraceStack = [];
    const parenIsControlStack = [];
    let inTemplate = false;
    let prevSigChar = '';
    let prevWord = '';
    let prevWordAfterDot = false;
    let currentWord = '';
    let currentWordAfterDot = false;
    let justClosedControlParen = false;

    const pushJsLineSafe = () => {
        lineStartSafe.push(!inBlockComment && !inTemplate && !quote && templateBraceStack.length === 0);
    };

    const blank = (idx) => {
        if (src[idx] === '\n') {
            chars[idx] = '\n';
            pushJsLineSafe();
        } else {
            chars[idx] = ' ';
        }
    };

    const flushWord = () => {
        if (currentWord) {
            prevWord = currentWord;
            prevWordAfterDot = currentWordAfterDot;
            currentWord = '';
            currentWordAfterDot = false;
        }
    };

    const resetWords = () => {
        prevWord = '';
        prevWordAfterDot = false;
        currentWord = '';
        currentWordAfterDot = false;
    };

    const recordToken = (ch) => {
        if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') {
            flushWord();
            return;
        }
        justClosedControlParen = false;
        if (/[A-Za-z0-9_$]/.test(ch)) {
            if (!currentWord) {
                currentWordAfterDot = prevSigChar === '.';
            }
            currentWord += ch;
            prevSigChar = ch;
            return;
        }
        flushWord();
        if (ch === '(') {
            parenIsControlStack.push(!prevWordAfterDot && CONTROL_PAREN_KEYWORDS.has(prevWord));
        } else if (ch === ')') {
            const wasControl = parenIsControlStack.length > 0 ? parenIsControlStack.pop() : false;
            justClosedControlParen = wasControl;
        }
        prevSigChar = ch;
        prevWord = '';
        prevWordAfterDot = false;
    };

    while (i < src.length) {
        const ch = src[i];
        const next = i + 1 < src.length ? src[i + 1] : '';

        if (inLineComment) {
            if (ch === '\n') {
                inLineComment = false;
                chars[i] = '\n';
                pushJsLineSafe();
                currentWord = '';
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
                currentWord = '';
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
                inRegex = false;
                inRegexCharClass = false;
                chars[i] = '\n';
                pushJsLineSafe();
                prevWord = '';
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
                justClosedControlParen = false;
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
                resetWords();
                justClosedControlParen = false;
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
                resetWords();
                justClosedControlParen = false;
                i++;
                continue;
            }
            if (ch === '$' && next === '{') {
                inTemplate = false;
                templateBraceStack.push(0);
                chars[i] = ' ';
                chars[i + 1] = ' ';
                prevSigChar = '{';
                resetWords();
                justClosedControlParen = false;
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
            flushWord();
            i += 2;
            continue;
        }

        if (ch === '/' && next === '*') {
            inBlockComment = true;
            chars[i] = ' ';
            chars[i + 1] = ' ';
            flushWord();
            i += 2;
            continue;
        }

        if (ch === '/' && (flushWord(), canStartRegexLiteral(prevSigChar, prevWord, justClosedControlParen))) {
            inRegex = true;
            inRegexCharClass = false;
            chars[i] = ' ';
            resetWords();
            i++;
            continue;
        }

        if (ch === "'" || ch === '"') {
            quote = ch;
            chars[i] = ' ';
            resetWords();
            i++;
            continue;
        }

        if (ch === '`') {
            inTemplate = true;
            chars[i] = ' ';
            resetWords();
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
        if (ch === '\n') pushJsLineSafe();
        recordToken(ch);
        i++;
    }

    return { stripped: chars.join(''), lineStartSafe };
}

export function stripJsCommentsAndStrings(source) {
    return stripJsInternal(source).stripped;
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

function codePointBefore(str, idx) {
    if (idx <= 0) return '';
    const prevCode = str.charCodeAt(idx - 1);
    if (prevCode >= 0xDC00 && prevCode <= 0xDFFF && idx >= 2) {
        const hi = str.charCodeAt(idx - 2);
        if (hi >= 0xD800 && hi <= 0xDBFF) {
            return str.slice(idx - 2, idx);
        }
    }
    return str[idx - 1];
}

function codePointAtPos(str, idx) {
    if (idx >= str.length) return '';
    const cp = str.codePointAt(idx);
    return cp === undefined ? '' : String.fromCodePoint(cp);
}

function findLeanProofSeparator(stripped, startOffset, maxOffset) {
    let parenDepth = 0;
    let bracketDepth = 0;
    let braceDepth = 0;
    const assignStack = []; // { indent: number, seenAssign: boolean }
    let lineStartOffset = stripped.lastIndexOf('\n', Math.max(0, startOffset - 1)) + 1;
    let afterNewline = false;
    const limit = Math.min(stripped.length - 1, maxOffset);

    const matchWordAt = (pos, word) =>
        stripped.slice(pos, pos + word.length) === word &&
        !isLeanIdentChar(codePointBefore(stripped, pos)) &&
        !isLeanIdentChar(codePointAtPos(stripped, pos + word.length));

    for (let i = startOffset; i < limit; i++) {
        const ch = stripped[i];
        const next = stripped[i + 1];

        if (ch === '\n') {
            lineStartOffset = i + 1;
            afterNewline = true;
            continue;
        }

        if (afterNewline && ch !== ' ' && ch !== '\t' && ch !== '\r') {
            const col = i - lineStartOffset;
            afterNewline = false;
            while (
                assignStack.length > 0 &&
                assignStack[assignStack.length - 1].seenAssign &&
                col <= assignStack[assignStack.length - 1].indent &&
                ch !== '|' && ch !== '+' && ch !== '-' && ch !== '*' && ch !== '/' && ch !== '='
            ) {
                assignStack.pop();
            }
        }

        if (ch === '(') parenDepth++;
        else if (ch === ')') parenDepth = Math.max(0, parenDepth - 1);
        else if (ch === '[') bracketDepth++;
        else if (ch === ']') bracketDepth = Math.max(0, bracketDepth - 1);
        else if (ch === '{') braceDepth++;
        else if (ch === '}') braceDepth = Math.max(0, braceDepth - 1);
        else if (parenDepth === 0 && bracketDepth === 0 && braceDepth === 0) {
            if (ch === 'l' && matchWordAt(i, 'let')) {
                assignStack.push({ indent: i - lineStartOffset, seenAssign: false });
                i += 2;
                continue;
            }
            if (ch === 'h' && matchWordAt(i, 'have')) {
                assignStack.push({ indent: i - lineStartOffset, seenAssign: false });
                i += 3;
                continue;
            }
            if (ch === ';' && assignStack.length > 0 && assignStack[assignStack.length - 1].seenAssign) {
                assignStack.pop();
                continue;
            }
            if (ch === ':' && next === '=') {
                if (assignStack.length > 0 && !assignStack[assignStack.length - 1].seenAssign) {
                    assignStack[assignStack.length - 1].seenAssign = true;
                    i++;
                    continue;
                }
                return i;
            }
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
    // Strip the COMPLETE proof first so block comments opened on the `by` header line keep state.
    const fullStripped = stripLeanCommentsAndStrings(referenceProof);
    const strippedRestLines = fullStripped.slice(header.length).split('\n');
    const lines = rest.split('\n');
    const nonEmptyIndices = [];
    for (let i = 0; i < lines.length; i++) {
        if ((strippedRestLines[i] ?? '').trim().length > 0) nonEmptyIndices.push(i);
    }
    if (nonEmptyIndices.length < 2) return null;

    const splitCount = Math.floor(nonEmptyIndices.length / 2);
    const lastPrefixLineIdx = nonEmptyIndices[splitCount - 1];
    const proofPrefix = header + lines.slice(0, lastPrefixLineIdx + 1).join('\n') + '\n';
    const referenceCompletion = lines.slice(lastPrefixLineIdx + 1).join('\n');
    const strippedCompletion = fullStripped.slice(proofPrefix.length);
    if (strippedCompletion.trim().length === 0) return null;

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

function isLeanBoundaryLine(rawLine, strippedLine, startBlockDepth) {
    if (startBlockDepth > 0) return false;
    if (LEAN_BOUNDARY_RE.test(strippedLine)) return true;
    if (rawLine.startsWith('/-!') || rawLine.startsWith('/--')) return true;
    return false;
}

/**
 * Build a compact, deterministic prompt context for Lean 4 theorems while leaving
 * full-file `prefixBeforeProof` untouched for `verifyLeanCandidate`.
 *
 * @param {string} src
 * @param {number} declStartOffset
 * @param {number} eqOffset
 * @param {number} maxContextChars
 * @returns {{ promptSource: string, resumeContext: string, compacted: boolean }}
 */
export function buildCompactLeanPromptContext(src, declStartOffset, eqOffset, maxContextChars = 0) {
    const fullPrefix = src.slice(0, eqOffset + 2);
    const fullPrompt = `${fullPrefix} ?PROOF`;
    if (!maxContextChars || maxContextChars <= 0 || fullPrompt.length <= maxContextChars) {
        return {
            promptSource: fullPrompt,
            resumeContext: fullPrefix,
            compacted: false,
        };
    }

    const headerCap = Math.min(4000, Math.floor(maxContextChars * 0.25));
    const prefixBeforeDecl = src.slice(0, declStartOffset);
    const { stripped: strippedPrefix, lineStartBlockDepth, lineStartSafe } = stripLeanInternal(`${prefixBeforeDecl}\n`);
    const strippedLines = strippedPrefix.split('\n');
    let committedHeaderEnd = 0;
    let cursor = 0;
    let lineIdx = 0;
    while (cursor < declStartOffset) {
        const nl = src.indexOf('\n', cursor);
        const lineEnd = nl >= 0 && nl < declStartOffset ? nl + 1 : declStartOffset;
        if (lineEnd > headerCap) break;
        const depthStart = lineStartBlockDepth[lineIdx] ?? 0;
        const depthEnd = lineStartBlockDepth[lineIdx + 1] ?? depthStart;
        const sTrim = (strippedLines[lineIdx] ?? '').trim();
        const isHeaderLine =
            depthStart > 0 ||
            sTrim === '' ||
            /^(?:import|open|namespace|section|variable)\b/.test(sTrim);
        if (!isHeaderLine) break;
        if (depthEnd === 0) {
            committedHeaderEnd = lineEnd;
        }
        cursor = lineEnd;
        lineIdx++;
    }

    let header = src.slice(0, committedHeaderEnd);
    const sigText = src.slice(declStartOffset, eqOffset + 2);
    const proofSuffix = ' ?PROOF';
    const gapMarkerText = '\n-- ... omitted earlier context ...\n';
    const floorLen = sigText.length + proofSuffix.length;
    if (header.length + floorLen > maxContextChars) {
        committedHeaderEnd = 0;
        header = '';
    }
    let availBefore = Math.max(0, maxContextChars - header.length - floorLen);
    const allowGapMarker = declStartOffset > committedHeaderEnd && availBefore >= gapMarkerText.length;
    if (allowGapMarker) {
        availBefore -= gapMarkerText.length;
    }
    const rawBeforeStart = Math.max(committedHeaderEnd, declStartOffset - availBefore);
    let localBeforeStart = rawBeforeStart;
    if (rawBeforeStart > committedHeaderEnd && src[rawBeforeStart - 1] !== '\n') {
        const nl = src.indexOf('\n', rawBeforeStart);
        localBeforeStart = (nl >= 0 && nl < declStartOffset) ? nl + 1 : declStartOffset;
    }
    if (localBeforeStart < declStartOffset) {
        const prefixLineOffsets = computeLineOffsets(prefixBeforeDecl);
        let safeStart = declStartOffset;
        for (let k = 0; k < prefixLineOffsets.length; k++) {
            const off = prefixLineOffsets[k];
            if (off < localBeforeStart) continue;
            if (lineStartSafe[k] === true) {
                safeStart = off;
                break;
            }
        }
        localBeforeStart = safeStart;
    }
    const localBefore = src.slice(localBeforeStart, declStartOffset);
    const gapMarker = (allowGapMarker && localBeforeStart > committedHeaderEnd) ? gapMarkerText : '';
    const resumeContext = `${header}${gapMarker}${localBefore}${sigText}`;
    const compactPrompt = `${resumeContext}${proofSuffix}`;
    if (compactPrompt.length >= fullPrompt.length) {
        return {
            promptSource: fullPrompt,
            resumeContext: fullPrefix,
            compacted: false,
        };
    }
    return {
        promptSource: compactPrompt,
        resumeContext,
        compacted: true,
    };
}

function advanceJsBlockCommentState(rawLine, inBlockComment) {
    let i = 0;
    let inComment = inBlockComment;
    let quote = '';
    while (i < rawLine.length) {
        const ch = rawLine[i];
        const next = rawLine[i + 1] || '';
        if (inComment) {
            if (ch === '*' && next === '/') {
                inComment = false;
                i += 2;
                continue;
            }
            i++;
            continue;
        }
        if (quote) {
            if (ch === '\\') {
                i += 2;
                continue;
            }
            if (ch === quote) quote = '';
            i++;
            continue;
        }
        if (ch === '"' || ch === "'" || ch === '`') {
            quote = ch;
            i++;
            continue;
        }
        if (ch === '/' && next === '/') break;
        if (ch === '/' && next === '*') {
            inComment = true;
            i += 2;
            continue;
        }
        i++;
    }
    return inComment;
}

/**
 * Build a compact, deterministic prompt context for JS/TS functions while leaving
 * full-file `prefixBeforeBody`/`suffixAfterBody` untouched for `verifyJsTsCandidate`.
 *
 * @param {string} src
 * @param {number} fnStartOffset
 * @param {number} openBraceOffset
 * @param {number} closeBraceOffset
 * @param {number} maxContextChars
 * @returns {{ promptSource: string, resumeContext: string, compacted: boolean }}
 */
export function buildCompactJsPromptContext(src, fnStartOffset, openBraceOffset, closeBraceOffset, maxContextChars = 0) {
    const fullPrefix = src.slice(0, openBraceOffset + 1);
    const fullSuffix = src.slice(closeBraceOffset);
    const fullPrompt = `${fullPrefix}\n  /* ?IMPL */\n${fullSuffix}`;
    if (!maxContextChars || maxContextChars <= 0 || fullPrompt.length <= maxContextChars) {
        return {
            promptSource: fullPrompt,
            resumeContext: fullPrefix,
            compacted: false,
        };
    }

    const headerCap = Math.min(4000, Math.floor(maxContextChars * 0.25));
    const prefixBeforeFn = src.slice(0, fnStartOffset);
    const { stripped: strippedPrefix, lineStartSafe } = stripJsInternal(prefixBeforeFn);
    let committedHeaderEnd = 0;
    let cursor = 0;
    let inBlockComment = false;
    let inImportStmt = false;
    let importBraceDepth = 0;
    let importSawFrom = false;
    while (cursor < fnStartOffset) {
        const nl = src.indexOf('\n', cursor);
        const lineEnd = nl >= 0 && nl < fnStartOffset ? nl + 1 : fnStartOffset;
        if (lineEnd > headerCap) break;
        const rawLine = src.slice(cursor, lineEnd);
        const sLine = strippedPrefix.slice(cursor, lineEnd);
        const sTrim = sLine.trim();
        const startedInComment = inBlockComment;
        const startsImportLike = !startedInComment && !inImportStmt &&
            /^(?:import\b|export\s+(?:type\s+)?\{|export\s+\*\s+from\b)/.test(sTrim);
        const startsRequire = !startedInComment && !inImportStmt &&
            /^(?:const|let|var)\s+.*=\s*require\s*\(/.test(sTrim);

        if (!startedInComment && !inImportStmt && !startsImportLike && !startsRequire && sTrim !== '') {
            break;
        }

        inBlockComment = advanceJsBlockCommentState(rawLine, inBlockComment);

        if (startsImportLike || inImportStmt) {
            inImportStmt = true;
            for (const ch of sLine) {
                if (ch === '{') importBraceDepth++;
                else if (ch === '}') importBraceDepth = Math.max(0, importBraceDepth - 1);
            }
            if (/\bfrom\b/.test(sLine)) importSawFrom = true;
            const rawNoLineComment = rawLine.replace(/\/\/.*$/, '');
            const closesWithString = importSawFrom && /\bfrom\s*["'`][^"'`]+["'`]\s*;?\s*$/.test(rawNoLineComment);
            const closesSideEffect = !importSawFrom && /\bimport\s+["'`][^"'`]+["'`]\s*;?\s*$/.test(rawNoLineComment);
            if (importBraceDepth === 0 && (sLine.includes(';') || closesWithString || closesSideEffect)) {
                inImportStmt = false;
                importSawFrom = false;
            }
        }

        if (!inBlockComment && !inImportStmt) {
            committedHeaderEnd = lineEnd;
        }
        cursor = lineEnd;
    }

    let header = src.slice(0, committedHeaderEnd);
    const sigText = src.slice(fnStartOffset, openBraceOffset + 1);
    const gapMarkerText = '\n/* ... omitted earlier context ... */\n';
    const trailingMarkerText = '\n/* ... omitted trailing context ... */';
    const implMarker = '\n  /* ?IMPL */\n';
    const floorLen = sigText.length + implMarker.length + 1; // +1 for closing `}`
    if (header.length + floorLen > maxContextChars) {
        committedHeaderEnd = 0;
        header = '';
    }
    let rem = Math.max(0, maxContextChars - header.length - floorLen);
    const allowGapMarker = fnStartOffset > committedHeaderEnd && rem >= gapMarkerText.length;
    if (allowGapMarker) rem -= gapMarkerText.length;
    const allowTrailingMarker = closeBraceOffset + 1 < src.length && rem >= trailingMarkerText.length;
    if (allowTrailingMarker) rem -= trailingMarkerText.length;
    const beforeBudget = Math.floor(rem * 0.7);
    const afterBudget = rem - beforeBudget;

    const rawBeforeStart = Math.max(committedHeaderEnd, fnStartOffset - beforeBudget);
    let localBeforeStart = rawBeforeStart;
    if (rawBeforeStart > committedHeaderEnd && src[rawBeforeStart - 1] !== '\n') {
        const nl = src.indexOf('\n', rawBeforeStart);
        localBeforeStart = (nl >= 0 && nl < fnStartOffset) ? nl + 1 : fnStartOffset;
    }
    if (localBeforeStart < fnStartOffset) {
        const prefixLineOffsets = computeLineOffsets(prefixBeforeFn);
        let safeStart = fnStartOffset;
        for (let k = 0; k < prefixLineOffsets.length; k++) {
            const off = prefixLineOffsets[k];
            if (off < localBeforeStart) continue;
            if (lineStartSafe[k] === true) {
                safeStart = off;
                break;
            }
        }
        localBeforeStart = safeStart;
    }
    const localBefore = src.slice(localBeforeStart, fnStartOffset);
    const gapMarker = (allowGapMarker && localBeforeStart > committedHeaderEnd) ? gapMarkerText : '';

    const rawAfterEnd = Math.min(src.length, closeBraceOffset + 1 + afterBudget);
    let localAfterEnd = rawAfterEnd;
    if (rawAfterEnd < src.length && src[rawAfterEnd] !== '\n') {
        const nl = src.lastIndexOf('\n', rawAfterEnd);
        localAfterEnd = (nl > closeBraceOffset) ? nl : closeBraceOffset + 1;
    }
    const localAfter = src.slice(closeBraceOffset, localAfterEnd);
    const trailingMarker = (allowTrailingMarker && localAfterEnd < src.length) ? trailingMarkerText : '';

    const resumeContext = `${header}${gapMarker}${localBefore}${sigText}`;
    const compactPrompt = `${resumeContext}${implMarker}${localAfter}${trailingMarker}`;
    if (compactPrompt.length >= fullPrompt.length) {
        return {
            promptSource: fullPrompt,
            resumeContext: fullPrefix,
            compacted: false,
        };
    }
    return {
        promptSource: compactPrompt,
        resumeContext,
        compacted: true,
    };
}

/**
 * Extract `whole`, `plan`, and `resume` exercises from a Lean 4 source file.
 *
 * @param {string} source
 * @param {object} options
 * @param {string} options.relPath
 * @param {'local'|'portable'} [options.privacyScope='local']
 * @param {string[]} [options.includeFormats=['whole','plan','resume']]
 * @param {number} [options.maxContextChars=0]
 * @returns {{ parents: object[], exercises: object[] }}
 */
export function extractLeanExercisesFromSource(source, {
    relPath,
    privacyScope = 'local',
    includeFormats = ['whole', 'plan', 'resume'],
    maxContextChars = 0,
} = {}) {
    if (!relPath) throw new TypeError('extractLeanExercisesFromSource requires relPath');
    const normalizedRel = String(relPath).replace(/\\/g, '/');
    const src = String(source ?? '').replace(/\r\n/g, '\n');
    const { stripped, lineStartBlockDepth } = stripLeanInternal(src);
    const rawLines = src.split('\n');
    const strippedLines = stripped.split('\n');
    const lineOffsets = computeLineOffsets(src);
    const formatSet = new Set(includeFormats);

    const scopeStack = [];
    const parents = [];
    const exercises = [];

    for (let lineIdx = 0; lineIdx < strippedLines.length; lineIdx++) {
        if ((lineStartBlockDepth[lineIdx] ?? 0) > 0) continue;
        const sLine = strippedLines[lineIdx];

        const nsMatch = sLine.match(LEAN_NAMESPACE_RE);
        if (nsMatch) {
            const parts = nsMatch[1].split('.').filter(Boolean);
            for (const part of parts) {
                scopeStack.push({ kind: 'namespace', name: part });
            }
            continue;
        }
        const secMatch = sLine.match(LEAN_SECTION_RE);
        if (secMatch) {
            const parts = (secMatch[1] || '').split('.').filter(Boolean);
            if (parts.length === 0) {
                scopeStack.push({ kind: 'section', name: '' });
            } else {
                for (const part of parts) scopeStack.push({ kind: 'section', name: part });
            }
            continue;
        }
        const endMatch = sLine.match(LEAN_END_RE);
        if (endMatch) {
            const targetParts = (endMatch[1] || '').split('.').filter(Boolean).reverse();
            if (scopeStack.length > 0) {
                if (targetParts.length === 0) {
                    scopeStack.pop();
                } else {
                    for (const part of targetParts) {
                        for (let j = scopeStack.length - 1; j >= 0; j--) {
                            if (scopeStack[j].name === part) {
                                scopeStack.splice(j, 1);
                                break;
                            }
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

        // Bound separator search to the next top-level declaration line.
        let declLimitLine = strippedLines.length;
        for (let k = lineIdx + 1; k < strippedLines.length; k++) {
            if (isLeanBoundaryLine(rawLines[k], strippedLines[k], lineStartBlockDepth[k] ?? 0)) {
                declLimitLine = k;
                break;
            }
        }
        const declLimitOffset = declLimitLine < lineOffsets.length ? lineOffsets[declLimitLine] : src.length;
        const eqOffset = findLeanProofSeparator(stripped, declStartOffset + declMatch[0].length, declLimitOffset);
        if (eqOffset < 0) continue;

        const eqLineIdx = stripped.slice(0, eqOffset).split('\n').length - 1;
        let endLineIdx = strippedLines.length;
        for (let k = eqLineIdx + 1; k < strippedLines.length; k++) {
            if (isLeanBoundaryLine(rawLines[k], strippedLines[k], lineStartBlockDepth[k] ?? 0)) {
                endLineIdx = k;
                break;
            }
        }

        const proofEndOffset = endLineIdx < lineOffsets.length ? lineOffsets[endLineIdx] : src.length;
        const prefixBeforeProof = src.slice(0, eqOffset + 2);
        const rawProofSlice = src.slice(eqOffset + 2, proofEndOffset);
        const strippedProofSlice = stripped.slice(eqOffset + 2, proofEndOffset);
        const referenceProof = trimLeanProofTail(rawProofSlice, strippedProofSlice);
        if (!referenceProof || stripLeanCommentsAndStrings(referenceProof).trim().length === 0) continue;

        const parentId = `lean:${normalizedRel}::${qualifiedName}`;
        const ctx = buildCompactLeanPromptContext(src, declStartOffset, eqOffset, maxContextChars);
        const promptSource = ctx.promptSource;

        parents.push({
            parentId,
            domain: 'lean',
            relPath: normalizedRel,
            localName,
            targetName: qualifiedName,
            line: lineIdx + 1,
            privacyScope,
        });

        if (formatSet.has('whole')) {
            exercises.push({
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
                contextCompacted: ctx.compacted,
                promptPayload: `\`\`\`lean\n${promptSource}\n\`\`\``,
                referenceSolution: referenceProof,
                referenceAnswer: referenceProof,
            });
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
                    contextCompacted: ctx.compacted,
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
                    context: ctx.resumeContext,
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
                    contextCompacted: ctx.compacted,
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
    if (!fs.existsSync(rootDir)) {
        throw new Error(`Input directory does not exist: ${rootDir}`);
    }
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
            maxContextChars: options.maxContextChars ?? 0,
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

function resolveElanBinary() {
    const localElan = path.join(os.homedir(), '.local', 'bin', 'elan');
    if (fs.existsSync(localElan)) return localElan;
    return 'elan';
}

function resolveLeanBinary() {
    const localLean = path.join(os.homedir(), '.local', 'bin', 'lean');
    if (fs.existsSync(localLean)) return localLean;
    return 'lean';
}

function unwrapCandidatePayload(exercise, rawCandidate, allowRawFallback = false) {
    const rawStr = String(rawCandidate ?? '');
    let text = rawStr;
    // Consume only fence markers; keep the newline terminating the last code line intact.
    const fenceMatch = rawStr.match(/^```(?:lean|lean4|json|js|javascript|ts|typescript)?[ \t]*\r?\n([\s\S]*?)```[ \t]*(?:\r?\n)?$/);
    if (fenceMatch) {
        text = fenceMatch[1];
    }

    if (exercise.format === 'whole') {
        // Preserve raw JS/TS whitespace (e.g. trailing newline after `// comment`).
        return { ok: true, value: exercise.domain === 'lean' ? text.trim() : text };
    }

    if (exercise.format === 'resume') {
        try {
            const parsed = JSON.parse(text.trim());
            if (parsed && typeof parsed === 'object' && !Array.isArray(parsed) && typeof parsed.completion === 'string') {
                return { ok: true, value: parsed.completion };
            }
            return { ok: false, reason: 'missing_completion_field' };
        } catch {
            if (allowRawFallback) return { ok: true, value: text };
            return { ok: false, reason: 'invalid_json_completion' };
        }
    }

    if (exercise.format === 'plan' || exercise.format === 'repair') {
        const key = exercise.domain === 'lean' ? 'proof' : 'body';
        try {
            const parsed = JSON.parse(text.trim());
            if (parsed && typeof parsed === 'object' && !Array.isArray(parsed) && typeof parsed[key] === 'string') {
                return { ok: true, value: parsed[key] };
            }
            return { ok: false, reason: `missing_${key}_field` };
        } catch {
            if (allowRawFallback) return { ok: true, value: exercise.domain === 'lean' ? text.trim() : text };
            return { ok: false, reason: `invalid_json_${key}` };
        }
    }

    return { ok: true, value: text };
}

function isMatchingLeanAxiomTarget(reportedName, targetName, localName) {
    if (!reportedName) return false;
    if (targetName && reportedName === targetName) return true;
    if (reportedName.startsWith('_private.')) {
        const idx = reportedName.indexOf('.0.');
        if (idx > 0) {
            const strippedPriv = reportedName.slice(idx + 3);
            if (targetName && strippedPriv === targetName) return true;
            if (!targetName && localName && strippedPriv === localName) return true;
        }
    }
    if (!targetName && localName && reportedName === localName) return true;
    return false;
}

function parseLeanAxiomsOutput(output, targetName, localName) {
    const reports = [];
    const noAxiomsRe = /^'((?:[^'\r\n]|'(?!\s+does not depend on any axioms))+)'\s+does not depend on any axioms/gm;
    const depAxiomsRe = /^'((?:[^'\r\n]|'(?!\s+depends on axioms:))+)'\s+depends on axioms:\s*\[([^\]]*)\]/gm;
    let m;
    while ((m = noAxiomsRe.exec(output)) !== null) {
        reports.push({ name: m[1], axioms: [] });
    }
    while ((m = depAxiomsRe.exec(output)) !== null) {
        const axioms = m[2].split(',').map((s) => s.trim()).filter(Boolean);
        reports.push({ name: m[1], axioms });
    }

    if (reports.length === 0) {
        return { found: false, ambiguous: false, axioms: [] };
    }
    if (reports.length > 1) {
        return { found: false, ambiguous: true, axioms: [], reports };
    }
    const only = reports[0];
    if (!isMatchingLeanAxiomTarget(only.name, targetName, localName)) {
        return { found: false, ambiguous: true, axioms: only.axioms, reports };
    }
    return { found: true, ambiguous: false, axioms: only.axioms };
}

/**
 * Deterministically verify a Lean 4 candidate proof inside an isolated temp working
 * directory (never writes `lake-manifest.json` or any artifact into `projectRoot`),
 * enforcing single-proof-term, banned-token, and target-bound `#print axioms` checks.
 *
 * @param {object} exercise
 * @param {string} candidate
 * @param {object} options
 * @param {string} options.projectRoot
 * @param {number} [options.timeoutMs=60000]
 * @param {boolean} [options.allowRawFallback=true]
 * @param {string} [options.leanBin]
 * @param {string} [options.elanBin]
 * @returns {{ ok: boolean, reason?: string, diagnostic?: string, axioms: string[], reconstructedProof: string, durationMs: number, verifier: 'lean4' }}
 */
export function verifyLeanCandidate(exercise, candidate, {
    projectRoot,
    timeoutMs = 60_000,
    allowRawFallback = true,
    leanBin,
    elanBin,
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

    const strippedProof = stripLeanCommentsAndStrings(reconstructedProof);
    if (!strippedProof.trim()) {
        return {
            ok: false,
            reason: 'empty_proof',
            diagnostic: 'Candidate proof is empty or comment-only.',
            axioms: [],
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    if (BANNED_LEAN_TOKENS_RE.test(strippedProof)) {
        return {
            ok: false,
            reason: 'banned_token',
            diagnostic: 'Candidate proof contains a forbidden token (sorry, admit, axiom, native_decide, +native, implemented_by, extern, run_cmd, or initialize).',
            axioms: [],
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    if (FORBIDDEN_LEAN_CMD_LINE_RE.test(strippedProof)) {
        return {
            ok: false,
            reason: 'extra_declaration',
            diagnostic: 'Candidate proof injects a forbidden top-level command or declaration.',
            axioms: [],
            reconstructedProof,
            durationMs: Date.now() - start,
            verifier: 'lean4',
        };
    }

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann_lean_'));
    const tmpFile = path.join(tmpDir, 'verify.lean');
    const fileBody = `${exercise.prefixBeforeProof} ${reconstructedProof}\n\n#print axioms ${exercise.localName}\n`;

    const toolchainPath = path.join(projectRoot, 'lean-toolchain');
    const toolchain = fs.existsSync(toolchainPath)
        ? fs.readFileSync(toolchainPath, 'utf8').trim()
        : '';

    const childEnv = { ...process.env };
    const builtLibDir = path.join(projectRoot, '.lake', 'build', 'lib', 'lean');
    if (fs.existsSync(builtLibDir)) {
        childEnv.LEAN_PATH = childEnv.LEAN_PATH ? `${builtLibDir}:${childEnv.LEAN_PATH}` : builtLibDir;
    }

    try {
        fs.writeFileSync(tmpFile, fileBody, 'utf8');
        let res;
        if (leanBin) {
            res = spawnSync(leanBin, [tmpFile], {
                cwd: tmpDir,
                env: childEnv,
                encoding: 'utf8',
                timeout: timeoutMs,
            });
        } else if (toolchain) {
            const elan = elanBin || resolveElanBinary();
            res = spawnSync(elan, ['run', toolchain, 'lean', tmpFile], {
                cwd: tmpDir,
                env: childEnv,
                encoding: 'utf8',
                timeout: timeoutMs,
            });
        } else {
            res = spawnSync(resolveLeanBinary(), [tmpFile], {
                cwd: tmpDir,
                env: childEnv,
                encoding: 'utf8',
                timeout: timeoutMs,
            });
        }

        if (res.error) {
            return {
                ok: false,
                reason: res.error.code === 'ENOENT' ? 'lean_unavailable' : 'lean_exec_error',
                diagnostic: String(res.error.message || res.error),
                axioms: [],
                reconstructedProof,
                durationMs: Date.now() - start,
                verifier: 'lean4',
            };
        }

        const combined = `${res.stdout ?? ''}\n${res.stderr ?? ''}`.trim();
        if (res.status !== 0) {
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

        if (/declaration uses ['`]sorry['`]/i.test(combined)) {
            return {
                ok: false,
                reason: 'sorry_used',
                diagnostic: combined,
                axioms: ['sorryAx'],
                reconstructedProof,
                durationMs: Date.now() - start,
                verifier: 'lean4',
            };
        }

        const axiomInfo = parseLeanAxiomsOutput(combined, exercise.targetName, exercise.localName);
        if (axiomInfo.ambiguous) {
            return {
                ok: false,
                reason: 'ambiguous_axiom_report',
                diagnostic: `Unexpected or ambiguous #print axioms output: ${combined}`,
                axioms: axiomInfo.axioms,
                reconstructedProof,
                durationMs: Date.now() - start,
                verifier: 'lean4',
            };
        }
        if (!axiomInfo.found) {
            return {
                ok: false,
                reason: 'missing_axiom_report',
                diagnostic: combined || 'Missing #print axioms output.',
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
            fs.rmSync(tmpDir, { recursive: true, force: true });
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
    if (stripped[paramsStartOffset] !== '(') return -1;
    let parenDepth = 0;
    let braceDepth = 0;
    let bracketDepth = 0;
    let closeParenIdx = -1;
    for (let i = paramsStartOffset; i < stripped.length; i++) {
        const ch = stripped[i];
        if (ch === '(') parenDepth++;
        else if (ch === ')') {
            parenDepth--;
            if (parenDepth === 0 && braceDepth === 0 && bracketDepth === 0) {
                closeParenIdx = i;
                break;
            }
            if (parenDepth < 0) return -1;
        } else if (ch === '{') braceDepth++;
        else if (ch === '}') {
            braceDepth--;
            if (braceDepth < 0) return -1;
        } else if (ch === '[') bracketDepth++;
        else if (ch === ']') {
            bracketDepth--;
            if (bracketDepth < 0) return -1;
        }
    }
    if (closeParenIdx < 0) return -1;
    for (let i = closeParenIdx + 1; i < stripped.length; i++) {
        const ch = stripped[i];
        if (/\s/.test(ch)) continue;
        return ch === '{' ? i : -1;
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
    const strippedBodyLines = stripJsCommentsAndStrings(referenceBody).split('\n');
    const lines = referenceBody.split('\n');
    const nonEmptyIndices = [];
    for (let i = 0; i < lines.length; i++) {
        if ((strippedBodyLines[i] ?? '').trim().length > 0) nonEmptyIndices.push(i);
    }
    if (nonEmptyIndices.length < 4) return null;

    const splitCount = Math.floor(nonEmptyIndices.length / 2);
    const lastPrefixIdx = nonEmptyIndices[splitCount - 1];
    const bodyPrefix = lines.slice(0, lastPrefixIdx + 1).join('\n') + '\n';
    const referenceCompletion = lines.slice(lastPrefixIdx + 1).join('\n');
    if (stripJsCommentsAndStrings(referenceCompletion).trim().length === 0) return null;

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
 * @param {number} [options.maxContextChars=0]
 * @returns {{ parents: object[], exercises: object[] }}
 */
export function extractJsTsExercisesFromSource(source, {
    relPath,
    privacyScope = 'portable',
    includeFormats = ['whole', 'plan', 'resume'],
    maxContextChars = 0,
} = {}) {
    if (!relPath) throw new TypeError('extractJsTsExercisesFromSource requires relPath');
    const normalizedRel = String(relPath).replace(/\\/g, '/');
    const lowerRel = normalizedRel.toLowerCase();
    const ext = path.extname(lowerRel);
    if (
        ext === '.tsx' ||
        lowerRel.endsWith('.d.ts') ||
        lowerRel.endsWith('.d.mts') ||
        lowerRel.endsWith('.d.cts')
    ) {
        return { parents: [], exercises: [] };
    }
    const src = String(source ?? '').replace(/\r\n/g, '\n');
    let scanSource = src;
    if (ext === '.ts' || ext === '.mts' || ext === '.cts') {
        let typeStripped;
        try {
            typeStripped = stripTypeScriptTypes(src, { mode: 'strip' });
        } catch {
            return { parents: [], exercises: [] };
        }
        const aligned = src.startsWith('\uFEFF') && typeStripped.length + 1 === src.length
            ? `\uFEFF${typeStripped}`
            : typeStripped;
        if (aligned.length !== src.length) {
            return { parents: [], exercises: [] };
        }
        scanSource = aligned;
    }
    const stripped = stripJsCommentsAndStrings(scanSource);
    const formatSet = new Set(includeFormats);

    const parents = [];
    const exercises = [];
    const fnRe = /^export\s+(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(/gm;
    let m;

    while ((m = fnRe.exec(stripped)) !== null) {
        const fnName = m[1];
        const paramsStart = m.index + m[0].length - 1;
        const openBraceOffset = findFunctionOpenBrace(stripped, paramsStart);
        if (openBraceOffset < 0) continue;
        const closeBraceOffset = findMatchingBrace(stripped, openBraceOffset);
        if (closeBraceOffset < 0) continue;
        if (src[openBraceOffset] !== '{' || src[closeBraceOffset] !== '}') continue;

        const prefixBeforeBody = src.slice(0, openBraceOffset + 1);
        const referenceBody = src.slice(openBraceOffset + 1, closeBraceOffset);
        const suffixAfterBody = src.slice(closeBraceOffset);
        const strippedBody = stripJsCommentsAndStrings(referenceBody);
        const nonEmptyBodyLines = strippedBody.split('\n').filter((l) => l.trim().length > 0);
        if (nonEmptyBodyLines.length < 2) continue;

        const line = src.slice(0, m.index).split('\n').length;
        const parentId = `jsts:${normalizedRel}::${fnName}`;
        const lang = /\.(?:ts|tsx|mts|cts)$/.test(normalizedRel) ? 'ts' : 'js';
        const ctx = buildCompactJsPromptContext(src, m.index, openBraceOffset, closeBraceOffset, maxContextChars);
        const promptSource = ctx.promptSource;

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
                contextCompacted: ctx.compacted,
                promptPayload: `Implement the body of \`${fnName}\` inside the \`/* ?IMPL */\` block without changing the signature.\n\n\`\`\`${lang}\n${promptSource}\n\`\`\``,
                referenceSolution: referenceBody,
                referenceAnswer: referenceBody,
            });
        }

        if (formatSet.has('plan')) {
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
                    contextCompacted: ctx.compacted,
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
                    context: ctx.resumeContext,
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
                    contextCompacted: ctx.compacted,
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
            maxContextChars: options.maxContextChars ?? 0,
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

function findNearestExistingAncestor(targetPath) {
    let cur = path.resolve(targetPath);
    while (!fs.existsSync(cur)) {
        const parent = path.dirname(cur);
        if (parent === cur) break;
        cur = parent;
    }
    return cur;
}

function checkJsBodyBraceBalance(strippedBody) {
    let depth = 0;
    for (let i = 0; i < strippedBody.length; i++) {
        const ch = strippedBody[i];
        if (ch === '{') depth++;
        else if (ch === '}') {
            depth--;
            if (depth < 0) return false;
        }
    }
    return depth === 0;
}

/**
 * Deterministically verify a JS/TS candidate body inside an isolated temp sandbox.
 * Enforces brace-balance lock, `stripTypeScriptTypes` validation for TypeScript,
 * symlink-safe sandbox writes, source identity matching, and zero live-repo mutation.
 *
 * @param {object} exercise
 * @param {string} candidate
 * @param {object} [options]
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

    const strippedBody = stripJsCommentsAndStrings(candidateBody);
    // Reject bodies/completions containing only whitespace, semicolons, or empty nested blocks `{ ; }`.
    const hasExecutableToken = (s) => /[^\s;{}]/.test(s);
    if (!hasExecutableToken(strippedBody)) {
        return {
            ok: false,
            reason: 'empty_body',
            diagnostic: 'Candidate function body is empty, comment-only, semicolon-only, or contains only empty blocks.',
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

    if (!checkJsBodyBraceBalance(strippedBody)) {
        return {
            ok: false,
            reason: 'brace_escape',
            diagnostic: 'Candidate body leaves unmatched braces or escapes the enclosing function block.',
            reconstructedFile: '',
            durationMs: Date.now() - start,
            verifier,
        };
    }

    const rawEffectiveRel = relPath || exercise.relPath || 'candidate.mjs';
    const effectiveRel = rawEffectiveRel.replace(/\\/g, '/');
    const normalizedExerciseRel = (exercise.relPath || '').replace(/\\/g, '/');

    if (
        effectiveRel.split('/').includes('node_modules') ||
        effectiveRel.split('/').includes('..') ||
        path.isAbsolute(rawEffectiveRel)
    ) {
        return {
            ok: false,
            reason: 'unsafe_relpath',
            diagnostic: `Refusing unsafe target path inside sandbox: ${rawEffectiveRel}`,
            reconstructedFile: '',
            durationMs: Date.now() - start,
            verifier,
        };
    }

    if (normalizedExerciseRel && relPath && (rawEffectiveRel !== normalizedExerciseRel || effectiveRel !== normalizedExerciseRel)) {
        return {
            ok: false,
            reason: 'relpath_mismatch',
            diagnostic: `Target path "${rawEffectiveRel}" does not match exercise source "${normalizedExerciseRel}".`,
            reconstructedFile: '',
            durationMs: Date.now() - start,
            verifier,
        };
    }

    const reconstructedFile = `${exercise.prefixBeforeBody}${candidateBody}${exercise.suffixAfterBody}`;
    const sandboxDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann_jsts_'));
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
            const realSandbox = fs.realpathSync(sandboxDir);
            targetFile = path.resolve(sandboxDir, effectiveRel);
            if (!targetFile.startsWith(sandboxDir + path.sep)) {
                throw new Error(`Refusing path traversal outside sandbox: ${effectiveRel}`);
            }
            const nearest = findNearestExistingAncestor(targetFile);
            const realNearest = fs.realpathSync(nearest);
            if (realNearest !== realSandbox && !realNearest.startsWith(realSandbox + path.sep)) {
                return {
                    ok: false,
                    reason: 'unsafe_relpath',
                    diagnostic: `Target resolves outside sandbox: ${effectiveRel}`,
                    reconstructedFile,
                    durationMs: Date.now() - start,
                    verifier,
                };
            }
            if (fs.existsSync(targetFile) && fs.lstatSync(targetFile).isSymbolicLink()) {
                return {
                    ok: false,
                    reason: 'unsafe_relpath',
                    diagnostic: `Refusing to overwrite symlink target inside sandbox: ${effectiveRel}`,
                    reconstructedFile,
                    durationMs: Date.now() - start,
                    verifier,
                };
            }
            fs.mkdirSync(path.dirname(targetFile), { recursive: true });
            fs.writeFileSync(targetFile, reconstructedFile, 'utf8');
        } else {
            const ext = path.extname(effectiveRel) || '.mjs';
            const checkName = ext === '.js' ? 'candidate.mjs' : `candidate${ext}`;
            targetFile = path.join(sandboxDir, checkName);
            fs.writeFileSync(targetFile, reconstructedFile, 'utf8');
        }

        // 1. Syntax gate (use stripTypeScriptTypes for .ts/.mts/.cts because Node 22 `--experimental-strip-types --check` silently exits 0).
        const ext = path.extname(effectiveRel).toLowerCase();
        if (ext === '.tsx') {
            return {
                ok: false,
                reason: 'unsupported_tsx',
                diagnostic: 'TSX syntax checking requires tsc; unsupported by Node strip-only mode.',
                reconstructedFile,
                durationMs: Date.now() - start,
                verifier,
            };
        }

        let syntaxCheckTarget = targetFile;
        let tempStrippedFile = '';
        let typeErasedOrRawFile = reconstructedFile;
        if (ext === '.ts' || ext === '.mts' || ext === '.cts') {
            let strippedJs;
            try {
                strippedJs = stripTypeScriptTypes(reconstructedFile, { mode: 'strip' });
            } catch (err) {
                return {
                    ok: false,
                    reason: 'syntax_error',
                    diagnostic: String(err?.message || err),
                    reconstructedFile,
                    durationMs: Date.now() - start,
                    verifier,
                };
            }
            typeErasedOrRawFile = strippedJs;
            const jsExt = ext === '.cts' ? '.cjs' : '.mjs';
            tempStrippedFile = path.join(sandboxDir, `__riemann_syntax_check${jsExt}`);
            fs.writeFileSync(tempStrippedFile, strippedJs, 'utf8');
            syntaxCheckTarget = tempStrippedFile;
        }

        // Verify the submitted span itself retains executable code in the full reconstructed
        // (and, for TS, type-erased offset-preserving) file context. Account for Node 22 BOM removal.
        const strippedFull = stripJsCommentsAndStrings(typeErasedOrRawFile);
        const bomOffset = reconstructedFile.startsWith('\uFEFF') && !typeErasedOrRawFile.startsWith('\uFEFF') ? 1 : 0;
        if (typeErasedOrRawFile.length + bomOffset !== reconstructedFile.length) {
            return {
                ok: false,
                reason: 'offset_mismatch',
                diagnostic: 'Unexpected length mismatch after TypeScript type stripping.',
                reconstructedFile,
                durationMs: Date.now() - start,
                verifier,
            };
        }
        const bodyStart = exercise.prefixBeforeBody.length;
        const spanStart = Math.max(0, (exercise.format === 'resume'
            ? bodyStart + String(exercise.bodyPrefix ?? '').length
            : bodyStart) - bomOffset);
        const spanEnd = Math.max(spanStart, bodyStart + candidateBody.length - bomOffset);
        if (!hasExecutableToken(strippedFull.slice(spanStart, spanEnd))) {
            return {
                ok: false,
                reason: 'empty_body',
                diagnostic: 'Submitted code span contains no executable statements.',
                reconstructedFile,
                durationMs: Date.now() - start,
                verifier,
            };
        }

        try {
            execFileSync(nodeBin, ['--check', syntaxCheckTarget], {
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
        } finally {
            if (tempStrippedFile && fs.existsSync(tempStrippedFile)) {
                fs.unlinkSync(tempStrippedFile);
            }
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
 * Conservative canonical hash for deduplication that preserves internal blank lines
 * inside multiline strings/templates.
 *
 * @param {string} text
 * @returns {string}
 */
export function canonicalizeSolution(text) {
    const normalized = String(text ?? '')
        .replace(/\r\n/g, '\n')
        .replace(/^\n+|\n+$/g, '')
        .split('\n')
        .map((line) => line.replace(/[ \t]+$/g, ''))
        .join('\n');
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

function extractSplitGroupKey(row, groupBy) {
    const pid = String(row?.parentId || row?.parent_id || '');
    if (groupBy === 'parent') return pid;

    const stripKnownDomainPrefix = (value) => {
        const norm = String(value).replace(/\\/g, '/');
        const m = norm.match(/^([A-Za-z][A-Za-z0-9_-]+):(.+)$/);
        if (!m) return norm;
        const prefix = m[1];
        const pidPrefixMatch = pid.match(/^([A-Za-z][A-Za-z0-9_-]+):(?!:)/);
        const isKnownDomain =
            prefix === 'lean' ||
            prefix === 'jsts' ||
            prefix === 'any' ||
            (row?.domain && prefix === row.domain) ||
            (pidPrefixMatch && prefix === pidPrefixMatch[1]);
        return isKnownDomain ? m[2] : norm;
    };

    if (row?.splitGroup || row?.split_group) {
        return stripKnownDomainPrefix(row.splitGroup || row.split_group);
    }
    if (row?.relPath || row?.rel_path) {
        return String(row.relPath || row.rel_path).replace(/\\/g, '/');
    }
    const sepIdx = pid.indexOf('::');
    const filePart = (sepIdx > 0 ? pid.slice(0, sepIdx) : pid).replace(/\\/g, '/');
    return filePart.replace(/^[A-Za-z][A-Za-z0-9_-]+:/, '');
}

/**
 * Assign rows deterministically to `train`, `val`, and `test`.
 * Defaults to `groupBy: 'file'` so sibling theorems/functions sharing file context
 * never leak held-out answers inside training prompts.
 *
 * @param {object[]} rows
 * @param {{ valRatio?: number, testRatio?: number, seed?: string, groupBy?: 'file'|'parent' }} [options]
 * @returns {{ train: object[], val: object[], test: object[] }}
 */
export function splitByParentGroup(rows, {
    valRatio = 0.1,
    testRatio = 0.1,
    seed = 'riemann-8k-v1',
    groupBy = 'file',
} = {}) {
    if (
        !Number.isFinite(valRatio) ||
        !Number.isFinite(testRatio) ||
        valRatio < 0 ||
        testRatio < 0 ||
        valRatio + testRatio >= 1
    ) {
        throw new RangeError('splitByParentGroup requires finite valRatio >= 0, testRatio >= 0, and valRatio + testRatio < 1');
    }

    const bucketByGroup = new Map();
    const train = [];
    const val = [];
    const test = [];

    for (const row of rows || []) {
        const parentId = row?.parentId || row?.parent_id;
        if (!parentId || typeof parentId !== 'string') {
            throw new Error('splitByParentGroup requires every row to have a non-empty parentId/parent_id');
        }
        const groupKey = extractSplitGroupKey(row, groupBy);
        let bucket = bucketByGroup.get(groupKey);
        if (!bucket) {
            const u = hashToUnitFloat(`${seed}::${groupKey}`);
            if (u < testRatio) bucket = 'test';
            else if (u < testRatio + valRatio) bucket = 'val';
            else bucket = 'train';
            bucketByGroup.set(groupKey, bucket);
        }
        if (bucket === 'test') test.push(row);
        else if (bucket === 'val') val.push(row);
        else train.push(row);
    }

    return { train, val, test };
}

/**
 * Assert zero overlap of `parentId` (and source file group when `groupBy: 'file'`)
 * across `train`, `val`, and `test` splits.
 *
 * @param {{ train?: object[], val?: object[], test?: object[] }} splits
 * @param {{ groupBy?: 'file'|'parent' }} [options]
 * @returns {{ ok: true, counts: { train: number, val: number, test: number }, uniqueParents: { train: number, val: number, test: number } }}
 */
export function assertZeroParentLeakage({ train = [], val = [], test = [] } = {}, { groupBy = 'file' } = {}) {
    const collect = (arr, fn) => {
        const s = new Set();
        for (const r of arr) {
            const val = fn(r);
            if (!val) throw new Error('assertZeroParentLeakage encountered row without parentId/parent_id');
            s.add(val);
        }
        return s;
    };

    const getParent = (r) => r?.parentId || r?.parent_id;
    const pTrain = collect(train, getParent);
    const pVal = collect(val, getParent);
    const pTest = collect(test, getParent);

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

    if (groupBy === 'file') {
        const gTrain = collect(train, (r) => extractSplitGroupKey(r, 'file'));
        const gVal = collect(val, (r) => extractSplitGroupKey(r, 'file'));
        const gTest = collect(test, (r) => extractSplitGroupKey(r, 'file'));
        const leakedFiles = [];
        for (const g of gTrain) {
            if (gVal.has(g) || gTest.has(g)) leakedFiles.push(g);
        }
        for (const g of gVal) {
            if (gTest.has(g) && !leakedFiles.includes(g)) leakedFiles.push(g);
        }
        if (leakedFiles.length > 0) {
            throw new Error(`File-context leakage detected across splits (${leakedFiles.length}): ${leakedFiles.slice(0, 5).join(', ')}`);
        }
    }

    return {
        ok: true,
        counts: { train: train.length, val: val.length, test: test.length },
        uniqueParents: { train: pTrain.size, val: pVal.size, test: pTest.size },
    };
}

function containsSecretPattern(text) {
    SECRET_SCRUB_RE.lastIndex = 0;
    const matched = SECRET_SCRUB_RE.test(String(text ?? ''));
    SECRET_SCRUB_RE.lastIndex = 0;
    return matched;
}

function scrubSecretsOnly(text) {
    return String(text ?? '').replace(SECRET_SCRUB_RE, '[REDACTED_SECRET]');
}

/**
 * Format a verified demonstration into a ChatML SFT row.
 * - Defaults to `preserveThinking: false` to avoid synthetic-CoT collapse (Memory #1160).
 * - Rejects secrets inside metadata/identifier fields.
 * - Downgrades `verification_status` to `NEEDS_REVERIFICATION` if portable normalization alters the answer.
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

    for (const metaVal of [exercise.exerciseId, exercise.parentId, exercise.relPath, project, teacherModel]) {
        if (containsSecretPattern(metaVal)) {
            throw new Error('Refusing to emit ChatML row containing sensitive credential pattern in metadata.');
        }
    }

    const sanitize = (s) => (isLocal ? scrubSecretsOnly(s) : normalizePortableSftText(scrubSecretsOnly(s), project));

    const systemPrompt = exercise.domain === 'lean'
        ? 'You are a Lean 4 theorem prover. Return only the requested proof or JSON completion using the supplied context. Do not change the statement, add imports, or use sorry, admit, axioms, or native_decide.'
        : 'You are a Principal JS/TS Engineer. Implement the requested function body or JSON completion without altering the signature or adding placeholders.';

    const rawAnswer = answer !== undefined ? String(answer) : String(exercise.referenceAnswer ?? exercise.referenceSolution ?? '');
    const sanitizedAnswer = sanitize(rawAnswer);
    const answerMutatedBySanitize = sanitizedAnswer !== rawAnswer;
    const verificationStatus = verification?.ok
        ? (answerMutatedBySanitize ? 'NEEDS_REVERIFICATION' : 'VERIFIED')
        : 'UNVERIFIED';

    const assistantContent = preserveThinking && reasoning
        ? `<think>\n${sanitize(reasoning)}\n</think>\n${sanitizedAnswer}`
        : sanitizedAnswer;

    const idHash = crypto
        .createHash('sha256')
        .update(`${exercise.exerciseId}::${sanitizedAnswer}`)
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
        verification_status: verificationStatus,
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
 * Write verified dataset rows atomically to JSONL with a fail-closed privacy gate.
 * - Rejects unknown `privacyScope` values.
 * - Derives `'local'` scope if any row has `privacy_scope === 'local'` or `domain === 'lean'`.
 * - Rejects symlinks and resolved `/public/` paths for local/proprietary splits.
 * - Refuses empty writes unless `allowEmpty: true`.
 *
 * @param {string} outPath
 * @param {object[]} rows
 * @param {{ privacyScope?: 'local'|'portable', allowEmpty?: boolean }} [options]
 * @returns {{ written: number, outPath: string, mode: number, privacyScope: 'local'|'portable' }}
 */
export function writeVerifiedDatasetJsonl(outPath, rows, {
    privacyScope = 'local',
    allowEmpty = false,
} = {}) {
    if (privacyScope !== 'local' && privacyScope !== 'portable') {
        throw new Error(`Invalid privacyScope "${privacyScope}". Expected "local" or "portable".`);
    }
    const list = Array.isArray(rows) ? rows : [];
    if (list.length === 0 && !allowEmpty) {
        throw new Error('Refusing to write empty dataset JSONL (pass allowEmpty: true to override).');
    }

    const rowHasLocal = list.some((r) => r?.privacy_scope === 'local' || r?.domain === 'lean');
    if (privacyScope === 'portable' && rowHasLocal) {
        throw new Error('Refusing to write local/Lean rows with privacyScope "portable".');
    }
    const effectiveScope = rowHasLocal ? 'local' : privacyScope;

    const resolved = path.resolve(outPath);
    const parentDir = path.dirname(resolved);
    const base = path.basename(resolved);

    // Reject existing (including dangling) symlink destinations.
    if (fs.lstatSync(resolved, { throwIfNoEntry: false })?.isSymbolicLink()) {
        throw new Error(`Refusing to overwrite symlink destination: ${resolved}`);
    }

    const nearestAncestor = findNearestExistingAncestor(parentDir);
    const realAncestor = fs.realpathSync(nearestAncestor);
    const realParentCandidate = path.resolve(realAncestor, path.relative(nearestAncestor, parentDir));
    const normalizedReal = path.join(realParentCandidate, base).replace(/\\/g, '/');
    const normalizedLex = resolved.replace(/\\/g, '/');

    if (effectiveScope === 'local') {
        if (/\/public\//i.test(normalizedLex) || /\/public\//i.test(normalizedReal)) {
            throw new Error(`Refusing to write local/proprietary dataset inside public directory: ${resolved}`);
        }
        if (!base.endsWith('_local.jsonl')) {
            throw new Error(`Local/proprietary dataset filename must end with _local.jsonl: ${base}`);
        }
    }

    fs.mkdirSync(parentDir, { recursive: true });
    const body = list.map((r) => JSON.stringify(r)).join('\n') + (list.length > 0 ? '\n' : '');
    const mode = effectiveScope === 'local' ? 0o600 : 0o644;
    const tmpPath = path.join(parentDir, `.${base}.${crypto.randomBytes(6).toString('hex')}.tmp`);
    try {
        fs.writeFileSync(tmpPath, body, { encoding: 'utf8', mode });
        fs.chmodSync(tmpPath, mode);
        fs.renameSync(tmpPath, resolved);
    } finally {
        try {
            if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
        } catch {
            // best-effort temp cleanup
        }
    }
    return { written: list.length, outPath: resolved, mode, privacyScope: effectiveScope };
}
