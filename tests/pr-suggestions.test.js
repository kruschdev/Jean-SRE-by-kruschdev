import assert from 'node:assert/strict';
import test from 'node:test';

import { planReview } from '../src/pr-review-evidence.js';
import {
    findContainingHunkRange,
    formatSuggestionFence,
    validateSuggestionCandidate,
    buildInlineReviewComments,
    generateFixSuggestions,
} from '../src/pr-suggestions.js';

const unquote = (token) => (token.startsWith('b/') ? token.slice(2) : token);
const SECRET_RE = /(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})/;

const multiHunkDiff = [
    'diff --git a/src/math.js b/src/math.js',
    '--- a/src/math.js',
    '+++ b/src/math.js',
    '@@ -1,4 +1,5 @@',
    ' export function safeDivide(a, b) {',
    '+    const ratio = a / b;',
    '     return ratio;',
    ' }',
    ' ',
    '@@ -20,3 +21,4 @@',
    ' export function clamp(v, min, max) {',
    '+    if (min > max) return v;',
    '     return Math.min(max, Math.max(min, v));',
    ' }',
].join('\n');

test('findContainingHunkRange accepts single-hunk spans and rejects outside or bridging spans', () => {
    const plan = planReview(multiHunkDiff, unquote, 4);
    const filePlan = plan.files[0];

    assert.deepEqual(findContainingHunkRange(filePlan, 2, 3), { start: 1, end: 5 });
    assert.deepEqual(findContainingHunkRange(filePlan, 21, 23), { start: 21, end: 24 });
    assert.equal(findContainingHunkRange(filePlan, 10, 12), null);
    assert.equal(findContainingHunkRange(filePlan, 3, 22), null);
});

test('formatSuggestionFence uses a longer backtick fence when replacement contains triple backticks', () => {
    const simple = formatSuggestionFence('return x ?? 0;');
    assert.ok(simple.startsWith('```suggestion\n'));
    assert.ok(simple.endsWith('\n```'));

    const withBackticks = formatSuggestionFence('const md = "```js\\ncode\\n```";');
    assert.ok(withBackticks.startsWith('````suggestion\n'));
    assert.ok(withBackticks.endsWith('\n````'));
});

test('validateSuggestionCandidate enforces hunk bounds, span limits, no-op check, and leak guards', () => {
    const plan = planReview(multiHunkDiff, unquote, 4);
    const filePlan = plan.files[0];
    const sourceLines = Array.from({ length: 30 }, (_, i) => `line ${i + 1}`);
    sourceLines[1] = '    const ratio = a / b;';
    const finding = { severity: 'WARNING', file: 'src/math.js', line: 2, rule: 'DIV-ZERO' };

    const valid = validateSuggestionCandidate({
        finding,
        suggestion: {
            canSuggest: true,
            startLine: 2,
            endLine: 2,
            replacement: '    if (b === 0) return 0;\n    const ratio = a / b;\n',
            explanation: 'Guard against division by zero.',
        },
        filePlan,
        sourceLines,
        secretRe: SECRET_RE,
    });
    assert.equal(valid.valid, true);
    assert.equal(valid.replacement, '    if (b === 0) return 0;\n    const ratio = a / b;');

    // Out-of-hunk (extends past hunk end 5 while anchor line 2 stays within +-2)
    const outside = validateSuggestionCandidate({
        finding,
        suggestion: { canSuggest: true, startLine: 4, endLine: 6, replacement: 'x', explanation: 'Outside hunk' },
        filePlan,
        sourceLines,
        secretRe: SECRET_RE,
    });
    assert.equal(outside.valid, false);
    assert.equal(outside.reason, 'outside_hunk');

    // >15 lines
    const tooLong = validateSuggestionCandidate({
        finding: { ...finding, line: 2 },
        suggestion: { canSuggest: true, startLine: 1, endLine: 17, replacement: 'x', explanation: 'Too long' },
        filePlan,
        sourceLines,
        secretRe: SECRET_RE,
    });
    assert.equal(tooLong.valid, false);
    assert.equal(tooLong.reason, 'invalid_line_bounds');

    // No-op
    const noop = validateSuggestionCandidate({
        finding,
        suggestion: { canSuggest: true, startLine: 2, endLine: 2, replacement: '    const ratio = a / b;', explanation: 'No change' },
        filePlan,
        sourceLines,
        secretRe: SECRET_RE,
    });
    assert.equal(noop.valid, false);
    assert.equal(noop.reason, 'noop_replacement');

    // Secret / private IP leak
    const secretLeak = validateSuggestionCandidate({
        finding,
        suggestion: {
            canSuggest: true,
            startLine: 2,
            endLine: 2,
            replacement: `    const tok = "ghp_${'A'.repeat(25)}";`,
            explanation: 'Bad secret',
        },
        filePlan,
        sourceLines,
        secretRe: SECRET_RE,
    });
    assert.equal(secretLeak.valid, false);
    assert.equal(secretLeak.reason, 'sensitive_content_rejected');

    const lanLeak = validateSuggestionCandidate({
        finding,
        suggestion: {
            canSuggest: true,
            startLine: 2,
            endLine: 2,
            replacement: '    const url = "http://192.168.1.50:18080";',
            explanation: 'Bad LAN IP',
        },
        filePlan,
        sourceLines,
        secretRe: SECRET_RE,
    });
    assert.equal(lanLeak.valid, false);
    assert.equal(lanLeak.reason, 'sensitive_content_rejected');
});

test('buildInlineReviewComments formats single/multi-line comments and deduplicates overlaps', () => {
    const comments = buildInlineReviewComments([
        {
            file: 'src/a.js',
            severity: 'WARNING',
            rule: 'R1',
            valid: true,
            startLine: 10,
            endLine: 10,
            replacement: 'const x = 1;',
            fixHint: 'Single line fix',
        },
        {
            file: 'src/a.js',
            severity: 'CRITICAL',
            rule: 'R2',
            valid: true,
            startLine: 10,
            endLine: 12,
            replacement: 'const x = 2;',
            fixHint: 'Overlapping should be dropped',
        },
        {
            file: 'src/a.js',
            severity: 'CRITICAL',
            rule: 'R3',
            valid: true,
            startLine: 20,
            endLine: 22,
            replacement: 'if (ok) {\n  run();\n}',
            fixHint: 'Multi-line fix',
        },
    ]);

    assert.equal(comments.length, 2);
    assert.equal(comments[0].line, 10);
    assert.equal(comments[0].start_line, undefined);
    assert.equal(comments[0].side, 'RIGHT');
    assert.equal(comments[1].start_line, 20);
    assert.equal(comments[1].start_side, 'RIGHT');
    assert.equal(comments[1].line, 22);
    assert.match(comments[1].body, /```suggestion\nif \(ok\) \{\n {2}run\(\);\n\}\n```/);
});

test('generateFixSuggestions respects budget, skips protected/static rules, retains hints, and survives model failure', async () => {
    const diff = [
        'diff --git a/src/a.js b/src/a.js',
        '--- a/src/a.js',
        '+++ b/src/a.js',
        '@@ -1,3 +1,5 @@',
        ' export function a(x) {',
        '+  return x.trim();',
        '+  return x.length;',
        ' }',
        'diff --git a/SHA256SUMS b/SHA256SUMS',
        '--- a/SHA256SUMS',
        '+++ b/SHA256SUMS',
        '@@ -1 +1 @@',
        '-abc',
        '+def',
    ].join('\n');
    const plan = planReview(diff, unquote, 4);
    const lines = ['export function a(x) {', '  return x.trim();', '  return x.length;', '}'];
    let calls = 0;

    const out = await generateFixSuggestions({
        findings: [
            { severity: 'CRITICAL', file: 'SHA256SUMS', line: 1, rule: 'SEALED-BASELINE-IMMUTABILITY', description: 'Protected' },
            { severity: 'CRITICAL', file: 'src/a.js', line: 2, rule: 'SECRET-LEAK-GUARD', description: 'Static' },
            { severity: 'WARNING', file: 'src/a.js', line: 2, rule: 'NULL-DEREF', description: 'x may be null' },
            { severity: 'WARNING', file: 'src/a.js', line: 3, rule: 'DEAD-CODE', description: 'unreachable' },
        ],
        plan,
        getSourceLines: (f) => (f === 'src/a.js' ? lines : null),
        protectedMatchers: [/^SHA256SUMS$/],
        model: 'qwen4',
        apiUrl: 'http://127.0.0.1:18080/v1/chat/completions',
        secretRe: SECRET_RE,
        maxSuggestions: 1,
        chatJsonFn: async (system, prompt, config) => {
            assert.equal(typeof system, 'string');
            assert.equal(typeof prompt, 'string');
            assert.equal(config.provider, 'ollama');
            assert.equal(config.maxTokens, 4096);
            assert.equal(config.timeout, 60_000);
            calls++;
            return {
                canSuggest: false,
                startLine: 2,
                endLine: 2,
                replacement: '',
                explanation: 'Check callers before guarding x.',
            };
        },
    });

    assert.equal(calls, 1);
    assert.equal(out.inlineComments.length, 0);
    assert.equal(out.suggestions.length, 1);
    assert.equal(out.suggestions[0].valid, false);
    assert.equal(out.suggestions[0].fixHint, 'Check callers before guarding x.');

    // Model throws -> returns empty cleanly
    const failed = await generateFixSuggestions({
        findings: [{ severity: 'WARNING', file: 'src/a.js', line: 2, rule: 'NULL-DEREF', description: 'x may be null' }],
        plan,
        getSourceLines: () => lines,
        protectedMatchers: [],
        model: 'qwen4',
        apiUrl: 'http://127.0.0.1:18080/v1/chat/completions',
        secretRe: SECRET_RE,
        log: () => {},
        chatJsonFn: async () => {
            throw new Error('Model offline');
        },
    });
    assert.deepEqual(failed, { suggestions: [], inlineComments: [] });
});
