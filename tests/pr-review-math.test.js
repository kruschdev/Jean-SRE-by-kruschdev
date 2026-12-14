import assert from 'node:assert/strict';
import test from 'node:test';
import { auditPullRequestWithChairs, formatReviewMarkdown } from '../src/pr-reviewer.js';

// The referee deliberately confirms everything. The final review must still
// distinguish an impossible claim from another finding on the same PR.
async function review(lines, claims, source = lines.join('\n')) {
    const file = 'src/intervals.ts';
    const diffText = ['diff --git a/' + file + ' b/' + file, '--- a/' + file, '+++ b/' + file,
        '@@ -0,0 +1,' + lines.length + ' @@', ...lines.map(line => '+' + line), ''].join('\n');
    const findings = claims.map(([line, description]) => ({
        file, line, severity: 'WARNING', description, trigger: 'An interval shorter than the overlap.',
    }));
    return auditPullRequestWithChairs({
        pr: { number: 1, title: 'Test' }, diffText, readSource: async () => source, refereeMode: 'chat',
        chatJsonFn: async (system, input) => {
            if (!system.startsWith('Independently')) return { findings };
            const claim = findings.find(item => input.includes(JSON.stringify(item.description)));
            return { ...claim, verdict: 'confirmed', quote: lines[claim.line - 1],
                failurePath: claim.description, counterevidence: 'Guard checked', reason: 'Confirmed' };
        },
    });
}

const guarded = [
    'while (start < end - 1e-4) {',
    '  let next = Math.min(end, start + stock);',
    '  if (end - next > 1e-4 && end - next < overlap * 1.25) {',
    '    next = Math.min(end, (start + end + overlap) * 0.5);',
    '  }',
    '  start = next - overlap;',
    '}',
];
const inversion = 'The midpoint can be below start, yielding a negative length.';

test('a positive bounded midpoint cannot invert a short span', async () => {
    const result = await review(guarded, [[4, inversion]]);
    assert.equal(result.verdict, 'COMMENT');
    assert.equal(result.findings[0].severity, 'ADVISORY');
    assert.match(result.findings[0].reason, /end - start/);
    assert.match(formatReviewMarkdown({ audit: result, headSha: '1234567' }), /Arithmetic check/);
});

test('negative overlap, changed signs, missing guards and other defects still reach the referee', async () => {
    for (const [index, replacement] of [
        [0, 'while (start !== end) {'], [1, '  start = end + 1;'],
        [2, '  if (end - next < overlap * 1.25) {'],
        [3, '    next = Math.min(end, (start + end - overlap) * 0.5);'],
    ]) {
        const lines = guarded.with(index, replacement);
        assert.equal((await review(lines, [[4, inversion]])).verdict, 'CHANGES_REQUESTED');
    }
    const result = await review(guarded, [[4, inversion], [4, 'The splice is shorter than the required lap.']]);
    assert.equal(result.verdict, 'CHANGES_REQUESTED');
    assert.deepEqual(result.findings.map(f => f.severity), ['ADVISORY', 'WARNING']);
});

test('a floor-based spacing defect remains blocking alongside an impossible lower-bound claim', async () => {
    const lines = ['const count = Math.max(1, Math.floor(run / spacing));'];
    const result = await review(lines, [[1, 'count can be negative.'], [1, 'Rounding down allows a gap above the limit.']]);
    assert.equal(result.verdict, 'CHANGES_REQUESTED');
    assert.deepEqual(result.findings.map(f => f.severity), ['ADVISORY', 'WARNING']);
    assert.equal((await review(['const count = Math.max(-1, n);'], [[1, 'count can be negative.']])).verdict,
        'CHANGES_REQUESTED');
});

test('a threshold continue cannot emit only the later of two paired records', async () => {
    const lines = ['for (const item of items) {', '  if (width < 2) continue;',
        '  out.push({', "    role: 'starter',", '  });', '  if (enabled) {',
        '    out.push({', "      role: 'vertical',", '    });', '  }', '}'];
    const claim = 'This guard skips the starter, so the vertical is emitted without a starter.';
    const result = await review(lines, [[2, claim], [2, 'Both records are silently dropped.']]);
    assert.deepEqual(result.findings.map(f => f.severity), ['ADVISORY', 'WARNING']);
    assert.equal((await review(lines.with(2, '  if (valid) out.push({'), [[2, claim]])).verdict, 'CHANGES_REQUESTED');
});

test('source mismatches still leave the review incomplete', async () => {
    assert.equal((await review(guarded, [[4, inversion]], 'stale')).verdict, 'INCOMPLETE');
});

test('positive length does not establish that a piece is at least one overlap long', async () => {
    const result = await review(guarded, [[4, 'The midpoint falls below start + overlap, producing a short piece.']]);
    assert.equal(result.verdict, 'CHANGES_REQUESTED');
});

test('a clamp inside another expression does not bound the result of the expression', async () => {
    const result = await review(['const count = Math.max(1, n) - Math.abs(offset);'], [[1, 'count can be negative.']]);
    assert.equal(result.verdict, 'CHANGES_REQUESTED');
});

test('a guard cannot refute independent records, unrelated names, or incomplete code', async () => {
    const claim = 'The vertical is emitted without a starter.';
    const lines = ['for (const item of items) {', '  if (width < 2) continue;',
        '  out.push({', "    role: 'starter',", '  });', '  out.pop();',
        '  out.push({', "    role: 'vertical',", '  });', '}'];
    for (const other of [lines, lines.with(5, '}'), lines.with(5, '  // Separate collection').with(6, '  other.push({')]) {
        assert.equal((await review(other, [[2, claim]])).verdict, 'CHANGES_REQUESTED');
    }
});

test('the same proof works with different identifiers and a division by two', async () => {
    const lines = guarded.map(row => row.replaceAll('start', 'left').replaceAll('next', 'cursor')
        .replaceAll('end', 'right').replaceAll('overlap', 'padding').replace('* 0.5', '/ 2'));
    const result = await review(lines, [[4, 'The midpoint is less than left, producing a negative-length segment.']]);
    assert.equal(result.verdict, 'COMMENT');
});

test('an upper bound can refute an oversized result without clearing an independent underflow', async () => {
    const result = await review(['const index = Math.min(8, position);'],
        [[1, 'index can exceed 8.'], [1, 'index can be negative.']]);
    assert.deepEqual(result.findings.map(f => f.severity), ['ADVISORY', 'WARNING']);
});

test('a multiline overlap decision does not invalidate the surrounding interval proof', async () => {
    const lines = [
        'while (curStart < zEnd - 1e-4) {',
        '  const stockM = stockForLap(lapM);',
        '  const staggerFirst =',
        '    curStart <= zStart + 1e-4 && Math.round(x / spacingM) % 2 === 1;',
        '  let curEnd = Math.min(zEnd, curStart + (staggerFirst ? stockM * 0.5 : stockM));',
        '  if (zEnd - curEnd > 1e-4 && zEnd - curEnd < lapM * 1.25) {',
        '    curEnd = Math.min(zEnd, (curStart + zEnd + lapM) * 0.5);',
        '  }',
        '  curStart = curEnd - lapM;',
        '}',
    ];
    const claim = 'curEnd can be below curStart when zEnd - curStart < lapM, yielding negative legAIn.';
    assert.equal((await review(lines, [[7, claim]])).verdict, 'COMMENT');
    const changed = lines.with(1, '  const stockM = (curStart = zEnd + 1);');
    assert.equal((await review(changed, [[7, claim]])).verdict, 'CHANGES_REQUESTED');
});

test('paired records can share a prefix and nested placement guards', async () => {
    const lines = ['for (const pos of positions) {', '  if (actualTailIn < 2.0) continue;',
        '  const top = pos + 1;', '  drafts.push({', "    role: 'wall-starter-dowel',", '  });',
        '  if (enabled) {', '    const offset = adjust', '      ? pos', '      : clamp(pos, 0, max);',
        '    drafts.push({', "      role: 'wall-vertical',", '    });', '  }', '}'];
    const result = await review(lines, [[2, 'The wall vertical is emitted with no starter dowel and loses its support.']]);
    assert.equal(result.verdict, 'COMMENT');
    assert.match(result.findings[0].reason, /skips both wall-starter-dowel and wall-vertical/);
});
