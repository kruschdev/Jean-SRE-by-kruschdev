import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
    stripLeanCommentsAndStrings,
    stripJsCommentsAndStrings,
    extractLeanExercisesFromSource,
    buildLeanRepairExercise,
    verifyLeanCandidate,
    extractJsTsExercisesFromSource,
    buildJsTsRepairExercise,
    verifyJsTsCandidate,
    deduplicateDemonstrations,
    splitByParentGroup,
    assertZeroParentLeakage,
    formatDemonstrationToChatMl,
    writeVerifiedDatasetJsonl,
} from '../src/verified-exercise-miner.js';
import {
    estimatePassAtK,
    evaluateProverAttempts,
    compareCheckpointsPaired,
} from '../src/eval-metrics.js';
import { assertNoPrivateLocalFilesInPublicDir } from '../scripts/build_public_sft_release.js';

const PROJECT_ROOT = path.resolve(import.meta.dirname, '..');
const HOMELAB_ROOT = path.resolve(PROJECT_ROOT, '..', '..');
const PASCAL_FORMAL_ROOT = path.join(HOMELAB_ROOT, 'projects/pascal-formal-kernel');
const UNITS_LEAN_PATH = path.join(PASCAL_FORMAL_ROOT, 'PascalCode/Units.lean');
const STRUCTURAL_LEAN_PATH = path.join(PASCAL_FORMAL_ROOT, 'PascalCode/IRC/StructuralSizing.lean');
const NODE22_BIN = fs.existsSync('/usr/bin/node') ? '/usr/bin/node' : process.execPath;

test('stripLeanCommentsAndStrings preserves length/newlines and blanks comments and strings', () => {
    const src = [
        '-- theorem fake_line : True := by sorry',
        '/- outer /- nested theorem fake_block : True := by sorry -/ still comment -/',
        'def msg : String := "theorem fake_str : True := by sorry"',
        'theorem real_thm : True := by',
        '  trivial',
    ].join('\n');

    const stripped = stripLeanCommentsAndStrings(src);
    assert.equal(stripped.length, src.length);
    assert.equal(stripped.split('\n').length, src.split('\n').length);
    assert.doesNotMatch(stripped, /fake_line|fake_block|fake_str|sorry/);
    assert.match(stripped, /^theorem real_thm : True := by$/m);
});

test('extractLeanExercisesFromSource mines synthetic Lean and real pascal-formal-kernel files', () => {
    const synth = [
        'namespace Demo.Inner',
        '-- ignore theorem commented_out : True := by trivial',
        'private theorem helper (a b : Nat) (h : a ≤ b) : a ≤ b + 1 := by',
        '  have h1 : b ≤ b + 1 := Nat.le_succ b',
        '  exact Nat.le_trans h h1',
        'end Demo.Inner',
    ].join('\n');

    const { parents, exercises } = extractLeanExercisesFromSource(synth, {
        relPath: 'Demo.lean',
        privacyScope: 'local',
    });
    assert.equal(parents.length, 1);
    assert.equal(parents[0].targetName, 'Demo.Inner.helper');
    assert.equal(parents[0].parentId, 'lean:Demo.lean::Demo.Inner.helper');

    const formats = exercises.map((e) => e.format).sort();
    assert.deepEqual(formats, ['plan', 'resume', 'whole']);
    for (const ex of exercises) {
        assert.equal(ex.parentId, parents[0].parentId);
    }

    const resumeEx = exercises.find((e) => e.format === 'resume');
    assert.equal(`${resumeEx.proofPrefix}${resumeEx.referenceSolution}`, exercises.find((e) => e.format === 'whole').referenceSolution);

    const unitsSrc = fs.readFileSync(UNITS_LEAN_PATH, 'utf8');
    const unitsRes = extractLeanExercisesFromSource(unitsSrc, { relPath: 'PascalCode/Units.lean' });
    assert.ok(unitsRes.parents.length >= 10);
    assert.ok(unitsRes.exercises.some((e) => e.targetName === 'PascalCode.Units.ceilDivNat_ge' && e.format === 'whole'));
    assert.ok(unitsRes.exercises.some((e) => e.targetName === 'PascalCode.Units.ceilDivNat_ge' && e.format === 'resume'));

    const structSrc = fs.readFileSync(STRUCTURAL_LEAN_PATH, 'utf8');
    const structRes = extractLeanExercisesFromSource(structSrc, { relPath: 'PascalCode/IRC/StructuralSizing.lean' });
    assert.ok(structRes.parents.length >= 5);
    assert.ok(structRes.exercises.every((e) => e.parentId.startsWith('lean:PascalCode/IRC/StructuralSizing.lean::PascalCode.IRC.Structural.')));
});

test('verifyLeanCandidate verifies Units.lean theorems live via lake env lean + #print axioms', () => {
    const unitsSrc = fs.readFileSync(UNITS_LEAN_PATH, 'utf8');
    const { exercises } = extractLeanExercisesFromSource(unitsSrc, { relPath: 'PascalCode/Units.lean' });
    const wholeEx = exercises.find((e) => e.localName === 'ceilDivNat_ge' && e.format === 'whole');
    const resumeEx = exercises.find((e) => e.localName === 'ceilDivNat_ge' && e.format === 'resume');
    assert.ok(wholeEx, 'expected whole exercise for ceilDivNat_ge');
    assert.ok(resumeEx, 'expected resume exercise for ceilDivNat_ge');

    // 1. Valid whole proof
    const wholeOk = verifyLeanCandidate(wholeEx, wholeEx.referenceSolution, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(wholeOk.ok, true, wholeOk.diagnostic || wholeOk.reason);
    assert.equal(wholeOk.verifier, 'lean4');
    assert.ok(wholeOk.axioms.every((a) => ['propext', 'Classical.choice', 'Quot.sound'].includes(a)));

    // 2. Valid resume completion
    const resumeOk = verifyLeanCandidate(resumeEx, resumeEx.referenceAnswer, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(resumeOk.ok, true, resumeOk.diagnostic || resumeOk.reason);

    // 3. Reject sorry
    const sorryRes = verifyLeanCandidate(wholeEx, 'by\n  sorry', { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(sorryRes.ok, false);
    assert.equal(sorryRes.reason, 'banned_token');

    // 4. Reject extra declaration injection
    const injectRes = verifyLeanCandidate(
        wholeEx,
        'by omega\ntheorem cheated : False := by sorry',
        { projectRoot: PASCAL_FORMAL_ROOT }
    );
    assert.equal(injectRes.ok, false);

    // 5. Invalid tactic produces diagnostic -> builds repair exercise
    const badProof = 'by\n  rfl';
    const badRes = verifyLeanCandidate(wholeEx, badProof, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(badRes.ok, false);
    assert.equal(badRes.reason, 'lean_error');
    assert.ok(badRes.diagnostic && badRes.diagnostic.length > 0);

    const repairEx = buildLeanRepairExercise(wholeEx, { faultyProof: badProof, diagnostic: badRes.diagnostic });
    assert.equal(repairEx.parentId, wholeEx.parentId);
    assert.equal(repairEx.format, 'repair');
    const repairOk = verifyLeanCandidate(repairEx, repairEx.referenceAnswer, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(repairOk.ok, true, repairOk.diagnostic || repairOk.reason);
});

test('JS/TS extractor and sandboxed verifier check syntax + unit tests without mutating source dir', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-jsts-fixture-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    fs.writeFileSync(path.join(tmpDir, 'package.json'), JSON.stringify({ name: 'fixture', type: 'module' }));
    const mathSrc = [
        'export function clampAndDouble(value, min, max) {',
        '  const lo = Math.min(min, max);',
        '  const hi = Math.max(min, max);',
        '  const clamped = Math.max(lo, Math.min(hi, value));',
        '  return clamped * 2;',
        '}',
        '',
        'export function formatLabel(name, count) {',
        '  const clean = String(name).trim();',
        '  const suffix = `(${count})`;',
        '  return `${clean} ${suffix}`;',
        '}',
    ].join('\n');
    const mathPath = path.join(tmpDir, 'math.js');
    fs.writeFileSync(mathPath, mathSrc);
    fs.writeFileSync(
        path.join(tmpDir, 'math.test.js'),
        [
            "import assert from 'node:assert/strict';",
            "import test from 'node:test';",
            "import { clampAndDouble, formatLabel } from './math.js';",
            "test('clampAndDouble', () => {",
            '  assert.equal(clampAndDouble(5, 0, 10), 10);',
            '  assert.equal(clampAndDouble(-2, 0, 10), 0);',
            '  assert.equal(clampAndDouble(20, 10, 0), 20);',
            '});',
            "test('formatLabel', () => {",
            "  assert.equal(formatLabel('  stud  ', 11), 'stud (11)');",
            '});',
        ].join('\n')
    );

    const stripped = stripJsCommentsAndStrings(mathSrc);
    assert.equal(stripped.length, mathSrc.length);

    const { parents, exercises } = extractJsTsExercisesFromSource(mathSrc, {
        relPath: 'math.js',
        privacyScope: 'portable',
    });
    assert.equal(parents.length, 2);
    const wholeEx = exercises.find((e) => e.localName === 'clampAndDouble' && e.format === 'whole');
    const resumeEx = exercises.find((e) => e.localName === 'clampAndDouble' && e.format === 'resume');
    const planEx = exercises.find((e) => e.localName === 'clampAndDouble' && e.format === 'plan');
    assert.ok(wholeEx && resumeEx && planEx);
    assert.equal(`${resumeEx.bodyPrefix}${resumeEx.referenceSolution}`, wholeEx.referenceSolution);

    const testCommand = { bin: NODE22_BIN, args: ['--test', 'math.test.js'] };

    // Valid whole & resume
    const okWhole = verifyJsTsCandidate(wholeEx, wholeEx.referenceSolution, { verifyDir: tmpDir, relPath: 'math.js', testCommand });
    assert.equal(okWhole.ok, true, okWhole.diagnostic || okWhole.reason);
    assert.equal(okWhole.verifier, 'jsts+test');

    const okResume = verifyJsTsCandidate(resumeEx, resumeEx.referenceAnswer, { verifyDir: tmpDir, relPath: 'math.js', testCommand });
    assert.equal(okResume.ok, true, okResume.diagnostic || okResume.reason);

    // Syntax error
    const badSyntax = verifyJsTsCandidate(wholeEx, '\n  return (((;\n', { verifyDir: tmpDir, relPath: 'math.js', testCommand });
    assert.equal(badSyntax.ok, false);
    assert.equal(badSyntax.reason, 'syntax_error');

    // Logic bug fails tests & builds repair exercise
    const badLogic = '\n  return value * 3;\n';
    const failTest = verifyJsTsCandidate(wholeEx, badLogic, { verifyDir: tmpDir, relPath: 'math.js', testCommand });
    assert.equal(failTest.ok, false);
    assert.equal(failTest.reason, 'test_failure');

    const repairEx = buildJsTsRepairExercise(wholeEx, { faultyBody: badLogic, diagnostic: failTest.diagnostic });
    assert.equal(repairEx.parentId, wholeEx.parentId);
    const okRepair = verifyJsTsCandidate(repairEx, repairEx.referenceAnswer, { verifyDir: tmpDir, relPath: 'math.js', testCommand });
    assert.equal(okRepair.ok, true, okRepair.diagnostic || okRepair.reason);

    // Original source file untouched
    assert.equal(fs.readFileSync(mathPath, 'utf8'), mathSrc);

    // Smoke-extract from a real lib/ file
    const libSample = fs.readFileSync(path.join(HOMELAB_ROOT, 'lib/idempotency.js'), 'utf8');
    const libRes = extractJsTsExercisesFromSource(libSample, { relPath: 'idempotency.js' });
    assert.ok(libRes.parents.length >= 1);
});

test('deduplicateDemonstrations keeps distinct solutions and drops whitespace duplicates', () => {
    const res = deduplicateDemonstrations([
        { exerciseId: 'ex1', solution: 'by\n  omega\n' },
        { exerciseId: 'ex1', solution: 'by   \n  omega  \n\n' },
        { exerciseId: 'ex1', solution: 'by\n  decide' },
        { exerciseId: 'ex2', solution: 'by rfl' },
    ]);
    assert.equal(res.unique.length, 3);
    assert.equal(res.droppedDuplicates, 1);
    assert.equal(res.multiSolutionExerciseCount, 1);
});

test('splitByParentGroup and assertZeroParentLeakage enforce zero parent overlap across splits', () => {
    const rows = [];
    for (let i = 0; i < 40; i++) {
        const parentId = `lean:Mod.lean::thm_${i}`;
        rows.push({ parentId, id: `${parentId}#whole` });
        rows.push({ parentId, id: `${parentId}#plan` });
        rows.push({ parentId, id: `${parentId}#resume` });
    }

    const splits = splitByParentGroup(rows, { valRatio: 0.15, testRatio: 0.15, seed: 'test-seed' });
    const check = assertZeroParentLeakage(splits);
    assert.equal(check.ok, true);
    assert.equal(check.counts.train + check.counts.val + check.counts.test, rows.length);
    assert.equal(check.uniqueParents.train + check.uniqueParents.val + check.uniqueParents.test, 40);

    // Inject leakage and assert throw
    const leaked = {
        train: [...splits.train],
        val: [...splits.val, splits.train[0]],
        test: [...splits.test],
    };
    assert.throws(() => assertZeroParentLeakage(leaked), /Parent leakage detected/i);
});

test('privacy guards block proprietary/local datasets from public dir and enforce 0o600 *_local.jsonl', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-privacy-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    const row = formatDemonstrationToChatMl(
        {
            exerciseId: 'lean:Units.lean::t#whole',
            parentId: 'lean:Units.lean::t',
            domain: 'lean',
            format: 'whole',
            privacyScope: 'local',
            promptPayload: '```lean\ntheorem t : True := ?PROOF\n```',
            referenceAnswer: 'by trivial',
        },
        { ok: true, verifier: 'lean4', axioms: [] },
        { preserveThinking: false }
    );
    assert.doesNotMatch(row.messages[2].content, /<think>/);

    assert.throws(
        () => writeVerifiedDatasetJsonl(path.join(tmpDir, 'public', 'pascal_local.jsonl'), [row], { privacyScope: 'local' }),
        /public directory/i
    );
    assert.throws(
        () => writeVerifiedDatasetJsonl(path.join(tmpDir, 'pascal_formal.jsonl'), [row], { privacyScope: 'local' }),
        /_local\.jsonl/i
    );

    const okPath = path.join(tmpDir, 'pascal_formal_local.jsonl');
    const written = writeVerifiedDatasetJsonl(okPath, [row], { privacyScope: 'local' });
    assert.equal(written.written, 1);
    const stat = fs.statSync(okPath);
    assert.equal(stat.mode & 0o777, 0o600);

    // Verify build_public_sft_release guard blocks pascal_formal*
    const pubDir = path.join(tmpDir, 'pubcheck');
    fs.mkdirSync(pubDir);
    fs.writeFileSync(path.join(pubDir, 'pascal_formal_sft.jsonl'), '{}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(pubDir), /forbidden in public release/i);
});

test('Riemann-8K Section 5.4 eval metrics accurately decompose budget vs skill gains', () => {
    assert.equal(estimatePassAtK(4, 0, 4), 0);
    assert.equal(estimatePassAtK(4, 4, 4), 1);
    assert.equal(estimatePassAtK(4, 1, 1), 0.25);

    // Empty edge case
    const empty = evaluateProverAttempts([]);
    assert.equal(empty.passAt1, 0);
    assert.equal(empty.conditionalPassRate, null);
    assert.equal(empty.avgTokensPerPass, null);

    // Budget-calibration-dominant scenario (miniF2F-style)
    const baseBudget = [
        { problemId: 'p1', drawIndex: 0, category: 'alg', submitted: false, accepted: false, outputTokens: 32768 },
        { problemId: 'p2', drawIndex: 0, category: 'alg', submitted: false, accepted: false, outputTokens: 32768 },
        { problemId: 'p3', drawIndex: 0, category: 'alg', submitted: false, accepted: false, outputTokens: 32768 },
        { problemId: 'p4', drawIndex: 0, category: 'geo', submitted: true, accepted: true, outputTokens: 4000 },
    ];
    const tunedBudget = [
        { problemId: 'p1', drawIndex: 0, category: 'alg', submitted: true, accepted: true, outputTokens: 12000 },
        { problemId: 'p2', drawIndex: 0, category: 'alg', submitted: true, accepted: true, outputTokens: 10000 },
        { problemId: 'p3', drawIndex: 0, category: 'alg', submitted: true, accepted: true, outputTokens: 11000 },
        { problemId: 'p4', drawIndex: 0, category: 'geo', submitted: true, accepted: true, outputTokens: 3000 },
    ];
    const cmpBudget = compareCheckpointsPaired(baseBudget, tunedBudget, { k: 1, tokenBudget: 32768 });
    assert.equal(cmpBudget.diagnosis, 'BUDGET_CALIBRATION_DOMINANT');
    assert.equal(cmpBudget.fromSubmissionGain, 3);
    assert.equal(cmpBudget.fromConditionalQualityGain, 0);
    assert.equal(cmpBudget.fromNewlySolvedProblems, 3);
    assert.equal(cmpBudget.newlySolvedGainShare, 1);
    assert.ok(cmpBudget.tokenDeltaPct < 0);

    // Skill-dominant scenario (ProofNet-style)
    const baseSkill = [
        { problemId: 'q1', drawIndex: 0, submitted: true, accepted: false, outputTokens: 8000 },
        { problemId: 'q2', drawIndex: 0, submitted: true, accepted: false, outputTokens: 8000 },
        { problemId: 'q3', drawIndex: 0, submitted: true, accepted: true, outputTokens: 6000 },
    ];
    const tunedSkill = [
        { problemId: 'q1', drawIndex: 0, submitted: true, accepted: true, outputTokens: 7000 },
        { problemId: 'q2', drawIndex: 0, submitted: true, accepted: true, outputTokens: 7000 },
        { problemId: 'q3', drawIndex: 0, submitted: true, accepted: true, outputTokens: 5000 },
    ];
    const cmpSkill = compareCheckpointsPaired(baseSkill, tunedSkill, { k: 1 });
    assert.equal(cmpSkill.diagnosis, 'SKILL_DOMINANT');
    assert.equal(cmpSkill.fromConditionalQualityGain, 2);
    assert.equal(cmpSkill.baseBothAcc, 1 / 3);
    assert.equal(cmpSkill.tunedBothAcc, 1);

    // Regression case
    const cmpReg = compareCheckpointsPaired(tunedSkill, baseSkill, { k: 1 });
    assert.equal(cmpReg.diagnosis, 'REGRESSION');
    assert.equal(cmpReg.netAcceptedDelta, -2);
});
