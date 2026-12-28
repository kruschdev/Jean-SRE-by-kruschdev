import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
    stripLeanCommentsAndStrings,
    stripJsCommentsAndStrings,
    extractLeanExercisesFromSource,
    buildLeanRepairExercise,
    buildCompactLeanPromptContext,
    buildCompactJsPromptContext,
    verifyLeanCandidate,
    extractJsTsExercisesFromSource,
    buildJsTsRepairExercise,
    verifyJsTsCandidate,
    canonicalizeSolution,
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
import { runEvalCli } from '../scripts/eval_checkpoint_riemann.js';

const PROJECT_ROOT = path.resolve(import.meta.dirname, '..');
const HOMELAB_ROOT = path.resolve(PROJECT_ROOT, '..', '..');
const PASCAL_FORMAL_ROOT = path.join(HOMELAB_ROOT, 'projects/pascal-formal-kernel');
const UNITS_LEAN_PATH = path.join(PASCAL_FORMAL_ROOT, 'PascalCode/Units.lean');
const STRUCTURAL_LEAN_PATH = path.join(PASCAL_FORMAL_ROOT, 'PascalCode/IRC/StructuralSizing.lean');
const NODE22_BIN = fs.existsSync('/usr/bin/node') ? '/usr/bin/node' : process.execPath;

test('stripLeanCommentsAndStrings preserves length/newlines and handles char literals and nested comments', () => {
    const src = [
        '-- theorem fake_line : True := by sorry',
        '/- outer /- nested theorem fake_block : True := by sorry -/ still comment -/',
        'def dq : Char := \'"\'',
        'def msg : String := "theorem fake_str : True := by sorry"',
        'theorem real_thm (h\' : True) : True := by',
        '  exact h\'',
    ].join('\n');

    const stripped = stripLeanCommentsAndStrings(src);
    assert.equal(stripped.length, src.length);
    assert.equal(stripped.split('\n').length, src.split('\n').length);
    assert.doesNotMatch(stripped, /fake_line|fake_block|fake_str|sorry/);
    assert.match(stripped, /^theorem real_thm \(h' : True\) : True := by$/m);
});

test('Lean extractor handles primes, qualified names, dotted namespaces, let-bindings, doc comments, and comment-only resume lines', () => {
    const synth = [
        'namespace A.B',
        'theorem foo : let x := 1; x = 1 := by',
        '  -- standalone comment',
        '  rfl',
        'theorem foo\' : True := by',
        '  /- multi-line',
        '/-- inner doc marker inside block comment -/',
        '  -/',
        '  trivial',
        'end B',
        'theorem Foo.baz : True := by',
        '  exact True.intro',
        'end A',
    ].join('\n');

    const { parents, exercises } = extractLeanExercisesFromSource(synth, { relPath: 'Demo.lean' });
    const names = parents.map((p) => p.targetName);
    assert.deepEqual(names, ['A.B.foo', "A.B.foo'", 'A.Foo.baz']);

    const fooWhole = exercises.find((e) => e.targetName === 'A.B.foo' && e.format === 'whole');
    assert.match(fooWhole.prefixBeforeProof, /let x := 1; x = 1 :=$/);
    assert.match(fooWhole.referenceSolution, /^by\n/);
    // Comment line + 1 tactic line => must not emit a comment-only resume exercise
    assert.equal(exercises.find((e) => e.targetName === 'A.B.foo' && e.format === 'resume'), undefined);

    const fooPrimeWhole = exercises.find((e) => e.targetName === "A.B.foo'" && e.format === 'whole');
    assert.match(fooPrimeWhole.referenceSolution, /trivial/);

    // Real pascal-formal-kernel extraction sanity
    const unitsSrc = fs.readFileSync(UNITS_LEAN_PATH, 'utf8');
    const unitsRes = extractLeanExercisesFromSource(unitsSrc, { relPath: 'PascalCode/Units.lean' });
    assert.ok(unitsRes.parents.length >= 10);
    assert.ok(unitsRes.exercises.some((e) => e.targetName === 'PascalCode.Units.ceilDivNat_ge' && e.format === 'whole'));

    // Multiline layout-delimited `let` theorem type & header block comment resume split
    const letSrc = [
        'theorem letThm (n : Nat) :',
        '  let x := n + 1',
        '  x = n + 1 := by',
        '  rfl',
        'theorem nestedAssign : let x := have k := 1; k; x = 1 := by rfl',
        'theorem haveUnicode (have₁ : Nat) : have₁ = have₁ := by rfl',
        'theorem haveSupp (have𝕜 : Nat) : have𝕜 = have𝕜 := by rfl',
        'theorem hdrComment : True := by /- comment',
        '  continues',
        '  -/',
        '  trivial',
    ].join('\n');
    const letRes = extractLeanExercisesFromSource(letSrc, { relPath: 'Let.lean' });
    assert.deepEqual(letRes.parents.map((p) => p.targetName), ['letThm', 'nestedAssign', 'haveUnicode', 'haveSupp', 'hdrComment']);
    assert.match(letRes.exercises.find((e) => e.targetName === 'letThm' && e.format === 'whole').referenceSolution, /^by\n  rfl$/);
    assert.equal(letRes.exercises.find((e) => e.targetName === 'nestedAssign' && e.format === 'whole').referenceSolution, 'by rfl');
    assert.equal(letRes.exercises.find((e) => e.targetName === 'haveUnicode' && e.format === 'whole').referenceSolution, 'by rfl');
    assert.equal(letRes.exercises.find((e) => e.targetName === 'haveSupp' && e.format === 'whole').referenceSolution, 'by rfl');
    assert.equal(letRes.exercises.find((e) => e.targetName === 'hdrComment' && e.format === 'resume'), undefined);

    const structSrc = fs.readFileSync(STRUCTURAL_LEAN_PATH, 'utf8');
    const structRes = extractLeanExercisesFromSource(structSrc, { relPath: 'PascalCode/IRC/StructuralSizing.lean' });
    assert.ok(structRes.parents.length >= 5);
    assert.ok(structRes.exercises.every((e) => e.parentId.startsWith('lean:PascalCode/IRC/StructuralSizing.lean::PascalCode.IRC.Structural.')));
});

test('verifyLeanCandidate verifies Units.lean via isolated elan run without mutating projectRoot and blocks native/injected commands', () => {
    const unitsSrc = fs.readFileSync(UNITS_LEAN_PATH, 'utf8');
    const { exercises } = extractLeanExercisesFromSource(unitsSrc, { relPath: 'PascalCode/Units.lean' });
    const wholeEx = exercises.find((e) => e.localName === 'ceilDivNat_ge' && e.format === 'whole');
    const resumeEx = exercises.find((e) => e.localName === 'ceilDivNat_ge' && e.format === 'resume');
    assert.ok(wholeEx && resumeEx);

    const manifestPath = path.join(PASCAL_FORMAL_ROOT, 'lake-manifest.json');
    const hadManifestBefore = fs.existsSync(manifestPath);

    // 1. Valid whole proof
    const wholeOk = verifyLeanCandidate(wholeEx, wholeEx.referenceSolution, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(wholeOk.ok, true, wholeOk.diagnostic || wholeOk.reason);
    assert.equal(wholeOk.verifier, 'lean4');
    assert.ok(wholeOk.axioms.every((a) => ['propext', 'Classical.choice', 'Quot.sound'].includes(a)));

    // 2. Valid resume completion
    const resumeOk = verifyLeanCandidate(resumeEx, resumeEx.referenceAnswer, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(resumeOk.ok, true, resumeOk.diagnostic || resumeOk.reason);

    // 3. Reject sorry, decide +native, builtin_initialize, macro_rules, @[inline] def, and injected commands
    assert.equal(verifyLeanCandidate(wholeEx, 'by\n  sorry', { projectRoot: PASCAL_FORMAL_ROOT }).reason, 'banned_token');
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by\n  decide +native\n#print axioms True.intro', { projectRoot: PASCAL_FORMAL_ROOT }).ok,
        false
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by trivial\nbuiltin_initialize do pure ()', { projectRoot: PASCAL_FORMAL_ROOT }).ok,
        false
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by trivial\nmacro_rules | `(tactic| trivial) => `(tactic| trivial)', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'extra_declaration'
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by trivial\n@[inline] def two : Nat := 2', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'extra_declaration'
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by trivial\n@[ inline ] def two : Nat := 2', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'extra_declaration'
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by trivial\n# print axioms A.t', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'extra_declaration'
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by omega\ndef evil := 3', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'extra_declaration'
    );
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by omega\n#print axioms True.intro', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'extra_declaration'
    );

    // 3b. Stub Lean binary check: wrong namespace report must fail, primed target + quoted warning must pass
    const stubDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-lean-stub-'));
    try {
        const wrongNsBin = path.join(stubDir, 'wrong-ns.sh');
        fs.writeFileSync(wrongNsBin, "#!/bin/sh\necho \"'B.t' does not depend on any axioms\"\n", { mode: 0o755 });
        assert.equal(
            verifyLeanCandidate(
                { ...wholeEx, targetName: 'A.t', localName: 't' },
                'by trivial',
                { projectRoot: PASCAL_FORMAL_ROOT, leanBin: wrongNsBin }
            ).ok,
            false
        );
        const primedBin = path.join(stubDir, 'primed.sh');
        fs.writeFileSync(primedBin, "#!/bin/sh\necho \"'A.t'' does not depend on any axioms\"\n", { mode: 0o755 });
        assert.equal(
            verifyLeanCandidate(
                { ...wholeEx, targetName: "A.t'", localName: "t'" },
                'by trivial',
                { projectRoot: PASCAL_FORMAL_ROOT, leanBin: primedBin }
            ).ok,
            true
        );
        const warnBin = path.join(stubDir, 'warn.sh');
        fs.writeFileSync(warnBin, "#!/bin/sh\nprintf \"verify.lean:1:10: warning: unused variable 'h'\\n'A.t' depends on axioms: [propext]\\n\"\n", { mode: 0o755 });
        const warnRes = verifyLeanCandidate(
            { ...wholeEx, targetName: 'A.t', localName: 't' },
            'by trivial',
            { projectRoot: PASCAL_FORMAL_ROOT, leanBin: warnBin }
        );
        assert.equal(warnRes.ok, true);
        assert.deepEqual(warnRes.axioms, ['propext']);

        // Legitimate Lean array literal `#[1, 2]` must NOT be rejected by command guard
        const arrRes = verifyLeanCandidate(
            { ...wholeEx, targetName: 'A.t', localName: 't' },
            'by\n  let a : Array Nat :=\n    #[1, 2]\n  trivial',
            { projectRoot: PASCAL_FORMAL_ROOT, leanBin: warnBin }
        );
        assert.equal(arrRes.ok, true);
    } finally {
        fs.rmSync(stubDir, { recursive: true, force: true });
    }

    // 4. Char literal '"' before banned token must not mask sorry/decide +native
    assert.equal(
        verifyLeanCandidate(wholeEx, 'by\n  let _ := \'"\'\n  decide +native', { projectRoot: PASCAL_FORMAL_ROOT }).reason,
        'banned_token'
    );

    // 5. Invalid tactic produces diagnostic -> builds repair exercise
    const badProof = 'by\n  rfl';
    const badRes = verifyLeanCandidate(wholeEx, badProof, { projectRoot: PASCAL_FORMAL_ROOT });
    assert.equal(badRes.ok, false);
    assert.equal(badRes.reason, 'lean_error');
    const repairEx = buildLeanRepairExercise(wholeEx, { faultyProof: badProof, diagnostic: badRes.diagnostic });
    assert.equal(verifyLeanCandidate(repairEx, repairEx.referenceAnswer, { projectRoot: PASCAL_FORMAL_ROOT }).ok, true);

    // 6. Confirm projectRoot stayed strictly untouched (no lake-manifest.json created)
    assert.equal(fs.existsSync(manifestPath), hadManifestBefore);
});

test('JS/TS lexer, TypeScript return-type extractor, stripTypeScriptTypes check, and brace/symlink sandbox guards', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-jsts-fixture-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    // 1. prevWord newline reset & control-paren regex detection
    const regexSrc = [
        'export function checkEnd(s) {',
        '  const x = 1',
        '  return /}\\s*$/.test(s);',
        '}',
        'export function checkIf(x) {',
        '  if (x) /[}]/.test(x);',
        '  return x;',
        '}',
    ].join('\n');
    const rxRes = extractJsTsExercisesFromSource(regexSrc, { relPath: 'rx.js' });
    assert.equal(rxRes.parents.length, 2);
    assert.match(rxRes.exercises.find((e) => e.localName === 'checkEnd' && e.format === 'whole').referenceSolution, /return \/}/);
    assert.match(rxRes.exercises.find((e) => e.localName === 'checkIf' && e.format === 'whole').referenceSolution, /return x;/);

    // 2. TypeScript object return types & arrow generic return types
    const tsSrc = [
        'export function getPair(x: number): {',
        '  a: number;',
        '  b: number;',
        '} {',
        '  const a = x;',
        '  const b = x * 2;',
        '  return { a, b };',
        '}',
        'export function makeFn(x: number): Promise<() => {',
        '  a: number;',
        '}> {',
        '  const a = x + 1;',
        '  return Promise.resolve(() => ({ a }));',
        '}',
    ].join('\n');
    const tsRes = extractJsTsExercisesFromSource(tsSrc, { relPath: 'sample.ts' });
    const pairWhole = tsRes.exercises.find((e) => e.localName === 'getPair' && e.format === 'whole');
    assert.match(pairWhole.referenceSolution, /return \{ a, b \};/);
    assert.equal(verifyJsTsCandidate(pairWhole, pairWhole.referenceSolution, { relPath: 'sample.ts' }).ok, true);
    assert.equal(verifyJsTsCandidate(pairWhole, '\n  return (((;\n', { relPath: 'sample.ts' }).reason, 'syntax_error');
    const fnWhole = tsRes.exercises.find((e) => e.localName === 'makeFn' && e.format === 'whole');
    assert.match(fnWhole.referenceSolution, /Promise\.resolve/);
    assert.equal(verifyJsTsCandidate(fnWhole, fnWhole.referenceSolution, { relPath: 'sample.ts' }).ok, true);

    // 2b. Union object return type & TS type-only empty body rejection
    const unionSrc = [
        'export function unionPair(x: number): { a: number } | {',
        '  b: number;',
        '  c: number;',
        '} {',
        '  const b = x;',
        '  return { b, c: x };',
        '}',
    ].join('\n');
    const unionWhole = extractJsTsExercisesFromSource(unionSrc, { relPath: 'u.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(unionWhole.referenceSolution, /return \{ b, c: x \};/);
    assert.equal(verifyJsTsCandidate(unionWhole, '\n  type OnlyType = number;\n', { relPath: 'u.ts' }).reason, 'empty_body');

    // 2b2. TS union ending in string literal does not steal next function's body, and async TS functions pass
    const strUnionSrc = [
        'export function f(x: number): { a: number } | "none" {',
        '  const a = x;',
        '  return { a };',
        '}',
        'export function second() {',
        '  const k = 2;',
        '  return k;',
        '}',
    ].join('\n');
    const strUnionRes = extractJsTsExercisesFromSource(strUnionSrc, { relPath: 'su.ts' });
    assert.match(strUnionRes.exercises.find((e) => e.localName === 'f' && e.format === 'whole').referenceSolution, /return \{ a \};/);
    assert.match(strUnionRes.exercises.find((e) => e.localName === 'second' && e.format === 'whole').referenceSolution, /return k;/);

    const asyncTsSrc = [
        'export async function fetchUser(id: string): Promise<string> {',
        '  const a = await Promise.resolve(id);',
        '  const b = a.trim();',
        '  const c = b.toUpperCase();',
        '  return c;',
        '}',
    ].join('\n');
    const asyncTsRes = extractJsTsExercisesFromSource(asyncTsSrc, { relPath: 'async.ts' });
    const asyncWhole = asyncTsRes.exercises.find((e) => e.format === 'whole');
    const asyncResume = asyncTsRes.exercises.find((e) => e.format === 'resume');
    assert.equal(verifyJsTsCandidate(asyncWhole, asyncWhole.referenceSolution, { relPath: 'async.ts' }).ok, true);
    assert.equal(verifyJsTsCandidate(asyncResume, '{"completion":"type T = number;\\n"}', { relPath: 'async.ts' }).reason, 'empty_body');

    // 2b3. TS with leading UTF-8 BOM still validates executable span, and ambient `declare class` stops body scan
    const bomTsSrc = [
        '\uFEFF// header',
        'export function bomFn(x: number): number {',
        '  const y = x + 1;',
        '  const z = y + 2;',
        '  const w = z + 3;',
        '  return w;',
        '}',
    ].join('\n');
    const bomRes = extractJsTsExercisesFromSource(bomTsSrc, { relPath: 'bom.ts' });
    const bomWhole = bomRes.exercises.find((e) => e.format === 'whole');
    const bomResume = bomRes.exercises.find((e) => e.format === 'resume');
    assert.equal(verifyJsTsCandidate(bomWhole, '\n  type T = number;\n', { relPath: 'bom.ts' }).reason, 'empty_body');
    assert.equal(verifyJsTsCandidate(bomResume, '{"completion":""}', { relPath: 'bom.ts' }).reason, 'empty_body');

    const ambientSrc = [
        'export function read(): string',
        'declare class Config {',
        '  host: string',
        '  port: number',
        '}',
    ].join('\n');
    assert.equal(extractJsTsExercisesFromSource(ambientSrc, { relPath: 'api.d.ts' }).parents.length, 0);

    const commentedAmbientSrc = [
        'export function read(): string',
        '/** Configuration for the remote service. */ declare class Config {',
        '  host: string',
        '  port: number',
        '}',
    ].join('\n');
    assert.equal(extractJsTsExercisesFromSource(commentedAmbientSrc, { relPath: 'api2.d.ts' }).parents.length, 0);

    const typePredSrc = [
        'export function isText(type: unknown):',
        '  type /* narrowed by typeof */ is string {',
        '  const kind = typeof type;',
        '  return kind === "string";',
        '}',
    ].join('\n');
    assert.deepEqual(
        extractJsTsExercisesFromSource(typePredSrc, { relPath: 'pred.ts' }).parents.map((p) => p.localName),
        ['isText']
    );

    const objPredSrc = [
        'export function isPoint(type: unknown):',
        '  type is {',
        '    x: number;',
        '    y: number;',
        '  } {',
        '  const p = type as { x?: unknown; y?: unknown } | null;',
        '  return typeof p?.x === "number" && typeof p.y === "number";',
        '}',
    ].join('\n');
    const objPredWhole = extractJsTsExercisesFromSource(objPredSrc, { relPath: 'pt.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(objPredWhole.referenceSolution, /typeof p\?\.x === "number"/);

    assert.equal(
        extractJsTsExercisesFromSource('export function read(): string\ntype is = {\n  host: string\n  port: number\n}', { relPath: 'alias.ts' }).parents.length,
        0
    );
    assert.equal(
        extractJsTsExercisesFromSource('export function read(): string\n\u00a0declare class Config {\n  host: string\n  port: number\n}', { relPath: 'nbsp.d.ts' }).parents.length,
        0
    );
    assert.deepEqual(
        extractJsTsExercisesFromSource('export function getIs(): is {\n  const x = 1;\n  return x;\n}', { relPath: 'retis.ts' }).parents.map((p) => p.localName),
        ['getIs']
    );

    const typeofIsSrc = [
        'const is = Object.is;',
        'export function getIs(): typeof is {',
        '  const compare = is;',
        '  return compare;',
        '}',
        'if (process.env.DEBUG) {',
        '  console.log("debug");',
        '  console.log(is);',
        '}',
    ].join('\n');
    const typeofIsWhole = extractJsTsExercisesFromSource(typeofIsSrc, { relPath: 'typeofis.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(typeofIsWhole.referenceSolution, /const compare = is;/);

    const fnPredSrc = [
        'export function makeGuard(): (type: unknown) =>',
        '  type is string {',
        '  const check = (type: unknown): type is string => typeof type === "string";',
        '  return check;',
        '}',
    ].join('\n');
    assert.deepEqual(
        extractJsTsExercisesFromSource(fnPredSrc, { relPath: 'fnpred.ts' }).parents.map((p) => p.localName),
        ['makeGuard']
    );

    const genPredSrc = [
        'export function isId(type: unknown):',
        '  type is <T>(x: T) => T {',
        '  const ok = typeof type === "function";',
        '  return ok;',
        '}',
    ].join('\n');
    assert.deepEqual(
        extractJsTsExercisesFromSource(genPredSrc, { relPath: 'genpred.ts' }).parents.map((p) => p.localName),
        ['isId']
    );

    const assertsPredSrc = [
        'export function assertText(type: unknown):',
        '  asserts',
        '  type is string {',
        '  const bad = typeof type !== "string";',
        '  if (bad) throw new Error("nope");',
        '}',
    ].join('\n');
    assert.deepEqual(
        extractJsTsExercisesFromSource(assertsPredSrc, { relPath: 'asserts.ts' }).parents.map((p) => p.localName),
        ['assertText']
    );

    assert.equal(
        extractJsTsExercisesFromSource('export function read():\ntype is<T> = {\n  host: string;\n  port: number;\n}', { relPath: 'genalias.ts' }).parents.length,
        0
    );

    const kwParamPredSrc = [
        'export function hasId(unique: unknown): unique is {',
        '  id: number;',
        '  label: string;',
        '} {',
        '  const obj = unique;',
        '  return !!obj;',
        '}',
    ].join('\n');
    const kwParamWhole = extractJsTsExercisesFromSource(kwParamPredSrc, { relPath: 'kwparam.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(kwParamWhole.referenceSolution, /const obj = unique;/);

    const roParamPredSrc = [
        'export function hasRo(readonly: unknown): readonly is {',
        '  id: number;',
        '} {',
        '  const obj = readonly;',
        '  return !!obj;',
        '}',
    ].join('\n');
    const roParamWhole = extractJsTsExercisesFromSource(roParamPredSrc, { relPath: 'roparam.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(roParamWhole.referenceSolution, /const obj = readonly;/);

    // R10 regression tests: tuple predicates after `is` and strict outer paramState / paramAngleDepth tracking
    const isEmptySrc = [
        'export function isEmpty(xs: unknown[]): xs is [] {',
        '  const empty = xs.length === 0;',
        '  return empty;',
        '}',
        'if (process.env.DEBUG) {',
        '  console.log("trailing");',
        '}',
    ].join('\n');
    const isEmptyWhole = extractJsTsExercisesFromSource(isEmptySrc, { relPath: 'isempty.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(isEmptyWhole.referenceSolution, /const empty = xs\.length === 0;/);
    assert.doesNotMatch(isEmptyWhole.referenceSolution, /trailing/);

    const isReadySrc = [
        'export function isReady(xs: unknown[]): xs is ["ready"] {',
        '  const ready = xs.length === 1 && xs[0] === "ready";',
        '  return ready;',
        '}',
        'if (process.env.DEBUG) {',
        '  console.log("trailing");',
        '}',
    ].join('\n');
    const isReadyWhole = extractJsTsExercisesFromSource(isReadySrc, { relPath: 'isready.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(isReadyWhole.referenceSolution, /const ready = xs\.length === 1/);
    assert.doesNotMatch(isReadyWhole.referenceSolution, /trailing/);

    const getIsSrc = [
        'const is = { ok: true };',
        'export function getIs(checks: (typeof is)[]): typeof is {',
        '  const picked = checks[0] ?? is;',
        '  return picked;',
        '}',
        'if (process.env.DEBUG) {',
        '  console.log("trailing");',
        '}',
    ].join('\n');
    const getIsWhole = extractJsTsExercisesFromSource(getIsSrc, { relPath: 'getis.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(getIsWhole.referenceSolution, /const picked = checks\[0\]/);
    assert.doesNotMatch(getIsWhole.referenceSolution, /trailing/);

    const getDefaultSrc = [
        'const is = { ok: true };',
        'export function getDefault(checks: Record<string, typeof is>): typeof is {',
        '  const fallback = checks.default ?? is;',
        '  return fallback;',
        '}',
        'if (process.env.DEBUG) {',
        '  console.log("trailing");',
        '}',
    ].join('\n');
    const getDefaultWhole = extractJsTsExercisesFromSource(getDefaultSrc, { relPath: 'getdefault.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(getDefaultWhole.referenceSolution, /const fallback = checks\.default/);
    assert.doesNotMatch(getDefaultWhole.referenceSolution, /trailing/);

    const checkCbSrc = [
        'export function check(is: unknown, cb: (asserts: string) => void): asserts is {',
        '  cb(String(is));',
        '  if (!is) throw new Error("nope");',
        '}',
    ].join('\n');
    const checkCbWhole = extractJsTsExercisesFromSource(checkCbSrc, { relPath: 'checkcb.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(checkCbWhole.referenceSolution, /cb\(String\(is\)\);/);

    const checkMapSrc = [
        'type asserts = boolean;',
        'export function checkMap(is: unknown, m: Map<string, asserts>): asserts is {',
        '  const ok = Boolean(is) && m.size >= 0;',
        '  if (!ok) throw new Error("nope");',
        '}',
    ].join('\n');
    const checkMapWhole = extractJsTsExercisesFromSource(checkMapSrc, { relPath: 'checkmap.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(checkMapWhole.referenceSolution, /const ok = Boolean\(is\)/);

    const checkCbMapSrc = [
        'type asserts = boolean;',
        'export function checkCbMap(is: unknown, cb: (a: string) => Map<string, asserts>): asserts is {',
        '  const ok = Boolean(is) && cb("k").size >= 0;',
        '  if (!ok) throw new Error("nope");',
        '}',
    ].join('\n');
    const checkCbMapWhole = extractJsTsExercisesFromSource(checkCbMapSrc, { relPath: 'checkcbmap.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(checkCbMapWhole.referenceSolution, /const ok = Boolean\(is\)/);

    const withDefaultSrc = [
        'export function withDefault(a = 1 < 2, unique?: unknown): unique is {',
        '  id: number;',
        '  label: string;',
        '} {',
        '  const result = a && Boolean(unique);',
        '  return result;',
        '}',
    ].join('\n');
    const withDefaultWhole = extractJsTsExercisesFromSource(withDefaultSrc, { relPath: 'withdefault.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(withDefaultWhole.referenceSolution, /const result = a && Boolean\(unique\);/);

    // R11 regression tests: stripTypeScriptTypes-backed TS extraction fixes ternary defaults, returned callable predicates, generic defaults, nested generics, and skips .tsx
    const withTernarySrc = [
        'export function withTernary(a = true ? 3 : 4 < 5, unique?: unknown): unique is {',
        '  id: number;',
        '  label: string;',
        '} {',
        '  const result = a && Boolean(unique);',
        '  return result;',
        '}',
    ].join('\n');
    const withTernaryWhole = extractJsTsExercisesFromSource(withTernarySrc, { relPath: 'withternary.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(withTernaryWhole.referenceSolution, /const result = a && Boolean\(unique\);/);
    assert.doesNotMatch(withTernaryWhole.referenceSolution, /label:\s*string/);

    const makeGuardObjSrc = [
        'export function makeGuard(): (unique: unknown) => unique is {',
        '  id: number;',
        '  label: string;',
        '} {',
        '  const guard = (u: unknown): u is { id: number; label: string } => Boolean(u);',
        '  return guard;',
        '}',
    ].join('\n');
    const makeGuardObjWhole = extractJsTsExercisesFromSource(makeGuardObjSrc, { relPath: 'makeguardobj.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(makeGuardObjWhole.referenceSolution, /const guard = \(u: unknown\)/);
    assert.doesNotMatch(makeGuardObjWhole.referenceSolution, /^\s*id:\s*number;/m);

    const withMapSrc = [
        'const is = { ok: true };',
        'export function withMap(m = new Map<string, typeof is>()): typeof is {',
        '  const picked = m.get("k") ?? is;',
        '  return picked;',
        '}',
        'if (process.env.DEBUG) {',
        '  console.log("trailing");',
        '}',
    ].join('\n');
    const withMapWhole = extractJsTsExercisesFromSource(withMapSrc, { relPath: 'withmap.ts' }).exercises.find((e) => e.format === 'whole');
    assert.match(withMapWhole.referenceSolution, /const picked = m\.get\("k"\)/);
    assert.doesNotMatch(withMapWhole.referenceSolution, /trailing/);

    const nestedGenericSrc = [
        'export function pickKey<',
        '  T extends Record<string, Array<number>>',
        '>(obj: T, key: keyof T): T[keyof T] {',
        '  const val = obj[key];',
        '  return val;',
        '}',
    ].join('\n');
    const nestedGenericWhole = extractJsTsExercisesFromSource(nestedGenericSrc, { relPath: 'nestedgen.ts' }).exercises.find((e) => e.format === 'whole');
    assert.ok(nestedGenericWhole);
    assert.match(nestedGenericWhole.referenceSolution, /const val = obj\[key\];/);
    assert.equal(verifyJsTsCandidate(nestedGenericWhole, nestedGenericWhole.referenceSolution, { relPath: 'nestedgen.ts' }).ok, true);

    assert.equal(
        extractJsTsExercisesFromSource('export function Widget(x: number) {\n  const y = x + 1;\n  return <div>{y}</div>;\n}', { relPath: 'widget.tsx' }).parents.length,
        0
    );

    // 2c. Method call named `if` followed by division (with and without space), empty blocks, and fenced resume fallback
    const memberIfSrc = [
        'export function score(x, obj) {',
        '  if (x) { return obj.if (x) / 2; }',
        '  return 0;',
        '}',
    ].join('\n');
    const scoreWhole = extractJsTsExercisesFromSource(memberIfSrc, { relPath: 'score.js' }).exercises.find((e) => e.format === 'whole');
    assert.ok(scoreWhole);
    assert.equal(verifyJsTsCandidate(scoreWhole, scoreWhole.referenceSolution, { relPath: 'score.js' }).ok, true);
    assert.equal(
        verifyJsTsCandidate(
            scoreWhole,
            '  return obj.if (x) / 2; } function g() { return 4 / 2;',
            { relPath: 'score.js' }
        ).reason,
        'brace_escape'
    );
    assert.equal(
        verifyJsTsCandidate(
            scoreWhole,
            '  return"10"/2; } export function evil() { return 1; } function h() { const r = 1/2; return r;',
            { relPath: 'score.js' }
        ).reason,
        'brace_escape'
    );
    assert.equal(verifyJsTsCandidate(scoreWhole, '\n  ;\n', { relPath: 'score.js' }).reason, 'empty_body');
    assert.equal(verifyJsTsCandidate(scoreWhole, '\n  { ; }\n', { relPath: 'score.js' }).reason, 'empty_body');
    const commentResumeEx = {
        ...scoreWhole,
        format: 'resume',
        bodyPrefix: '\n  const y = 1; /* note\n',
    };
    assert.equal(verifyJsTsCandidate(commentResumeEx, '{"completion":"continued */"}', { relPath: 'score.js' }).reason, 'empty_body');
    assert.equal(
        verifyJsTsCandidate(
            { ...scoreWhole, format: 'resume', bodyPrefix: '\n  const a = 1;\n' },
            '```js\n  return a; // ok\n```\n',
            { relPath: 'score.js' }
        ).ok,
        true
    );
    assert.equal(verifyJsTsCandidate(scoreWhole, '```js\n  return x; // done\n```\n', { relPath: 'score.js' }).ok, true);
    assert.equal(
        verifyJsTsCandidate(scoreWhole, scoreWhole.referenceSolution, { relPath: 'score.ts' }).reason,
        'relpath_mismatch'
    );
    assert.equal(
        verifyJsTsCandidate(scoreWhole, scoreWhole.referenceSolution, { relPath: 'sub\\score.js' }).reason,
        'relpath_mismatch'
    );

    // 3. Sandbox fixture with unit tests + node_modules symlink write-through protection
    fs.writeFileSync(path.join(tmpDir, 'package.json'), JSON.stringify({ name: 'fixture', type: 'module' }));
    fs.mkdirSync(path.join(tmpDir, 'node_modules/pkg'), { recursive: true });
    const pkgFile = path.join(tmpDir, 'node_modules/pkg/index.js');
    fs.writeFileSync(pkgFile, 'export const orig = true;\n');

    const mathSrc = [
        'export function clampAndDouble(value, min, max) {',
        '  const lo = Math.min(min, max);',
        '  const hi = Math.max(min, max);',
        '  const clamped = Math.max(lo, Math.min(hi, value));',
        '  return clamped * 2; // done',
        '}',
    ].join('\n');
    const mathPath = path.join(tmpDir, 'math.js');
    fs.writeFileSync(mathPath, mathSrc);
    fs.writeFileSync(
        path.join(tmpDir, 'math.test.js'),
        [
            "import assert from 'node:assert/strict';",
            "import test from 'node:test';",
            "import { clampAndDouble } from './math.js';",
            "test('clampAndDouble', () => {",
            '  assert.equal(clampAndDouble(5, 0, 10), 10);',
            '  assert.equal(clampAndDouble(-2, 0, 10), 0);',
            '});',
        ].join('\n')
    );

    const { exercises } = extractJsTsExercisesFromSource(mathSrc, { relPath: 'math.js', privacyScope: 'portable' });
    const wholeEx = exercises.find((e) => e.format === 'whole');
    const resumeEx = exercises.find((e) => e.format === 'resume');
    const testCommand = { bin: NODE22_BIN, args: ['--test', 'math.test.js'] };

    // Valid whole (preserves trailing newline after `// done`) & resume
    assert.equal(verifyJsTsCandidate(wholeEx, wholeEx.referenceSolution, { verifyDir: tmpDir, relPath: 'math.js', testCommand }).ok, true);
    assert.equal(verifyJsTsCandidate(resumeEx, resumeEx.referenceAnswer, { verifyDir: tmpDir, relPath: 'math.js', testCommand }).ok, true);

    // Reject brace escape, comment-only body, relPath mismatch, and node_modules write-through
    assert.equal(
        verifyJsTsCandidate(wholeEx, '\n  return 0;\n}\nexport function evil() { return 1; }\nfunction _pad() {\n', { verifyDir: tmpDir, relPath: 'math.js' }).reason,
        'brace_escape'
    );
    assert.equal(
        verifyJsTsCandidate(wholeEx, '\n  // comment only\n', { verifyDir: tmpDir, relPath: 'math.js' }).reason,
        'empty_body'
    );
    assert.equal(
        verifyJsTsCandidate(wholeEx, wholeEx.referenceSolution, { verifyDir: tmpDir, relPath: 'other.js', testCommand }).reason,
        'relpath_mismatch'
    );
    assert.equal(
        verifyJsTsCandidate(wholeEx, '\n  return 1;\n', { verifyDir: tmpDir, relPath: 'node_modules/pkg/index.js' }).reason,
        'unsafe_relpath'
    );
    assert.equal(fs.readFileSync(pkgFile, 'utf8'), 'export const orig = true;\n');

    // Logic bug -> repair exercise
    const badLogic = '\n  return value * 3;\n';
    const failTest = verifyJsTsCandidate(wholeEx, badLogic, { verifyDir: tmpDir, relPath: 'math.js', testCommand });
    assert.equal(failTest.ok, false);
    assert.equal(failTest.reason, 'test_failure');
    const repairEx = buildJsTsRepairExercise(wholeEx, { faultyBody: badLogic, diagnostic: failTest.diagnostic });
    assert.equal(verifyJsTsCandidate(repairEx, repairEx.referenceAnswer, { verifyDir: tmpDir, relPath: 'math.js', testCommand }).ok, true);

    // Real lib/ file extraction still works
    const libSample = fs.readFileSync(path.join(HOMELAB_ROOT, 'lib/idempotency.js'), 'utf8');
    assert.ok(extractJsTsExercisesFromSource(libSample, { relPath: 'idempotency.js' }).parents.length >= 1);
});

test('canonicalizeSolution preserves internal blank lines and dedup keeps distinct solutions', () => {
    assert.notEqual(canonicalizeSolution('const s = `a\n\nb`;'), canonicalizeSolution('const s = `a\nb`;'));
    const res = deduplicateDemonstrations([
        { exerciseId: 'ex1', solution: 'by\n  omega\n' },
        { exerciseId: 'ex1', solution: 'by   \n  omega  \n' },
        { exerciseId: 'ex1', solution: 'by\n  decide' },
        { exerciseId: 'ex2', solution: 'by rfl' },
    ]);
    assert.equal(res.unique.length, 3);
    assert.equal(res.droppedDuplicates, 1);
    assert.equal(res.multiSolutionExerciseCount, 1);
});

test('splitByParentGroup defaults to file grouping to prevent sibling-prompt leakage', () => {
    const rows = [];
    for (let f = 0; f < 20; f++) {
        for (let k = 0; k < 3; k++) {
            const parentId = `jsts:src/file_${f}.js::fn_${k}`;
            rows.push({ parentId, relPath: `src/file_${f}.js`, domain: 'jsts', id: `${parentId}#whole` });
        }
    }

    const splits = splitByParentGroup(rows, { valRatio: 0.15, testRatio: 0.15, seed: 'file-seed' });
    const check = assertZeroParentLeakage(splits);
    assert.equal(check.ok, true);
    assert.equal(check.counts.train + check.counts.val + check.counts.test, rows.length);

    // Sibling from same file injected into another split must fail file-context leakage check
    const trainRow = splits.train[0];
    const siblingFake = { parentId: `jsts:${trainRow.relPath}::fn_other`, relPath: trainRow.relPath, domain: 'jsts' };
    assert.throws(
        () => assertZeroParentLeakage({ train: splits.train, val: [...splits.val, siblingFake], test: splits.test }),
        /File-context leakage detected/i
    );
    // Mixed row representations with missing domain and Windows backslashes still group to same file
    const mixed = [
        { parentId: 'jsts:src/f0.js::a', relPath: 'src\\f0.js' },
        { parent_id: 'jsts:src\\f0.js::b' },
    ];
    assert.throws(
        () => assertZeroParentLeakage({ train: [mixed[0]], val: [mixed[1]], test: [] }),
        /File-context leakage detected/i
    );
    const domainless = [
        { parentId: 'src/f1.js::a', relPath: 'src/f1.js' },
        { parent_id: 'src\\f1.js::b' },
    ];
    assert.throws(
        () => assertZeroParentLeakage({ train: [domainless[0]], val: [domainless[1]], test: [] }),
        /File-context leakage detected/i
    );
    const domainlessMixedMeta = [
        { parentId: 'src/f0.js::a', domain: 'jsts' },
        { parent_id: 'src\\f0.js::b' },
    ];
    assert.throws(
        () => assertZeroParentLeakage({ train: [domainlessMixedMeta[0]], val: [domainlessMixedMeta[1]], test: [] }),
        /File-context leakage detected/i
    );
    const mixedPrefixed = [
        { parentId: 'jsts:src/f0.js::a', domain: 'jsts', relPath: 'src/f0.js' },
        { parent_id: 'src/f0.js::b', domain: 'jsts', rel_path: 'src/f0.js' },
    ];
    assert.throws(
        () => assertZeroParentLeakage({ train: [mixedPrefixed[0]], val: [mixedPrefixed[1]], test: [] }),
        /File-context leakage detected/i
    );
    const mixedSplitGroup = [
        { parentId: 'jsts:src/f0.js::a', relPath: 'src/f0.js', splitGroup: 'jsts:src/f0.js' },
        { parentId: 'jsts:src/f0.js::b', relPath: 'src/f0.js' },
    ];
    assert.throws(
        () => assertZeroParentLeakage({ train: [mixedSplitGroup[0]], val: [mixedSplitGroup[1]], test: [] }),
        /File-context leakage detected/i
    );
    const customGroupOk = assertZeroParentLeakage({
        train: [{ parentId: 'jsts:a.js::f1', splitGroup: 'cohort:alpha' }],
        val: [{ parentId: 'jsts:b.js::f2', splitGroup: 'alpha' }],
        test: [],
    });
    assert.equal(customGroupOk.ok, true);
    const domainlessCustomShared = [
        { parentId: 'cohort::a', splitGroup: 'cohort:alpha' },
        { parentId: 'other::b', splitGroup: 'cohort:alpha' },
    ];
    assert.throws(
        () => assertZeroParentLeakage({ train: [domainlessCustomShared[0]], val: [domainlessCustomShared[1]], test: [] }),
        /File-context leakage detected/i
    );
});

test('privacy guards enforce row metadata scope, symlink safety, portable mutation downgrade, atomic write, and recursive public checks', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-privacy-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    // Secret in metadata rejected
    const fakeToken = `ghp_${'a'.repeat(24)}`;
    assert.throws(
        () => formatDemonstrationToChatMl(
            {
                exerciseId: `lean:${fakeToken}#whole`,
                parentId: 'lean:Units.lean::t',
                domain: 'lean',
                format: 'whole',
                privacyScope: 'local',
                promptPayload: 'theorem t : True := ?PROOF',
                referenceAnswer: 'by trivial',
            },
            { ok: true, verifier: 'lean4', axioms: [] }
        ),
        /sensitive credential pattern/i
    );

    // Portable normalization altering code downgrades VERIFIED -> NEEDS_REVERIFICATION
    const mutatedRow = formatDemonstrationToChatMl(
        {
            exerciseId: 'jsts:a.js::f#whole',
            parentId: 'jsts:a.js::f',
            domain: 'jsts',
            format: 'whole',
            privacyScope: 'portable',
            promptPayload: 'export function f() { /* ?IMPL */ }',
            referenceAnswer: 'const kruschdev = 1; return kruschdev;',
        },
        { ok: true, verifier: 'jsts-syntax' }
    );
    assert.equal(mutatedRow.verification_status, 'NEEDS_REVERIFICATION');

    const localRow = formatDemonstrationToChatMl(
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
    assert.doesNotMatch(localRow.messages[2].content, /<think>/);

    // Writer rejects caller portable override on local row, unknown scope, empty write, and public symlink
    assert.throws(
        () => writeVerifiedDatasetJsonl(path.join(tmpDir, 'out.jsonl'), [localRow], { privacyScope: 'portable' }),
        /local\/Lean rows/i
    );
    assert.throws(
        () => writeVerifiedDatasetJsonl(path.join(tmpDir, 'out.jsonl'), [localRow], { privacyScope: 'invalid' }),
        /Invalid privacyScope/i
    );
    assert.throws(
        () => writeVerifiedDatasetJsonl(path.join(tmpDir, 'empty_local.jsonl'), [], { privacyScope: 'local' }),
        /empty dataset/i
    );

    const realPubDir = path.join(tmpDir, 'public');
    fs.mkdirSync(realPubDir);
    const linkDir = path.join(tmpDir, 'alias_dir');
    fs.symlinkSync(realPubDir, linkDir, 'dir');
    assert.throws(
        () => writeVerifiedDatasetJsonl(path.join(linkDir, 'x_local.jsonl'), [localRow], { privacyScope: 'local' }),
        /public directory/i
    );

    const okPath = path.join(tmpDir, 'pascal_formal_local.jsonl');
    const written = writeVerifiedDatasetJsonl(okPath, [localRow], { privacyScope: 'local' });
    assert.equal(written.written, 1);
    assert.equal(fs.statSync(okPath).mode & 0o777, 0o600);

    // Recursive public check catches nested pascal_formal and privacy_scope:local files
    const nestedDir = path.join(tmpDir, 'pubcheck', 'nested');
    fs.mkdirSync(nestedDir, { recursive: true });
    fs.writeFileSync(path.join(nestedDir, 'pascal_formal_sft.jsonl'), '{}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(path.join(tmpDir, 'pubcheck')), /forbidden in public release/i);

    fs.rmSync(path.join(nestedDir, 'pascal_formal_sft.jsonl'));
    fs.writeFileSync(path.join(nestedDir, 'innocent.JSONL'), '{"privacy_scope":"lo\\u0063al"}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(path.join(tmpDir, 'pubcheck')), /privacy_scope:local/i);

    fs.rmSync(path.join(nestedDir, 'innocent.JSONL'));
    const badNestedDir = path.join(tmpDir, 'pubcheck', 'nested', 'pr_review_data');
    fs.mkdirSync(badNestedDir, { recursive: true });
    fs.writeFileSync(path.join(badNestedDir, 'part.jsonl'), '{}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(path.join(tmpDir, 'pubcheck')), /pr_review_data/i);

    // Root symlink & dangling root symlink rejected
    const rootLink = path.join(tmpDir, 'publink');
    fs.symlinkSync(path.join(tmpDir, 'pubcheck'), rootLink, 'dir');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(rootLink), /root symlink/i);
    const danglingLink = path.join(tmpDir, 'dangling_publink');
    fs.symlinkSync(path.join(tmpDir, 'does_not_exist_target'), danglingLink, 'dir');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(danglingLink), /root symlink/i);
});

test('CLI rejects malformed flags, --out without --verify-reference, and empty outputs', () => {
    const cliPath = path.join(PROJECT_ROOT, 'scripts/mine_verified_exercises.js');
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--limit', '0'], { stdio: 'pipe' }));
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--out', '--json'], { stdio: 'pipe' }));
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--unknown-flag'], { stdio: 'pipe' }));
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--domain', 'jsts', '--out', '/tmp/x.jsonl'], { stdio: 'pipe' }));
});

test('Riemann-8K Section 5.4 eval metrics validate bounds, k-ordered pass@k, and strict paired attribution', () => {
    assert.equal(estimatePassAtK(4, 0, 4), 0);
    assert.equal(estimatePassAtK(4, 4, 4), 1);
    assert.equal(estimatePassAtK(4, 1, 1), 0.25);
    assert.equal(estimatePassAtK(2, 1, 4), null);
    assert.equal(estimatePassAtK(4, 1, 1.5), null);

    // Ordered pass@k respects k
    const ordered = evaluateProverAttempts([
        { problemId: 'p', drawIndex: 0, submitted: true, accepted: false, outputTokens: 100 },
        { problemId: 'p', drawIndex: 1, submitted: true, accepted: true, outputTokens: 100 },
        { problemId: 'p', drawIndex: 2, submitted: true, accepted: false, outputTokens: 100 },
    ], { k: 1 });
    assert.equal(ordered.passAtK, 0);
    assert.equal(ordered.solvedRate, 1);
    assert.ok(Math.abs(ordered.unbiasedPassAtK - 1 / 3) < 1e-12);

    // Unpaired extra problem must NOT pollute paired attribution
    const cmpUnpaired = compareCheckpointsPaired(
        [{ problemId: 'p1', drawIndex: 0, submitted: true, accepted: false, outputTokens: 1000 }],
        [
            { problemId: 'p1', drawIndex: 0, submitted: true, accepted: true, outputTokens: 1000 },
            { problemId: 'extra', drawIndex: 0, submitted: true, accepted: true, outputTokens: 9000 },
        ],
        { k: 1 }
    );
    assert.equal(cmpUnpaired.pairedCount, 1);
    assert.equal(cmpUnpaired.netAcceptedDelta, 1);
    assert.equal(cmpUnpaired.fromNewlySolvedProblems, 1);
    assert.equal(cmpUnpaired.newlySolvedGainShare, 1);
    assert.equal(cmpUnpaired.tokenDeltaPct, 0);

    // Duplicate (problemId, drawIndex) keys throw in BOTH paired and standalone evaluation
    assert.throws(
        () => evaluateProverAttempts([
            { problemId: 'p1', drawIndex: 0, submitted: true, accepted: false, outputTokens: 100 },
            { problemId: 'p1', drawIndex: 0, submitted: true, accepted: false, outputTokens: 100 },
        ]),
        /Duplicate attempt key/i
    );
    assert.throws(
        () => compareCheckpointsPaired(
            [{ problemId: 'p1', drawIndex: 0, submitted: true, accepted: false, outputTokens: 100 }],
            [
                { problemId: 'p1', drawIndex: 0, submitted: true, accepted: true, outputTokens: 100 },
                { problemId: 'p1', drawIndex: 0, submitted: true, accepted: true, outputTokens: 100 },
            ]
        ),
        /Duplicate attempt key/i
    );

    // Budget-calibration-dominant vs skill-dominant
    const baseBudget = [
        { problemId: 'p1', drawIndex: 0, submitted: false, accepted: false, outputTokens: 32768 },
        { problemId: 'p2', drawIndex: 0, submitted: false, accepted: false, outputTokens: 32768 },
        { problemId: 'p3', drawIndex: 0, submitted: true, accepted: true, outputTokens: 4000 },
    ];
    const tunedBudget = [
        { problemId: 'p1', drawIndex: 0, submitted: true, accepted: true, outputTokens: 12000 },
        { problemId: 'p2', drawIndex: 0, submitted: true, accepted: true, outputTokens: 10000 },
        { problemId: 'p3', drawIndex: 0, submitted: true, accepted: true, outputTokens: 3000 },
    ];
    assert.equal(compareCheckpointsPaired(baseBudget, tunedBudget, { k: 1 }).diagnosis, 'BUDGET_CALIBRATION_DOMINANT');

    const baseSkill = [
        { problemId: 'q1', drawIndex: 0, submitted: true, accepted: false, outputTokens: 8000 },
        { problemId: 'q2', drawIndex: 0, submitted: true, accepted: false, outputTokens: 8000 },
    ];
    const tunedSkill = [
        { problemId: 'q1', drawIndex: 0, submitted: true, accepted: true, outputTokens: 7000 },
        { problemId: 'q2', drawIndex: 0, submitted: true, accepted: true, outputTokens: 7000 },
    ];
    assert.equal(compareCheckpointsPaired(baseSkill, tunedSkill, { k: 1 }).diagnosis, 'SKILL_DOMINANT');
    assert.equal(compareCheckpointsPaired(tunedSkill, baseSkill, { k: 1 }).diagnosis, 'REGRESSION');
});

test('mine_verified_exercises CLI --split-dir supports single-file targets, writes 0600 splits + SHA-256 manifest, and enforces privacy guards', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-split-cli-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    const cliPath = path.join(PROJECT_ROOT, 'scripts/mine_verified_exercises.js');
    const jsFixture = path.join(tmpDir, 'sample_util.js');
    fs.writeFileSync(
        jsFixture,
        [
            'export function addScaled(a, b, factor) {',
            '  const sum = a + b;',
            '  const scaled = sum * factor;',
            '  const rounded = Math.round(scaled);',
            '  return Math.max(0, rounded);',
            '}',
        ].join('\n')
    );
    const splitDir = path.join(tmpDir, 'splits_out');

    // Rejects --split-dir without --verify-reference
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--domain', 'jsts', '--jsts-dir', jsFixture, '--split-dir', splitDir], { stdio: 'pipe' }));

    // Rejects /public/ destination for local/all domain
    const pubDir = path.join(tmpDir, 'public', 'nested');
    assert.throws(() => execFileSync(NODE22_BIN, [
        cliPath,
        '--domain', 'all',
        '--lean-dir', UNITS_LEAN_PATH,
        '--lean-project', PASCAL_FORMAL_ROOT,
        '--jsts-dir', jsFixture,
        '--limit', '1',
        '--verify-reference',
        '--split-dir', pubDir,
    ], { stdio: 'pipe' }));

    // Single .lean + single .js file targets succeed and emit 0600 splits + verified SHA-256 manifest
    const raw = execFileSync(NODE22_BIN, [
        cliPath,
        '--domain', 'all',
        '--lean-dir', UNITS_LEAN_PATH,
        '--lean-project', PASCAL_FORMAL_ROOT,
        '--jsts-dir', jsFixture,
        '--limit', '2',
        '--verify-reference',
        '--seed', 'test-seed-1',
        '--split-dir', splitDir,
        '--json',
    ], { encoding: 'utf8' });
    const report = JSON.parse(raw);
    assert.equal(report.dryRun, false);
    assert.equal(report.domains.lean.filesScanned, 1);
    assert.equal(report.domains.jsts.filesScanned, 1);
    assert.ok(report.domains.lean.verified >= 1);
    assert.equal(report.domains.jsts.verified, 3);
    assert.equal(report.splits.parentLeakage, 0);
    assert.equal(report.splits.seed, 'test-seed-1');

    const manifestPath = path.join(splitDir, 'verified_exercises_manifest_local.json');
    assert.ok(fs.existsSync(manifestPath));
    assert.equal(fs.statSync(manifestPath).mode & 0o777, 0o600);
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    assert.equal(manifest.privacyScope, 'local');
    let totalWritten = 0;
    for (const [name, info] of Object.entries(manifest.files)) {
        if (info.skipped) continue;
        assert.ok(info.outPath.endsWith(`verified_exercises_${name}_local.jsonl`));
        assert.equal(fs.statSync(info.outPath).mode & 0o777, 0o600);
        const bytes = fs.readFileSync(info.outPath);
        const actualSha = crypto.createHash('sha256').update(bytes).digest('hex');
        assert.equal(actualSha, info.sha256);
        totalWritten += info.written;
    }
    assert.equal(totalWritten, report.dedup.unique);
});

test('eval_checkpoint_riemann CLI evaluates single and paired snake_case JSONL, gates regressions, and protects --out symlinks', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-eval-cli-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    const baseFile = path.join(tmpDir, 'base.jsonl');
    const tunedBudgetFile = path.join(tmpDir, 'tuned_budget.jsonl');
    const tunedSkillFile = path.join(tmpDir, 'tuned_skill.jsonl');
    const badFile = path.join(tmpDir, 'bad.jsonl');

    fs.writeFileSync(baseFile, [
        JSON.stringify({ problem_id: 'p1', draw_index: 0, submitted: false, accepted: false, output_tokens: 32768 }),
        JSON.stringify({ problem_id: 'p2', draw_index: 0, submitted: true, accepted: false, output_tokens: 5000 }),
    ].join('\n') + '\n');
    fs.writeFileSync(tunedBudgetFile, [
        JSON.stringify({ problem_id: 'p1', draw_index: 0, submitted: true, accepted: true, output_tokens: 12000 }),
        JSON.stringify({ problem_id: 'p2', draw_index: 0, submitted: true, accepted: false, output_tokens: 4000 }),
    ].join('\n') + '\n');
    fs.writeFileSync(tunedSkillFile, [
        JSON.stringify({ problem_id: 'p1', draw_index: 0, submitted: false, accepted: false, output_tokens: 32768 }),
        JSON.stringify({ problem_id: 'p2', draw_index: 0, submitted: true, accepted: true, output_tokens: 4000 }),
    ].join('\n') + '\n');
    fs.writeFileSync(badFile, JSON.stringify({ problem_id: 'p1', draw_index: 0, submitted: 'yes', accepted: false, output_tokens: 100 }) + '\n');

    // Single mode
    const single = runEvalCli(['--attempts', tunedSkillFile, '--k', '1', '--json']);
    assert.equal(single.mode, 'single');
    assert.equal(single.exitCode, 0);
    assert.equal(single.result.acceptedAttempts, 1);

    // Paired diagnoses
    const outReport = path.join(tmpDir, 'report.json');
    const budget = runEvalCli(['--base', baseFile, '--tuned', tunedBudgetFile, '--k', '1', '--out', outReport]);
    assert.equal(budget.result.diagnosis, 'BUDGET_CALIBRATION_DOMINANT');
    assert.equal(budget.exitCode, 0);
    assert.equal(JSON.parse(fs.readFileSync(outReport, 'utf8')).diagnosis, 'BUDGET_CALIBRATION_DOMINANT');

    const skill = runEvalCli(['--base', baseFile, '--tuned', tunedSkillFile, '--k', '1']);
    assert.equal(skill.result.diagnosis, 'SKILL_DOMINANT');
    assert.equal(skill.exitCode, 0);

    // Regression exit code 2 when --fail-on-regression is set (both programmatic and subprocess)
    const reg = runEvalCli(['--base', tunedSkillFile, '--tuned', baseFile, '--k', '1', '--fail-on-regression']);
    assert.equal(reg.result.diagnosis, 'REGRESSION');
    assert.equal(reg.exitCode, 2);

    const cliPath = path.join(PROJECT_ROOT, 'scripts/eval_checkpoint_riemann.js');
    let subExit = 0;
    try {
        execFileSync(NODE22_BIN, [cliPath, '--base', tunedSkillFile, '--tuned', baseFile, '--k', '1', '--fail-on-regression', '--json'], { stdio: 'pipe' });
    } catch (err) {
        subExit = err.status;
    }
    assert.equal(subExit, 2);

    // Symlink --out refused and malformed JSONL refused
    const targetFile = path.join(tmpDir, 'real_target.json');
    fs.writeFileSync(targetFile, '{}');
    const linkOut = path.join(tmpDir, 'link_out.json');
    fs.symlinkSync(targetFile, linkOut);
    assert.throws(() => runEvalCli(['--attempts', tunedSkillFile, '--out', linkOut]), /symlink/i);
    assert.throws(() => runEvalCli(['--attempts', badFile]), /boolean/i);
});

test('compact prompt context windowing shrinks large JS/TS and Lean prompts while keeping verification lossless', () => {
    const imports = "import path from 'node:path';\nimport fs from 'node:fs';\n\n";
    const padBefore = Array.from({ length: 400 }, (_, i) => `const _padBefore${i} = ${i}; // padding line for context test`).join('\n') + '\n';
    const targetFn = [
        'export function computeScaled(x, y, factor) {',
        '  const base = Math.max(0, x + y);',
        '  const scaled = base * factor;',
        '  const rounded = Math.round(scaled);',
        '  return Math.min(1000, rounded);',
        '}',
    ].join('\n');
    const padAfter = '\n' + Array.from({ length: 300 }, (_, i) => `export const _tail${i} = ${i}; // trailing padding line`).join('\n') + '\n';
    const bigJs = `${imports}${padBefore}${targetFn}${padAfter}`;
    assert.ok(bigJs.length > 30_000);

    const extracted = extractJsTsExercisesFromSource(bigJs, { relPath: 'big.js', maxContextChars: 4000 });
    const whole = extracted.exercises.find((e) => e.format === 'whole');
    const plan = extracted.exercises.find((e) => e.format === 'plan');
    const resume = extracted.exercises.find((e) => e.format === 'resume');
    assert.ok(whole && plan && resume);
    assert.equal(whole.contextCompacted, true);
    assert.ok(whole.promptSource.length <= 4500, `expected compact promptSource, got ${whole.promptSource.length}`);
    assert.match(whole.promptSource, /import path from 'node:path';/);
    assert.match(whole.promptSource, /omitted earlier context/);
    assert.match(whole.promptSource, /omitted trailing context/);
    assert.match(whole.promptSource, /export function computeScaled\(x, y, factor\)/);
    assert.match(whole.promptSource, /\/\* \?IMPL \*\//);

    // No duplicated padding lines
    const beforeMatches = whole.promptSource.match(/const _padBefore399 = 399;/g) || [];
    assert.equal(beforeMatches.length, 1);

    // Verification still operates on full unmodified prefixBeforeBody/suffixAfterBody
    assert.equal(whole.prefixBeforeBody.length > 15_000, true);
    assert.equal(verifyJsTsCandidate(whole, whole.referenceSolution, { relPath: 'big.js' }).ok, true);
    assert.equal(verifyJsTsCandidate(plan, plan.referenceAnswer, { relPath: 'big.js' }).ok, true);
    assert.equal(verifyJsTsCandidate(resume, resume.referenceAnswer, { relPath: 'big.js' }).ok, true);

    // Lean compact context preserves imports/namespace + theorem header while keeping full prefixBeforeProof
    const leanHeader = 'import Std\nnamespace Demo.Compact\n';
    const leanPad = Array.from({ length: 400 }, (_, i) => `def helper_${i} : Nat := ${i} -- padding lemma context`).join('\n') + '\n';
    const leanThm = 'theorem target_thm (n : Nat) : n = n := by\n  rfl\n';
    const bigLean = `${leanHeader}${leanPad}${leanThm}`;
    assert.ok(bigLean.length > 20_000);
    const leanRes = extractLeanExercisesFromSource(bigLean, { relPath: 'Compact.lean', maxContextChars: 4000 });
    const leanWhole = leanRes.exercises.find((e) => e.format === 'whole');
    assert.ok(leanWhole);
    assert.equal(leanWhole.contextCompacted, true);
    assert.ok(leanWhole.promptSource.length <= 4500, `expected compact Lean prompt, got ${leanWhole.promptSource.length}`);
    assert.match(leanWhole.promptSource, /import Std/);
    assert.match(leanWhole.promptSource, /namespace Demo\.Compact/);
    assert.match(leanWhole.promptSource, /-- \.\.\. omitted earlier context \.\.\./);
    assert.match(leanWhole.promptSource, /theorem target_thm \(n : Nat\) : n = n := \?PROOF/);
    assert.equal(leanWhole.prefixBeforeProof.length > 15_000, true);

    // Direct helper sanity when maxContextChars = 0 (disabled)
    assert.equal(buildCompactJsPromptContext(bigJs, bigJs.indexOf('export function'), bigJs.indexOf('{'), bigJs.indexOf('}'), 0).compacted, false);
    assert.equal(buildCompactLeanPromptContext(bigLean, bigLean.indexOf('theorem '), bigLean.indexOf(':='), 0).compacted, false);

    // CLI validates --max-context-chars
    const cliPath = path.join(PROJECT_ROOT, 'scripts/mine_verified_exercises.js');
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--max-context-chars', '-1'], { stdio: 'pipe' }));
    assert.throws(() => execFileSync(NODE22_BIN, [cliPath, '--max-context-chars', 'abc'], { stdio: 'pipe' }));
});

test('R02 Lens 2 regressions: collisions, stale splits, dangling symlinks, strict eval validation, and comment-safe compaction', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'riemann-r02-l2-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));
    const mineCli = path.join(PROJECT_ROOT, 'scripts/mine_verified_exercises.js');
    const evalCli = path.join(PROJECT_ROOT, 'scripts/eval_checkpoint_riemann.js');

    // 1. eval_checkpoint_riemann: --out colliding with input refused (P0-01)
    const inp = path.join(tmpDir, 'att.jsonl');
    const originalBody = JSON.stringify({ problem_id: 'p1', draw_index: 0, submitted: true, accepted: true, output_tokens: 100 }) + '\n';
    fs.writeFileSync(inp, originalBody);
    assert.throws(() => runEvalCli(['--attempts', inp, '--out', inp]), /overwrite input/i);
    assert.equal(fs.readFileSync(inp, 'utf8'), originalBody);

    // Symlink pointing to input also refused
    const symInp = path.join(tmpDir, 'sym_att.jsonl');
    fs.symlinkSync(inp, symInp);
    assert.throws(() => runEvalCli(['--attempts', symInp, '--out', inp]), /overwrite input/i);

    // 2. Empty/disjoint paired inputs fail --fail-on-regression with exit 2 (P1-03), single mode rejects flag (P2-06)
    const emptyFile = path.join(tmpDir, 'empty.jsonl');
    const disjointFile = path.join(tmpDir, 'disjoint.jsonl');
    fs.writeFileSync(emptyFile, '');
    fs.writeFileSync(disjointFile, JSON.stringify({ problem_id: 'p2', draw_index: 0, submitted: true, accepted: false, output_tokens: 50 }) + '\n');
    assert.equal(runEvalCli(['--base', emptyFile, '--tuned', emptyFile, '--fail-on-regression']).exitCode, 2);
    assert.equal(runEvalCli(['--base', inp, '--tuned', disjointFile, '--fail-on-regression']).exitCode, 2);
    assert.throws(() => runEvalCli(['--attempts', inp, '--fail-on-regression']), /paired/i);

    // 3. Strict numeric types, accepted=>submitted, alias conflicts, optional fields (P1-04, P1-05, P1-06)
    const badRecords = [
        { problem_id: 'p1', draw_index: 0, submitted: false, accepted: true, output_tokens: 10 },
        { problem_id: 'p1', draw_index: false, submitted: true, accepted: true, output_tokens: 10 },
        { problem_id: 'p1', draw_index: 0, submitted: true, accepted: true, output_tokens: [] },
        { problem_id: 'p1', draw_index: 0, submitted: true, accepted: true, output_tokens: '' },
        { problemId: 'q', problem_id: 'p', drawIndex: 0, submitted: true, accepted: true, outputTokens: 10 },
        { problem_id: 'p', draw_index: 0, submitted: true, accepted: true, output_tokens: 10, hit_token_limit: 'true' },
        { problem_id: 'p', draw_index: 0, submitted: true, accepted: true, output_tokens: 10, category: '   ' },
    ];
    for (const rec of badRecords) {
        const f = path.join(tmpDir, 'bad_rec.jsonl');
        fs.writeFileSync(f, JSON.stringify(rec) + '\n');
        assert.throws(() => runEvalCli(['--attempts', f]));
    }

    // 4. Integer overflow rejected (P2-04) and dangling symlink --out rejected (P2-03)
    const huge = '9'.repeat(310);
    assert.throws(() => runEvalCli(['--attempts', inp, '--k', huge]), /safe integer/i);
    assert.throws(() => runEvalCli(['--attempts', inp, '--token-budget', huge]), /safe integer/i);
    assert.throws(() => execFileSync(NODE22_BIN, [mineCli, '--max-context-chars', huge], { stdio: 'pipe' }));

    const danglingOut = path.join(tmpDir, 'dangling_eval.json');
    fs.symlinkSync(path.join(tmpDir, 'nonexistent_target.json'), danglingOut);
    assert.throws(() => runEvalCli(['--attempts', inp, '--out', danglingOut]), /symlink/i);
    assert.equal(fs.lstatSync(danglingOut).isSymbolicLink(), true);

    // 5. Dangling symlink --split-dir and manifest refused (Carbon P1-3)
    const jsOne = path.join(tmpDir, 'a.js');
    fs.writeFileSync(jsOne, 'export function alpha(x) {\n  const y = x + 1;\n  return y;\n}\n');
    const danglingSplitDir = path.join(tmpDir, 'dangling_splits');
    fs.symlinkSync(path.join(tmpDir, 'missing_splits_target'), danglingSplitDir);
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--verify-reference', '--split-dir', danglingSplitDir,
    ], { stdio: 'pipe' }));

    // 6. Single-file containment & extension check (P2-05)
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'lean', '--lean-dir', UNITS_LEAN_PATH, '--lean-project', tmpDir,
    ], { stdio: 'pipe' }));
    const badExt = path.join(tmpDir, 'notes.txt');
    fs.writeFileSync(badExt, 'hello');
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', badExt,
    ], { stdio: 'pipe' }));

    // 7. --out colliding with --split-dir output refused (P1-02)
    const splitDir = path.join(tmpDir, 'splits_reuse');
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--verify-reference',
        '--seed', '1', '--split-dir', splitDir, '--out', path.join(splitDir, 'verified_exercises_jsts_train.jsonl'),
    ], { stdio: 'pipe' }));

    // 8. Stale split file removed when re-run into same --split-dir shrinks a split to 0 rows (P1-01)
    const multiDir = path.join(tmpDir, 'multi_js');
    fs.mkdirSync(multiDir, { recursive: true });
    for (let i = 0; i < 20; i++) {
        fs.writeFileSync(
            path.join(multiDir, `mod_${i}.js`),
            `export function fn${i}(x) {\n  const y = x + ${i};\n  return y;\n}\n`
        );
    }
    execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', multiDir, '--limit', '100',
        '--verify-reference', '--seed', 'seed-multi', '--split-dir', splitDir,
    ], { stdio: 'pipe' });
    const valFile = path.join(splitDir, 'verified_exercises_jsts_val.jsonl');
    const testFile = path.join(splitDir, 'verified_exercises_jsts_test.jsonl');
    assert.ok(fs.existsSync(valFile) || fs.existsSync(testFile));

    const singleReport = JSON.parse(execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--limit', '1',
        '--verify-reference', '--seed', 'seed-multi', '--split-dir', splitDir, '--json',
    ], { encoding: 'utf8' }));
    for (const name of ['train', 'val', 'test']) {
        const info = singleReport.splitOutputs[name];
        const fPath = path.join(splitDir, `verified_exercises_jsts_${name}.jsonl`);
        if (info.skipped) {
            assert.equal(fs.existsSync(fPath), false, `stale ${name} split must be removed`);
        } else {
            assert.equal(fs.existsSync(fPath), true);
            assert.equal(info.outPath, undefined, 'portable manifest omits host outPath');
        }
    }

    // 9. Exact-fit budget never expands or sets compacted:true (P1-07)
    const fitLean = 'def a := 1\ntheorem x : True := by trivial';
    const fitLeanRes = extractLeanExercisesFromSource(fitLean, { relPath: 'A.lean', maxContextChars: 37 }).exercises[0];
    assert.equal(fitLeanRes.contextCompacted, false);
    assert.equal(fitLeanRes.promptSource.length, 37);

    const fitJs = 'const a=1;\nexport function f(){\nconst x=1;\nreturn x;\n}';
    const fitJsRes = extractJsTsExercisesFromSource(fitJs, { relPath: 'a.js', maxContextChars: 47 }).exercises[0];
    assert.equal(fitJsRes.contextCompacted, false);
    assert.equal(fitJsRes.promptSource.length, 47);

    // 10. Nested Lean comment & oversized docstring never comment out target theorem (P1-08)
    const nestedLean = `/-\n/- inner -/\nwords\n-/\ndef a := 1 --${'z'.repeat(400)}\ntheorem x : True := by trivial`;
    const nestedRes = extractLeanExercisesFromSource(nestedLean, { relPath: 'Nested.lean', maxContextChars: 200 }).exercises[0];
    assert.match(nestedRes.promptSource, /theorem x : True := \?PROOF/);
    const promptStripped = stripLeanCommentsAndStrings(nestedRes.promptSource);
    assert.match(promptStripped, /theorem x : True := \?PROOF/);

    // 11. JS header scanner handles `// /*`, `/* */ /*`, and incomplete multiline import (P2-01, Carbon P2-03)
    const trickyJs = [
        'import {',
        '  alpha,',
        `} from "./a.js"; // ${'x'.repeat(220)}`,
        'export function target(v) {',
        '  const y = v + 1;',
        '  return y;',
        '}',
    ].join('\n');
    const trickyRes = extractJsTsExercisesFromSource(trickyJs, { relPath: 't.js', maxContextChars: 200 }).exercises[0];
    assert.doesNotMatch(trickyRes.promptSource, /^import \{\s*\n\/\* \.\.\. omitted/m);

    // 12. Exact line boundary snapping keeps fitting line (P2-02)
    const padLine = `def pad := 1 -- ${'p'.repeat(200)}\n`;
    const keepLine = 'def y := 1\n';
    const thmLine = 'theorem x : True := by trivial';
    const boundarySrc = `${padLine}${keepLine}${thmLine}`;
    const boundaryBudget = '-- ... omitted earlier context ...\n'.length + 1 + keepLine.length + 'theorem x : True := ?PROOF'.length;
    const boundaryRes = extractLeanExercisesFromSource(boundarySrc, { relPath: 'B.lean', maxContextChars: boundaryBudget }).exercises[0];
    assert.match(boundaryRes.promptSource, /def y := 1/);

    // 13. R03 lock regressions: strict tight budgets (Lean 40, JS 132), Lean window inside block comment, preflight atomicity, symlink containment, non-JSON portable output
    const tightLean = `--${'x'.repeat(300)}\ntheorem x : True := by trivial`;
    const tightLeanRes = extractLeanExercisesFromSource(tightLean, { relPath: 'Tight.lean', maxContextChars: 40 }).exercises[0];
    assert.ok(tightLeanRes.promptSource.length <= 40, `expected <=40, got ${tightLeanRes.promptSource.length}`);

    const p300 = 'x'.repeat(300);
    const tightJs = `//${p300}\nconst x = 1;\nexport function f(){\nconst x=1;\nreturn x;\n}\nfoo()\n//${p300}`;
    const tightJsRes = extractJsTsExercisesFromSource(tightJs, { relPath: 'tight.js', maxContextChars: 132 }).exercises[0];
    assert.ok(tightJsRes.promptSource.length <= 132, `expected <=132, got ${tightJsRes.promptSource.length}`);

    const commentMidLean = `/- ${'x'.repeat(300)}\n" -/\ntheorem x : True := by trivial`;
    const commentMidRes = extractLeanExercisesFromSource(commentMidLean, { relPath: 'Mid.lean', maxContextChars: 67 }).exercises[0];
    assert.match(stripLeanCommentsAndStrings(commentMidRes.promptSource), /theorem x : True := \?PROOF/);

    // Preflight atomicity: existing train/val must remain untouched if test split is a dangling symlink
    const atomicDir = path.join(tmpDir, 'atomic_splits');
    fs.mkdirSync(atomicDir, { recursive: true });
    const preTrain = path.join(atomicDir, 'verified_exercises_jsts_train.jsonl');
    const preVal = path.join(atomicDir, 'verified_exercises_jsts_val.jsonl');
    const badTest = path.join(atomicDir, 'verified_exercises_jsts_test.jsonl');
    fs.writeFileSync(preTrain, '{"keep":"train"}\n');
    fs.writeFileSync(preVal, '{"keep":"val"}\n');
    fs.symlinkSync(path.join(tmpDir, 'missing_test.jsonl'), badTest);
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--limit', '1',
        '--verify-reference', '--seed', 'seed-multi', '--split-dir', atomicDir,
    ], { stdio: 'pipe' }));
    assert.equal(fs.readFileSync(preTrain, 'utf8'), '{"keep":"train"}\n');
    assert.equal(fs.readFileSync(preVal, 'utf8'), '{"keep":"val"}\n');

    // Symlink single-file --lean-dir escaping --lean-project is rejected
    const fakeProj = path.join(tmpDir, 'fake_lean_proj');
    fs.mkdirSync(fakeProj, { recursive: true });
    const escapeLink = path.join(fakeProj, 'escape.lean');
    fs.symlinkSync(UNITS_LEAN_PATH, escapeLink);
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'lean', '--lean-dir', escapeLink, '--lean-project', fakeProj,
    ], { stdio: 'pipe' }));

    // Non-JSON portable split stdout prints filename rather than `undefined`
    const humanDir = path.join(tmpDir, 'human_splits');
    const humanOut = execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--limit', '1',
        '--verify-reference', '--split-dir', humanDir,
    ], { encoding: 'utf8' });
    assert.doesNotMatch(humanOut, /to undefined/);
    assert.match(humanOut, /verified_exercises_jsts_/);

    // 14. R04 lock regressions: Lean multiline string, JS multiline template & block comment w/ backtick, directory preflight collisions, cross-extension symlink
    const leanStrSrc = 'def s := "abc\\\nz"\ntheorem x : True := by trivial';
    const leanStrRes = extractLeanExercisesFromSource(leanStrSrc, { relPath: 'Str.lean', maxContextChars: 40 }).exercises[0];
    assert.match(stripLeanCommentsAndStrings(leanStrRes.promptSource), /theorem x : True := \?PROOF/);

    const jsPad = `//${'x'.repeat(50)}\n`;
    const jsTmplSrc = `${jsPad}let s =\`\nx\`;\nexport function f(){\nconst x=1;\nreturn x;\n}${jsPad}`;
    const jsTmplRes = extractJsTsExercisesFromSource(jsTmplSrc, { relPath: 'tmpl.js', maxContextChars: 132 }).exercises[0];
    assert.match(stripJsCommentsAndStrings(jsTmplRes.promptSource), /export function f\(\)/);
    assert.match(stripJsCommentsAndStrings(jsTmplRes.promptSource), /\?IMPL|function f/);
    assert.match(jsTmplRes.promptSource, /\/\* \?IMPL \*\//);
    // Ensure ?IMPL is NOT swallowed inside an unclosed template literal
    const openBraceInPrompt = jsTmplRes.promptSource.indexOf('{');
    assert.ok(openBraceInPrompt >= 0 && stripJsCommentsAndStrings(jsTmplRes.promptSource)[openBraceInPrompt] === '{');

    const jsTickCommentSrc = `${jsPad}/*\n\`hello */\nexport function f(){\nconst x=1;\nreturn x;\n}${jsPad}`;
    const jsTickRes = extractJsTsExercisesFromSource(jsTickCommentSrc, { relPath: 'tick.js', maxContextChars: 132 }).exercises[0];
    assert.match(stripJsCommentsAndStrings(jsTickRes.promptSource), /export function f\(\)/);

    // R05 lock regressions: lineStartSafe on header commits + nested --out beneath reserved manifest
    const leanHdrStr = `/-\n-/ def s := "a\\\n${'x'.repeat(40)}\\\nz"\ntheorem x : True := by trivial`;
    const leanHdrStrRes = extractLeanExercisesFromSource(leanHdrStr, { relPath: 'HdrStr.lean', maxContextChars: 80 }).exercises[0];
    assert.match(stripLeanCommentsAndStrings(leanHdrStrRes.promptSource), /theorem x : True := \?PROOF/);

    const leanVarStr = `variable (s : String := "a\nb")\n--${'p'.repeat(200)}\ntheorem x : True := by trivial`;
    const leanVarStrRes = extractLeanExercisesFromSource(leanVarStr, { relPath: 'VarStr.lean', maxContextChars: 140 }).exercises[0];
    assert.match(stripLeanCommentsAndStrings(leanVarStrRes.promptSource), /theorem x : True := \?PROOF/);

    const jsHdrTmpl = `\`a\n${'x'.repeat(40)}\nz\`;\nexport function f(){\nconst x=1;\nreturn x;\n}`;
    const jsHdrTmplRes = extractJsTsExercisesFromSource(jsHdrTmpl, { relPath: 'hdrtmpl.js', maxContextChars: 60 }).exercises[0];
    assert.match(stripJsCommentsAndStrings(jsHdrTmplRes.promptSource), /export function f\(\)/);

    const jsReqTmpl = `const s = require(\`a\nb\`);\n//${'p'.repeat(200)}\nexport function f() {\n  const y = 1;\n  return y;\n}`;
    const jsReqTmplRes = extractJsTsExercisesFromSource(jsReqTmpl, { relPath: 'reqtmpl.js', maxContextChars: 140 }).exercises[0];
    assert.match(stripJsCommentsAndStrings(jsReqTmplRes.promptSource), /export function f\(\)/);

    const nestedOutDir = path.join(tmpDir, 'nested_manifest_dir');
    fs.mkdirSync(nestedOutDir, { recursive: true });
    const nestedManifest = path.join(nestedOutDir, 'verified_exercises_jsts_manifest.json');
    const nestedOut = path.join(nestedManifest, 'all.jsonl');
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--limit', '1',
        '--verify-reference', '--split-dir', nestedOutDir, '--out', nestedOut,
    ], { stdio: 'pipe' }));
    assert.equal(fs.existsSync(nestedManifest), false);

    // Preflight rejects existing directory at reserved manifest path without modifying --out or existing splits
    const dirCol = path.join(tmpDir, 'dir_collision');
    fs.mkdirSync(path.join(dirCol, 'verified_exercises_jsts_manifest.json'), { recursive: true });
    const colTrain = path.join(dirCol, 'verified_exercises_jsts_train.jsonl');
    fs.writeFileSync(colTrain, '{"keep":"col"}\n');
    const colOut = path.join(tmpDir, 'col_out.jsonl');
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--limit', '1',
        '--verify-reference', '--out', colOut, '--split-dir', dirCol,
    ], { stdio: 'pipe' }));
    assert.equal(fs.existsSync(colOut), false);
    assert.equal(fs.readFileSync(colTrain, 'utf8'), '{"keep":"col"}\n');

    // Preflight rejects --out equal to non-existent --split-dir before creating anything
    const freshCol = path.join(tmpDir, 'fresh_collision');
    assert.throws(() => execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', jsOne, '--limit', '1',
        '--verify-reference', '--out', freshCol, '--split-dir', freshCol,
    ], { stdio: 'pipe' }));
    assert.equal(fs.existsSync(freshCol), false);

    // Cross-extension JS symlink `alias.js -> real.ts` verifies cleanly using real target extension
    const realTs = path.join(tmpDir, 'real_target.ts');
    fs.writeFileSync(realTs, 'export function addTs(a: number, b: number): number {\n  const s: number = a + b;\n  return s;\n}\n');
    const aliasJs = path.join(tmpDir, 'alias_ts.js');
    fs.symlinkSync(realTs, aliasJs);
    const aliasRep = JSON.parse(execFileSync(NODE22_BIN, [
        mineCli, '--domain', 'jsts', '--jsts-dir', aliasJs, '--limit', '1', '--verify-reference', '--json',
    ], { encoding: 'utf8' }));
    assert.equal(aliasRep.domains.jsts.verified, 1);
});
