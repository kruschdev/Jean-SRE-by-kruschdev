#!/usr/bin/env node
/**
 * @file mine_verified_exercises.js
 * @description CLI driver for the Riemann-8K Verifier-Gated Exercise Miner.
 * Defaults to a `$0` dry-run against homelab Lean 4 (`pascal-formal-kernel`) and JS/TS (`lib/`)
 * targets without modifying any source repository.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    extractLeanExercisesFromSource,
    extractLeanExercisesFromDir,
    extractJsTsExercisesFromSource,
    extractJsTsExercisesFromDir,
    verifyLeanCandidate,
    verifyJsTsCandidate,
    deduplicateDemonstrations,
    splitByParentGroup,
    assertZeroParentLeakage,
    formatDemonstrationToChatMl,
    writeVerifiedDatasetJsonl,
} from '../src/verified-exercise-miner.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const HOMELAB_ROOT = path.resolve(PROJECT_ROOT, '..', '..');

function requireFlagValue(argv, i, flag) {
    const val = argv[i + 1];
    if (val === undefined || val === '' || val.startsWith('--')) {
        throw new Error(`Flag ${flag} requires a non-empty value.`);
    }
    return val;
}

function parseCliArgs(argv) {
    const opts = {
        domain: 'all',
        leanDir: path.join(HOMELAB_ROOT, 'projects/pascal-formal-kernel/PascalCode'),
        leanProject: path.join(HOMELAB_ROOT, 'projects/pascal-formal-kernel'),
        jstsDir: path.join(HOMELAB_ROOT, 'lib'),
        limit: 10,
        maxContextChars: 20_000,
        verifyReference: false,
        out: '',
        splitDir: '',
        seed: 'riemann-8k-v1',
        splitSummary: false,
        json: false,
    };

    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        if (arg === '--domain') opts.domain = requireFlagValue(argv, i++, arg);
        else if (arg === '--lean-dir') opts.leanDir = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--lean-project') opts.leanProject = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--jsts-dir') opts.jstsDir = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--limit') {
            const raw = requireFlagValue(argv, i++, arg);
            if (!/^[1-9]\d*$/.test(raw)) {
                throw new Error(`Flag --limit requires a positive integer, got "${raw}".`);
            }
            const num = Number(raw);
            if (!Number.isSafeInteger(num)) {
                throw new Error(`Flag --limit exceeds safe integer bounds, got "${raw}".`);
            }
            opts.limit = num;
        } else if (arg === '--max-context-chars') {
            const raw = requireFlagValue(argv, i++, arg);
            if (!/^\d+$/.test(raw)) {
                throw new Error(`Flag --max-context-chars requires a non-negative integer, got "${raw}".`);
            }
            const num = Number(raw);
            if (!Number.isSafeInteger(num)) {
                throw new Error(`Flag --max-context-chars exceeds safe integer bounds, got "${raw}".`);
            }
            opts.maxContextChars = num;
        } else if (arg === '--verify-reference') opts.verifyReference = true;
        else if (arg === '--out') opts.out = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--split-dir') opts.splitDir = path.resolve(requireFlagValue(argv, i++, arg));
        else if (arg === '--seed') opts.seed = requireFlagValue(argv, i++, arg);
        else if (arg === '--split-summary') opts.splitSummary = true;
        else if (arg === '--json') opts.json = true;
        else {
            throw new Error(`Unknown CLI argument: "${arg}".`);
        }
    }

    if (!['lean', 'jsts', 'all'].includes(opts.domain)) {
        throw new Error(`Invalid --domain "${opts.domain}". Expected lean | jsts | all.`);
    }
    if (opts.out && !opts.verifyReference) {
        throw new Error('Refusing to write --out without --verify-reference (cannot publish unverified demonstrations).');
    }
    if (opts.splitDir && !opts.verifyReference) {
        throw new Error('Refusing to write --split-dir without --verify-reference (cannot publish unverified demonstrations).');
    }
    return opts;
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

function resolveCanonicalPath(targetPath) {
    const resolved = path.resolve(targetPath);
    const nearest = findNearestExistingAncestor(resolved);
    const realAncestor = fs.realpathSync(nearest);
    return path.resolve(realAncestor, path.relative(nearest, resolved));
}

function limitExtracted(res, limitParents) {
    const parents = limitParents ? res.parents.slice(0, limitParents) : res.parents;
    const allowed = new Set(parents.map((p) => p.parentId));
    const exercises = res.exercises.filter((ex) => allowed.has(ex.parentId));
    return { parents, exercises, filesScanned: 1 };
}

function writeAtomicJsonFile(filePath, data, mode) {
    const resolved = path.resolve(filePath);
    if (fs.lstatSync(resolved, { throwIfNoEntry: false })?.isSymbolicLink()) {
        throw new Error(`Refusing to overwrite symlink destination: ${resolved}`);
    }
    const parentDir = path.dirname(resolved);
    fs.mkdirSync(parentDir, { recursive: true });
    const base = path.basename(resolved);
    const tmpPath = path.join(parentDir, `.${base}.${crypto.randomBytes(6).toString('hex')}.tmp`);
    const body = JSON.stringify(data, null, 2) + '\n';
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
    return { outPath: resolved, mode, sha256: crypto.createHash('sha256').update(body, 'utf8').digest('hex') };
}

function countByFormat(exercises) {
    const counts = { whole: 0, plan: 0, resume: 0, repair: 0 };
    for (const ex of exercises) {
        counts[ex.format] = (counts[ex.format] || 0) + 1;
    }
    return counts;
}

function main() {
    const opts = parseCliArgs(process.argv.slice(2));
    const report = {
        domain: opts.domain,
        verifyReference: opts.verifyReference,
        dryRun: !opts.out && !opts.splitDir,
        maxContextChars: opts.maxContextChars,
        compactedExercises: 0,
        domains: {},
    };

    const allVerifiedRows = [];
    const allDemoRecords = [];

    if (opts.domain === 'lean' || opts.domain === 'all') {
        const leanIsFile = fs.statSync(opts.leanDir).isFile();
        let extracted;
        if (leanIsFile) {
            const realLeanFile = fs.realpathSync(opts.leanDir);
            const realLeanProject = fs.realpathSync(opts.leanProject);
            if (!/\.lean$/i.test(opts.leanDir) || !/\.lean$/i.test(realLeanFile)) {
                throw new Error(`Single-file --lean-dir must end with .lean, got "${opts.leanDir}".`);
            }
            const relPath = path.relative(realLeanProject, realLeanFile).replace(/\\/g, '/');
            if (relPath === '' || relPath === '..' || relPath.startsWith('../') || path.isAbsolute(relPath)) {
                throw new Error(`Single-file --lean-dir "${opts.leanDir}" must reside inside --lean-project "${opts.leanProject}".`);
            }
            extracted = limitExtracted(
                extractLeanExercisesFromSource(fs.readFileSync(realLeanFile, 'utf8'), {
                    relPath,
                    privacyScope: 'local',
                    maxContextChars: opts.maxContextChars,
                }),
                opts.limit
            );
        } else {
            extracted = extractLeanExercisesFromDir(opts.leanDir, {
                baseDir: opts.leanProject,
                privacyScope: 'local',
                limitParents: opts.limit,
                maxContextChars: opts.maxContextChars,
            });
        }
        report.compactedExercises += extracted.exercises.filter((e) => e.contextCompacted).length;
        const stats = {
            filesScanned: extracted.filesScanned,
            parents: extracted.parents.length,
            exercises: extracted.exercises.length,
            byFormat: countByFormat(extracted.exercises),
            verified: 0,
            failed: 0,
            failureReasons: {},
        };

        if (opts.verifyReference) {
            for (const ex of extracted.exercises) {
                const candidate = ex.format === 'whole' ? ex.referenceSolution : ex.referenceAnswer;
                const ver = verifyLeanCandidate(ex, candidate, { projectRoot: opts.leanProject });
                if (ver.ok) {
                    stats.verified++;
                    allDemoRecords.push({ exerciseId: ex.exerciseId, solution: ex.referenceSolution, ex, ver });
                } else {
                    stats.failed++;
                    const r = ver.reason || 'unknown';
                    stats.failureReasons[r] = (stats.failureReasons[r] || 0) + 1;
                }
            }
        } else {
            for (const ex of extracted.exercises) {
                allDemoRecords.push({ exerciseId: ex.exerciseId, solution: ex.referenceSolution, ex, ver: { ok: false, verifier: 'lean4' } });
            }
        }
        report.domains.lean = stats;
    }

    if (opts.domain === 'jsts' || opts.domain === 'all') {
        const jstsIsFile = fs.statSync(opts.jstsDir).isFile();
        let extracted;
        if (jstsIsFile) {
            const realJsFile = fs.realpathSync(opts.jstsDir);
            const isValidJsTs = (p) => /\.(?:js|mjs|cjs|ts|mts|cts)$/i.test(p) && !/\.d\.(?:ts|mts|cts)$/i.test(p);
            if (!isValidJsTs(opts.jstsDir) || !isValidJsTs(realJsFile)) {
                throw new Error(`Single-file --jsts-dir must be a non-declaration JS/TS file, got "${opts.jstsDir}".`);
            }
            extracted = limitExtracted(
                extractJsTsExercisesFromSource(fs.readFileSync(realJsFile, 'utf8'), {
                    relPath: path.basename(realJsFile),
                    privacyScope: 'portable',
                    maxContextChars: opts.maxContextChars,
                }),
                opts.limit
            );
        } else {
            extracted = extractJsTsExercisesFromDir(opts.jstsDir, {
                baseDir: opts.jstsDir,
                privacyScope: 'portable',
                limitParents: opts.limit,
                maxContextChars: opts.maxContextChars,
            });
        }
        report.compactedExercises += extracted.exercises.filter((e) => e.contextCompacted).length;
        const stats = {
            filesScanned: extracted.filesScanned,
            parents: extracted.parents.length,
            exercises: extracted.exercises.length,
            byFormat: countByFormat(extracted.exercises),
            verified: 0,
            failed: 0,
            failureReasons: {},
        };

        if (opts.verifyReference) {
            for (const ex of extracted.exercises) {
                const candidate = ex.format === 'whole' ? ex.referenceSolution : ex.referenceAnswer;
                const ver = verifyJsTsCandidate(ex, candidate, { relPath: ex.relPath });
                if (ver.ok) {
                    stats.verified++;
                    allDemoRecords.push({ exerciseId: ex.exerciseId, solution: ex.referenceSolution, ex, ver });
                } else {
                    stats.failed++;
                    const r = ver.reason || 'unknown';
                    stats.failureReasons[r] = (stats.failureReasons[r] || 0) + 1;
                }
            }
        } else {
            for (const ex of extracted.exercises) {
                allDemoRecords.push({ exerciseId: ex.exerciseId, solution: ex.referenceSolution, ex, ver: { ok: false, verifier: 'jsts-syntax' } });
            }
        }
        report.domains.jsts = stats;
    }

    const dedup = deduplicateDemonstrations(allDemoRecords);
    report.dedup = {
        input: allDemoRecords.length,
        unique: dedup.unique.length,
        droppedDuplicates: dedup.droppedDuplicates,
        multiSolutionExerciseCount: dedup.multiSolutionExerciseCount,
    };

    const writingOutput = Boolean(opts.out || opts.splitDir);
    let downgradedCount = 0;
    for (const rec of dedup.unique) {
        const row = formatDemonstrationToChatMl(rec.ex, rec.ver, {
            teacherModel: 'reference',
            project: rec.ex.domain === 'lean' ? 'pascal-formal-kernel' : 'toolkit',
        });
        if (writingOutput && row.verification_status !== 'VERIFIED') {
            downgradedCount++;
            continue;
        }
        allVerifiedRows.push(row);
    }
    if (downgradedCount > 0) {
        report.downgradedSkipped = downgradedCount;
    }

    let computedSplits = null;
    if (opts.splitSummary || opts.out || opts.splitDir) {
        computedSplits = splitByParentGroup(allVerifiedRows, {
            valRatio: 0.1,
            testRatio: 0.1,
            groupBy: 'file',
            seed: opts.seed,
        });
        const check = assertZeroParentLeakage(computedSplits, { groupBy: 'file' });
        report.splits = {
            groupBy: 'file',
            seed: opts.seed,
            counts: check.counts,
            uniqueParents: check.uniqueParents,
            parentLeakage: 0,
        };
    }

    if (writingOutput && allVerifiedRows.length === 0) {
        throw new Error('No verified demonstrations produced; refusing to write an empty dataset.');
    }

    const includesLean = opts.domain === 'lean' || opts.domain === 'all';
    const hasLocal = includesLean || allVerifiedRows.some((r) => r.privacy_scope === 'local' || r.domain === 'lean');
    const privacyScope = hasLocal ? 'local' : 'portable';

    const splitFileName = (splitName) => (privacyScope === 'local'
        ? `verified_exercises_${splitName}_local.jsonl`
        : `verified_exercises_jsts_${splitName}.jsonl`);
    const manifestFileName = privacyScope === 'local'
        ? 'verified_exercises_manifest_local.json'
        : 'verified_exercises_jsts_manifest.json';

    // Preflight ALL output destinations before any write or stale-file unlink.
    const resolvedSplitDir = opts.splitDir ? path.resolve(opts.splitDir) : '';
    const reservedSplitPaths = resolvedSplitDir
        ? [
            path.join(resolvedSplitDir, splitFileName('train')),
            path.join(resolvedSplitDir, splitFileName('val')),
            path.join(resolvedSplitDir, splitFileName('test')),
            path.join(resolvedSplitDir, manifestFileName),
        ]
        : [];

    if (opts.out) {
        const outLex = path.resolve(opts.out);
        const outSt = fs.lstatSync(outLex, { throwIfNoEntry: false });
        if (outSt && !outSt.isFile()) {
            throw new Error(`Refusing to overwrite non-file destination: ${outLex}`);
        }
    }

    if (resolvedSplitDir) {
        const dirSt = fs.lstatSync(resolvedSplitDir, { throwIfNoEntry: false });
        if (dirSt && !dirSt.isDirectory()) {
            throw new Error(`Refusing to write splits into non-directory path: ${resolvedSplitDir}`);
        }
        const realSplitDir = resolveCanonicalPath(resolvedSplitDir);
        const normLex = `${resolvedSplitDir.replace(/\\/g, '/')}/`;
        const normReal = `${realSplitDir.replace(/\\/g, '/')}/`;
        if (privacyScope === 'local' && (/\/public\//i.test(normLex) || /\/public\//i.test(normReal))) {
            throw new Error(`Refusing to write local/proprietary dataset inside public directory: ${resolvedSplitDir}`);
        }
        for (const r of reservedSplitPaths) {
            const rSt = fs.lstatSync(r, { throwIfNoEntry: false });
            if (rSt && !rSt.isFile()) {
                throw new Error(`Refusing to modify non-file split destination: ${r}`);
            }
        }
    }

    if (opts.out && resolvedSplitDir) {
        const outLex = path.resolve(opts.out);
        const outCanon = resolveCanonicalPath(outLex);
        const realSplitDir = resolveCanonicalPath(resolvedSplitDir);
        if (
            outLex === resolvedSplitDir ||
            outCanon === realSplitDir ||
            resolvedSplitDir.startsWith(`${outLex}${path.sep}`) ||
            realSplitDir.startsWith(`${outCanon}${path.sep}`)
        ) {
            throw new Error(`Refusing to write --out colliding with --split-dir path: ${opts.out}`);
        }
        for (const r of reservedSplitPaths) {
            const rLex = path.resolve(r);
            const rCanon = resolveCanonicalPath(rLex);
            if (
                outLex === rLex ||
                outCanon === rCanon ||
                outLex.startsWith(`${rLex}${path.sep}`) ||
                outCanon.startsWith(`${rCanon}${path.sep}`)
            ) {
                throw new Error(`Refusing to write --out colliding with a --split-dir output path: ${opts.out}`);
            }
        }
    }

    if (opts.out) {
        const written = writeVerifiedDatasetJsonl(opts.out, allVerifiedRows, { privacyScope });
        report.output = written;
    }

    if (resolvedSplitDir) {
        report.splitOutputs = {};
        for (const splitName of ['train', 'val', 'test']) {
            const rows = computedSplits[splitName] || [];
            const fileName = splitFileName(splitName);
            const targetPath = path.join(resolvedSplitDir, fileName);
            if (rows.length === 0) {
                const st = fs.lstatSync(targetPath, { throwIfNoEntry: false });
                if (st?.isSymbolicLink()) {
                    throw new Error(`Refusing to remove symlink split file: ${targetPath}`);
                }
                const removedStale = Boolean(st?.isFile());
                if (removedStale) {
                    fs.unlinkSync(targetPath);
                }
                report.splitOutputs[splitName] = { written: 0, skipped: true, removedStale };
                continue;
            }
            const written = writeVerifiedDatasetJsonl(targetPath, rows, { privacyScope });
            const sha256 = crypto.createHash('sha256').update(fs.readFileSync(written.outPath)).digest('hex');
            report.splitOutputs[splitName] = privacyScope === 'portable'
                ? { fileName, written: written.written, mode: written.mode, privacyScope: written.privacyScope, sha256 }
                : { ...written, sha256 };
        }

        const manifestMode = privacyScope === 'local' ? 0o600 : 0o644;
        const manifestData = {
            generatedAt: new Date().toISOString(),
            seed: opts.seed,
            domain: opts.domain,
            privacyScope,
            maxContextChars: opts.maxContextChars,
            compactedExercises: report.compactedExercises,
            domains: report.domains,
            dedup: report.dedup,
            ...(downgradedCount > 0 ? { downgradedSkipped: downgradedCount } : {}),
            splits: report.splits,
            files: report.splitOutputs,
        };
        report.manifest = writeAtomicJsonFile(path.join(resolvedSplitDir, manifestFileName), manifestData, manifestMode);
    }

    if (opts.json) {
        console.log(JSON.stringify(report, null, 2));
    } else {
        console.log('Riemann-8K Verified Exercise Miner Summary');
        for (const [dom, s] of Object.entries(report.domains)) {
            console.log(`  [${dom}] files=${s.filesScanned} parents=${s.parents} exercises=${s.exercises} verified=${s.verified} failed=${s.failed} formats=${JSON.stringify(s.byFormat)}`);
        }
        console.log(`  [dedup] unique=${report.dedup.unique}/${report.dedup.input} dropped=${report.dedup.droppedDuplicates}`);
        if (report.splits) {
            console.log(`  [splits] groupBy=${report.splits.groupBy} counts=${JSON.stringify(report.splits.counts)} uniqueParents=${JSON.stringify(report.splits.uniqueParents)} leakage=${report.splits.parentLeakage}`);
        }
        if (report.output) {
            console.log(`  [out] wrote ${report.output.written} rows to ${report.output.outPath}`);
        }
        if (report.splitOutputs) {
            for (const [splitName, info] of Object.entries(report.splitOutputs)) {
                console.log(info.skipped
                    ? `  [split:${splitName}] skipped (0 rows)`
                    : `  [split:${splitName}] wrote ${info.written} rows to ${info.outPath ?? info.fileName}`);
            }
        }
        if (report.manifest) {
            console.log(`  [manifest] ${report.manifest.outPath}`);
        }
    }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    main();
}
