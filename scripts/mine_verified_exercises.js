#!/usr/bin/env node
/**
 * @file mine_verified_exercises.js
 * @description CLI driver for the Riemann-8K Verifier-Gated Exercise Miner.
 * Defaults to a `$0` dry-run against homelab Lean 4 (`pascal-formal-kernel`) and JS/TS (`lib/`)
 * targets without modifying any source repository.
 */

import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    extractLeanExercisesFromDir,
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
        verifyReference: false,
        out: '',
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
            opts.limit = Number.parseInt(raw, 10);
        } else if (arg === '--verify-reference') opts.verifyReference = true;
        else if (arg === '--out') opts.out = path.resolve(requireFlagValue(argv, i++, arg));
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
    return opts;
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
        dryRun: !opts.out,
        domains: {},
    };

    const allVerifiedRows = [];
    const allDemoRecords = [];

    if (opts.domain === 'lean' || opts.domain === 'all') {
        const extracted = extractLeanExercisesFromDir(opts.leanDir, {
            baseDir: opts.leanProject,
            privacyScope: 'local',
            limitParents: opts.limit,
        });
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
        const extracted = extractJsTsExercisesFromDir(opts.jstsDir, {
            baseDir: opts.jstsDir,
            privacyScope: 'portable',
            limitParents: opts.limit,
        });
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

    let downgradedCount = 0;
    for (const rec of dedup.unique) {
        const row = formatDemonstrationToChatMl(rec.ex, rec.ver, {
            teacherModel: 'reference',
            project: rec.ex.domain === 'lean' ? 'pascal-formal-kernel' : 'toolkit',
        });
        if (opts.out && row.verification_status !== 'VERIFIED') {
            downgradedCount++;
            continue;
        }
        allVerifiedRows.push(row);
    }
    if (downgradedCount > 0) {
        report.downgradedSkipped = downgradedCount;
    }

    if (opts.splitSummary || opts.out) {
        const splits = splitByParentGroup(allVerifiedRows, { valRatio: 0.1, testRatio: 0.1, groupBy: 'file' });
        const check = assertZeroParentLeakage(splits, { groupBy: 'file' });
        report.splits = {
            groupBy: 'file',
            counts: check.counts,
            uniqueParents: check.uniqueParents,
            parentLeakage: 0,
        };
    }

    if (opts.out) {
        if (allVerifiedRows.length === 0) {
            throw new Error('No verified demonstrations produced; refusing to overwrite --out with an empty dataset.');
        }
        const includesLean = opts.domain === 'lean' || opts.domain === 'all';
        const hasLocal = includesLean || allVerifiedRows.some((r) => r.privacy_scope === 'local' || r.domain === 'lean');
        const privacyScope = hasLocal ? 'local' : 'portable';
        const written = writeVerifiedDatasetJsonl(opts.out, allVerifiedRows, { privacyScope });
        report.output = written;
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
    }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    main();
}
