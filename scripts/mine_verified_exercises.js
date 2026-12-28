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
        if (arg === '--domain' && argv[i + 1]) opts.domain = argv[++i];
        else if (arg === '--lean-dir' && argv[i + 1]) opts.leanDir = path.resolve(argv[++i]);
        else if (arg === '--lean-project' && argv[i + 1]) opts.leanProject = path.resolve(argv[++i]);
        else if (arg === '--jsts-dir' && argv[i + 1]) opts.jstsDir = path.resolve(argv[++i]);
        else if (arg === '--limit' && argv[i + 1]) opts.limit = Math.max(1, Number.parseInt(argv[++i], 10) || 10);
        else if (arg === '--verify-reference') opts.verifyReference = true;
        else if (arg === '--out' && argv[i + 1]) opts.out = path.resolve(argv[++i]);
        else if (arg === '--split-summary') opts.splitSummary = true;
        else if (arg === '--json') opts.json = true;
    }

    if (!['lean', 'jsts', 'all'].includes(opts.domain)) {
        throw new Error(`Invalid --domain "${opts.domain}". Expected lean | jsts | all.`);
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

    for (const rec of dedup.unique) {
        allVerifiedRows.push(
            formatDemonstrationToChatMl(rec.ex, rec.ver, {
                teacherModel: 'reference',
                project: rec.ex.domain === 'lean' ? 'pascal-formal-kernel' : 'toolkit',
            })
        );
    }

    if (opts.splitSummary || opts.out) {
        const splits = splitByParentGroup(allVerifiedRows, { valRatio: 0.1, testRatio: 0.1 });
        const check = assertZeroParentLeakage(splits);
        report.splits = {
            counts: check.counts,
            uniqueParents: check.uniqueParents,
            parentLeakage: 0,
        };
    }

    if (opts.out) {
        const hasLocal = allVerifiedRows.some((r) => r.privacy_scope === 'local');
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
            console.log(`  [splits] counts=${JSON.stringify(report.splits.counts)} uniqueParents=${JSON.stringify(report.splits.uniqueParents)} leakage=${report.splits.parentLeakage}`);
        }
        if (report.output) {
            console.log(`  [out] wrote ${report.output.written} rows to ${report.output.outPath}`);
        }
    }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    main();
}
