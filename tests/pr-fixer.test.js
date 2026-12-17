import assert from 'node:assert/strict';
import { execFile, execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { promisify } from 'node:util';

import { openReviewStateDb } from '../src/pr-reviewer.js';
import { recordPrReviewMemory, getPrDossier } from '../src/pr-memory.js';
import {
    resolveFixerApiUrl,
    parseRepoPathMap,
    resolveRepoWorkdir,
    buildStrippedExecEnv,
    compileProtectedMatchers,
    isFixPathAllowed,
    applySearchReplaceEdits,
    restoreOriginalFiles,
    discoverVerificationPlan,
    createIsolatedWorktree,
    resolveLocalImports,
    stagePrFixes,
    parseFixerCliArgs,
} from '../src/pr-fixer.js';

const execFileAsync = promisify(execFile);

function createTempGitRepo(files = {}) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-pr-fixer-repo-'));
    execFileSync('git', ['init', '-q', dir]);
    execFileSync('git', ['-C', dir, 'config', 'user.name', 'Test User']);
    execFileSync('git', ['-C', dir, 'config', 'user.email', 'test@example.com']);
    for (const [rel, content] of Object.entries(files)) {
        const abs = path.join(dir, rel);
        fs.mkdirSync(path.dirname(abs), { recursive: true });
        fs.writeFileSync(abs, content, 'utf8');
    }
    execFileSync('git', ['-C', dir, 'add', '.']);
    execFileSync('git', ['-C', dir, 'commit', '-q', '-m', 'Initial commit']);
    const headSha = execFileSync('git', ['-C', dir, 'rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
    return { dir, headSha };
}

test('parseRepoPathMap and resolveRepoWorkdir validate mappings, traversal, and .git presence', (t) => {
    const { dir } = createTempGitRepo({ 'README.md': '# test\n' });
    const notGit = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-not-git-'));
    t.after(() => {
        fs.rmSync(dir, { recursive: true, force: true });
        fs.rmSync(notGit, { recursive: true, force: true });
    });

    const map = parseRepoPathMap(`Acme/Platform=${dir}, Bad/../Slug=${dir}, Relative/Path=relative/dir, Traversal/Dir=/tmp/../etc`);
    assert.equal(map.size, 1);
    assert.equal(resolveRepoWorkdir({ repoSlug: 'acme/platform', repoPathMap: map }), fs.realpathSync(dir));

    assert.throws(() => resolveRepoWorkdir({ repoSlug: 'Acme/Other', repoPathMap: map }), /Missing or invalid/);
    assert.throws(() => resolveRepoWorkdir({ repoSlug: 'Acme/Platform', workdir: notGit }), /missing \.git/);
    assert.throws(() => resolveRepoWorkdir({ repoSlug: 'Acme/Platform', workdir: '/tmp/../etc' }), /Missing or invalid/);
});

test('buildStrippedExecEnv strips credentials while keeping safe runtime keys', () => {
    const stripped = buildStrippedExecEnv({
        PATH: '/usr/local/bin:/usr/bin',
        HOME: '/home/tester',
        LANG: 'en_US.UTF-8',
        NODE_ENV: 'test',
        GITHUB_TOKEN: 'ghp_secret',
        GH_TOKEN: 'ghp_secret2',
        GEMINI_API_KEY: ['AIza', 'Sy', 'FakeTestKey', '0'.repeat(22)].join(''),
        DATABASE_URL: 'postgresql://user:pass@host/db',
        SSH_AUTH_SOCK: '/tmp/ssh.sock',
    });

    assert.equal(stripped.GITHUB_TOKEN, undefined);
    assert.equal(stripped.GH_TOKEN, undefined);
    assert.equal(stripped.GEMINI_API_KEY, undefined);
    assert.equal(stripped.DATABASE_URL, undefined);
    assert.equal(stripped.SSH_AUTH_SOCK, undefined);
    assert.equal(stripped.HOME, '/home/tester');
    assert.equal(stripped.NODE_ENV, 'test');
    assert.ok(stripped.PATH.includes('/home/tester/.bun/bin'));
});

test('isFixPathAllowed and applySearchReplaceEdits enforce paths, uniqueness, secrets, and rollback', (t) => {
    const worktreeDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-edits-'));
    t.after(() => fs.rmSync(worktreeDir, { recursive: true, force: true }));

    fs.mkdirSync(path.join(worktreeDir, 'packages/math/src'), { recursive: true });
    fs.mkdirSync(path.join(worktreeDir, 'packages/math/tests'), { recursive: true });
    fs.mkdirSync(path.join(worktreeDir, '.github/workflows'), { recursive: true });
    fs.writeFileSync(path.join(worktreeDir, 'packages/math/src/calc.js'), 'export function div(a, b) {\n  return a / b;\n}\n// dup\n// dup\n', 'utf8');
    fs.writeFileSync(path.join(worktreeDir, 'packages/math/tests/calc.test.js'), 'import { div } from "../src/calc.js";\n', 'utf8');
    fs.writeFileSync(path.join(worktreeDir, 'SHA256SUMS'), 'abc calc.js\n', 'utf8');
    fs.writeFileSync(path.join(worktreeDir, '.env'), 'SECRET=1\n', 'utf8');
    fs.writeFileSync(path.join(worktreeDir, '.github/workflows/ci.yml'), 'name: CI\n', 'utf8');

    const protectedMatchers = compileProtectedMatchers(['**/SHA256SUMS']);
    const allowedFiles = new Set(['packages/math/src/calc.js']);

    assert.equal(isFixPathAllowed({ relPath: 'packages/math/src/calc.js', worktreeDir, protectedMatchers, allowedFiles }), true);
    assert.equal(isFixPathAllowed({ relPath: 'packages/math/tests/calc.test.js', worktreeDir, protectedMatchers, allowedFiles }), true);
    assert.equal(isFixPathAllowed({ relPath: 'SHA256SUMS', worktreeDir, protectedMatchers, allowedFiles }), false);
    assert.equal(isFixPathAllowed({ relPath: '.env', worktreeDir, protectedMatchers, allowedFiles }), false);
    assert.equal(isFixPathAllowed({ relPath: '.github/workflows/ci.yml', worktreeDir, protectedMatchers, allowedFiles }), false);
    assert.equal(isFixPathAllowed({ relPath: '../outside.js', worktreeDir, protectedMatchers, allowedFiles }), false);

    // Duplicate search rejected without modifying file
    assert.throws(
        () => applySearchReplaceEdits({
            worktreeDir,
            protectedMatchers,
            allowedFiles,
            edits: [{ file: 'packages/math/src/calc.js', search: '// dup', replace: '// once' }],
        }),
        /multiple locations/
    );

    // Secret / private LAN IP rejected
    const fakeSecret = `ghp_${'X'.repeat(30)}`;
    assert.throws(
        () => applySearchReplaceEdits({
            worktreeDir,
            protectedMatchers,
            allowedFiles,
            edits: [{ file: 'packages/math/src/calc.js', search: '  return a / b;', replace: `  return "${fakeSecret}";` }],
        }),
        /sensitive/
    );
    assert.throws(
        () => applySearchReplaceEdits({
            worktreeDir,
            protectedMatchers,
            allowedFiles,
            edits: [{ file: 'packages/math/src/calc.js', search: '  return a / b;', replace: '  return "http://192.168.1.50";' }],
        }),
        /sensitive/
    );

    // Valid unique edit + atomic restore
    const applied = applySearchReplaceEdits({
        worktreeDir,
        protectedMatchers,
        allowedFiles,
        edits: [{ file: 'packages/math/src/calc.js', search: '  return a / b;', replace: '  if (b === 0) return 0;\n  return a / b;' }],
    });
    assert.deepEqual(applied.appliedFiles, ['packages/math/src/calc.js']);
    assert.match(fs.readFileSync(path.join(worktreeDir, 'packages/math/src/calc.js'), 'utf8'), /if \(b === 0\) return 0;/);

    restoreOriginalFiles(applied.originals);
    assert.doesNotMatch(fs.readFileSync(path.join(worktreeDir, 'packages/math/src/calc.js'), 'utf8'), /if \(b === 0\)/);
});

test('discoverVerificationPlan discovers syntax checks, package scripts, root workspace fallbacks, and explicit scripts', (t) => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-verify-plan-'));
    t.after(() => fs.rmSync(root, { recursive: true, force: true }));

    fs.writeFileSync(
        path.join(root, 'package.json'),
        JSON.stringify({
            name: 'mono',
            scripts: {
                'test:structural': 'echo structural',
                'test:core': 'echo core',
            },
        }),
        'utf8'
    );
    fs.writeFileSync(path.join(root, 'bun.lock'), '', 'utf8');
    fs.mkdirSync(path.join(root, 'packages/pkg-a/src'), { recursive: true });
    fs.writeFileSync(
        path.join(root, 'packages/pkg-a/package.json'),
        JSON.stringify({ name: 'pkg-a', scripts: { typecheck: 'tsc --noEmit', test: 'node --test' } }),
        'utf8'
    );
    fs.writeFileSync(path.join(root, 'packages/pkg-a/src/a.js'), 'export const a = 1;\n', 'utf8');

    fs.mkdirSync(path.join(root, 'packages/pascal-plugin-structural/src'), { recursive: true });
    fs.writeFileSync(path.join(root, 'packages/pascal-plugin-structural/src/frame.ts'), 'export const x = 1;\n', 'utf8');

    const pkgPlan = discoverVerificationPlan({
        worktreeDir: root,
        editedFiles: ['packages/pkg-a/src/a.js'],
        hasBun: true,
    });
    assert.deepEqual(
        pkgPlan.map((c) => c.label),
        ['syntax:packages/pkg-a/src/a.js', 'pkg:packages/pkg-a:typecheck', 'pkg:packages/pkg-a:test']
    );
    assert.equal(pkgPlan[1].cmd, 'bun');

    const fallbackPlan = discoverVerificationPlan({
        worktreeDir: root,
        editedFiles: ['packages/pascal-plugin-structural/src/frame.ts'],
        hasBun: false,
    });
    assert.deepEqual(fallbackPlan.map((c) => c.label), ['root:test:structural']);
    assert.equal(fallbackPlan[0].cmd, 'npm');

    const explicitPlan = discoverVerificationPlan({
        worktreeDir: root,
        editedFiles: ['packages/pkg-a/src/a.js'],
        explicitVerifyScript: 'test:core',
        hasBun: false,
    });
    assert.deepEqual(explicitPlan.map((c) => c.label), ['syntax:packages/pkg-a/src/a.js', 'script:test:core']);

    assert.throws(
        () => discoverVerificationPlan({ worktreeDir: root, editedFiles: [], explicitVerifyScript: 'bad;rm -rf' }),
        /Invalid verification script/
    );
    assert.throws(
        () => discoverVerificationPlan({ worktreeDir: root, editedFiles: [], explicitVerifyScript: 'missing:script' }),
        /not found in root package\.json/
    );
});

test('stagePrFixes runs in isolated worktree, retries failed verification, stages valid patch, preserves dirty checkout, and cleans worktree', async (t) => {
    const pkgFile = 'packages/math/src/calc.js';
    const testFile = 'packages/math/src/calc.test.js';
    const { dir: repoDir, headSha } = createTempGitRepo({
        'package.json': JSON.stringify({ name: 'test-mono', private: true, type: 'module' }),
        'packages/math/package.json': JSON.stringify({
            name: '@acme/math',
            type: 'module',
            scripts: { test: 'node --test src/calc.test.js' },
        }),
        [pkgFile]: 'export function divide(a, b) {\n  return a / b;\n}\n',
        [testFile]: [
            "import assert from 'node:assert/strict';",
            "import test from 'node:test';",
            "import { divide } from './calc.js';",
            "test('divide returns finite or null on zero', () => {",
            '  assert.equal(divide(6, 2), 3);',
            '  assert.equal(divide(6, 0), null);',
            '});',
            '',
        ].join('\n'),
    });
    const stagedDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-staged-'));
    t.after(() => {
        fs.rmSync(repoDir, { recursive: true, force: true });
        fs.rmSync(stagedDir, { recursive: true, force: true });
    });

    // Simulate user having dirty uncommitted edits in their active checkout
    const dirtyContent = '// dirty local edit by developer\nexport function divide(a, b) {\n  return a / b;\n}\n';
    fs.writeFileSync(path.join(repoDir, pkgFile), dirtyContent, 'utf8');

    const stateDb = openReviewStateDb(':memory:');
    try {
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 88,
            headSha,
            audit: {
                verdict: 'CHANGES_REQUESTED',
                findings: [
                    {
                        severity: 'WARNING',
                        file: pkgFile,
                        line: 2,
                        rule: 'DIV-ZERO',
                        description: 'divide(a, 0) returns Infinity instead of null',
                        trigger: 'divide(6, 0)',
                    },
                ],
                coverage: { skipped: [], unlistedFiles: 0 },
            },
        });

        let llmAttempt = 0;
        const seenPrompts = [];
        const res = await stagePrFixes({
            repoSlug: 'Acme/Platform',
            prNumber: 88,
            workdir: repoDir,
            stateDb,
            stagedDir,
            chatJsonFn: async (system, prompt, config) => {
                assert.equal(typeof system, 'string');
                assert.equal(typeof prompt, 'string');
                assert.equal(config.provider, 'ollama');
                assert.equal(config.maxTokens, 6144);
                assert.equal(config.timeout, 120_000);
                llmAttempt++;
                seenPrompts.push(prompt);
                if (llmAttempt === 1) {
                    // Bad fix: returns 0 instead of null so calc.test.js fails
                    return {
                        canFix: true,
                        summary: 'Return 0 on zero divisor',
                        edits: [{ file: pkgFile, search: '  return a / b;', replace: '  if (b === 0) return 0;\n  return a / b;' }],
                    };
                }
                // Good fix on retry after seeing test failure
                return {
                    canFix: true,
                    summary: 'Return null when b === 0',
                    edits: [{ file: pkgFile, search: '  return a / b;', replace: '  if (b === 0) return null;\n  return a / b;' }],
                };
            },
        });

        assert.equal(res.ok, true);
        assert.equal(llmAttempt, 2);
        assert.match(seenPrompts[1], /Previous Attempt Failure Output:/);
        assert.equal(res.data.verifiedCount, 1);
        assert.equal(res.data.failedCount, 0);
        assert.ok(res.data.patchPath && fs.existsSync(res.data.patchPath));
        assert.ok(res.data.receiptPath && fs.existsSync(res.data.receiptPath));

        // User's dirty main checkout was never touched
        assert.equal(fs.readFileSync(path.join(repoDir, pkgFile), 'utf8'), dirtyContent);

        // Worktree was completely cleaned up
        const wtList = execFileSync('git', ['-C', repoDir, 'worktree', 'list', '--porcelain'], { encoding: 'utf8' });
        assert.equal(wtList.trim().split('\n\n').length, 1);

        // Patch cleanly applies to headSha in a fresh reset check
        execFileSync('git', ['-C', repoDir, 'checkout', '--', pkgFile]);
        execFileSync('git', ['-C', repoDir, 'apply', '--check', res.data.patchPath]);

        // Dossier updated with staged patch metadata
        const dossier = getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 88 });
        assert.equal(dossier.findings[0].suggestedFix.stagedVerified, true);
        assert.equal(dossier.findings[0].suggestedFix.stagedPatchPath, res.data.patchPath);
    } finally {
        stateDb.close();
    }
});

test('stagePrFixes rolls back on exhausted verification failures and rejects protected/secret edits', async (t) => {
    const pkgFile = 'packages/math/src/calc.js';
    const { dir: repoDir, headSha } = createTempGitRepo({
        'package.json': JSON.stringify({ name: 'test-mono', private: true, type: 'module' }),
        'SHA256SUMS': '1234 calc.js\n',
        'packages/math/package.json': JSON.stringify({
            name: '@acme/math',
            type: 'module',
            scripts: { test: 'node -e "process.exit(1)"' },
        }),
        [pkgFile]: 'export function calc(x) {\n  return x;\n}\n',
    });
    const stagedDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-staged-fail-'));
    t.after(() => {
        fs.rmSync(repoDir, { recursive: true, force: true });
        fs.rmSync(stagedDir, { recursive: true, force: true });
    });

    const stateDb = openReviewStateDb(':memory:');
    try {
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 89,
            headSha,
            audit: {
                verdict: 'CHANGES_REQUESTED',
                findings: [
                    { severity: 'WARNING', file: pkgFile, line: 2, rule: 'BAD-MATH', description: 'Bad calc', trigger: 'calc(0)' },
                ],
                coverage: { skipped: [], unlistedFiles: 0 },
            },
        });

        // 1. Failing tests exhaust retries -> patchPath null, verifiedCount 0
        const failRes = await stagePrFixes({
            repoSlug: 'Acme/Platform',
            prNumber: 89,
            workdir: repoDir,
            stateDb,
            stagedDir,
            maxRetries: 1,
            chatJsonFn: async (system, prompt, config) => {
                assert.equal(typeof system, 'string');
                assert.equal(typeof prompt, 'string');
                assert.equal(config.provider, 'ollama');
                assert.equal(config.maxTokens, 6144);
                assert.equal(config.timeout, 120_000);
                return {
                    canFix: true,
                    summary: 'Try fix',
                    edits: [{ file: pkgFile, search: '  return x;', replace: '  return x + 1;' }],
                };
            },
        });
        assert.equal(failRes.ok, true);
        assert.equal(failRes.data.verifiedCount, 0);
        assert.equal(failRes.data.failedCount, 1);
        assert.equal(failRes.data.patchPath, null);

        // 2. Protected-file edit attempt -> rejected cleanly
        const protRes = await stagePrFixes({
            repoSlug: 'Acme/Platform',
            prNumber: 89,
            workdir: repoDir,
            stateDb,
            stagedDir,
            maxRetries: 1,
            chatJsonFn: async (system, prompt, config) => {
                assert.equal(typeof system, 'string');
                assert.equal(typeof prompt, 'string');
                assert.equal(config.provider, 'ollama');
                assert.equal(config.maxTokens, 6144);
                assert.equal(config.timeout, 120_000);
                return {
                    canFix: true,
                    summary: 'Edit SHA256SUMS',
                    edits: [{ file: 'SHA256SUMS', search: '1234 calc.js', replace: '5678 calc.js' }],
                };
            },
        });
        assert.equal(protRes.data.verifiedCount, 0);
        assert.equal(protRes.data.failedCount, 1);
        assert.match(protRes.data.results[0].reason, /Disallowed|out-of-scope/);
    } finally {
        stateDb.close();
    }
});

test('parseFixerCliArgs enforces required flags and bounds', () => {
    const valid = parseFixerCliArgs([
        '--repo', 'Acme/Platform',
        '--pr', '52',
        '--workdir', '/tmp/repo',
        '--verify-script', 'test:core',
        '--max-findings', '2',
        '--max-retries', '3',
        '--dry-run',
    ]);
    assert.equal(valid.repo, 'Acme/Platform');
    assert.equal(valid.pr, '52');
    assert.equal(valid['dry-run'], true);

    assert.throws(() => parseFixerCliArgs(['--pr', '52']), /--repo/);
    assert.throws(() => parseFixerCliArgs(['--repo', 'Acme/Platform', '--pr', '0']), /--pr/);
    assert.throws(() => parseFixerCliArgs(['--repo', 'Acme/Platform', '--pr', '52', '--max-findings', '7']), /1 and 6/);
    assert.throws(() => parseFixerCliArgs(['--repo', 'Acme/Platform', '--pr', '52', '--max-retries', '4']), /1 and 3/);
    assert.throws(() => parseFixerCliArgs(['--repo', 'Acme/Platform', '--pr', '52', '--verify-script', 'bad;cmd']), /invalid characters/);
});

test('resolveFixerApiUrl prioritizes explicit env, reads .env.inference fallback, and defaults to 127.0.0.1:18080', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-env-inf-'));
    const envFile = path.join(tmpDir, '.env.inference');
    fs.writeFileSync(envFile, 'KRUSCH_INFERENCE_QWEN_URL=http://127.0.0.1:19999\n', 'utf8');
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    assert.equal(
        resolveFixerApiUrl({ LLAMA_SECOND_CHAIR_URL: 'http://127.0.0.1:18888' }, envFile),
        'http://127.0.0.1:18888/v1/chat/completions'
    );
    assert.equal(
        resolveFixerApiUrl({}, envFile),
        'http://127.0.0.1:19999/v1/chat/completions'
    );
    assert.equal(
        resolveFixerApiUrl({}, path.join(tmpDir, 'nonexistent.env')),
        'http://127.0.0.1:18080/v1/chat/completions'
    );
});

test('stagePrFixes centers prompt window around finding.line in large files (>35 KB)', async (t) => {
    const paddingLines = Array.from({ length: 650 }, (_, i) => `// padding line ${i + 1}: ${'x'.repeat(50)}`);
    const targetIdx = paddingLines.length + 1; // 1-based line number of buggy line
    const bigFile = 'src/big.js';
    const content = [
        ...paddingLines,
        'export function targetFn(v) {',
        '  return v.value;',
        '}',
        '',
    ].join('\n');
    assert.ok(content.length > 35_000);

    const { dir: repoDir, headSha } = createTempGitRepo({
        'package.json': JSON.stringify({ name: 'big-repo', private: true, type: 'module' }),
        [bigFile]: content,
    });
    const stagedDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-staged-big-'));
    t.after(() => {
        fs.rmSync(repoDir, { recursive: true, force: true });
        fs.rmSync(stagedDir, { recursive: true, force: true });
    });

    const stateDb = openReviewStateDb(':memory:');
    try {
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 90,
            headSha,
            audit: {
                verdict: 'CHANGES_REQUESTED',
                findings: [{
                    severity: 'WARNING',
                    file: bigFile,
                    line: targetIdx + 1,
                    rule: 'NULL-DEREF',
                    description: 'Missing optional chaining on v',
                    trigger: 'targetFn(null)',
                }],
            },
        });

        let capturedPrompt = '';
        const res = await stagePrFixes({
            repoSlug: 'Acme/Platform',
            prNumber: 90,
            workdir: repoDir,
            stateDb,
            stagedDir,
            skipTests: true,
            dryRun: true,
            chatJsonFn: async (_sys, prompt) => {
                capturedPrompt = prompt;
                return {
                    canFix: true,
                    summary: 'Add nullish fallback',
                    edits: [{ file: bigFile, search: '  return v.value;', replace: '  return v?.value ?? null;' }],
                };
            },
        });

        assert.equal(res.ok, true);
        assert.equal(res.data.verifiedCount, 1);
        assert.match(capturedPrompt, /export function targetFn\(v\)/);
        assert.match(capturedPrompt, /return v\.value;/);
    } finally {
        stateDb.close();
    }
});

test('createIsolatedWorktree bootstraps Bun workspace offline with stripped env and restores lockfile on fallback', async (t) => {
    const { dir: repoDir, headSha } = createTempGitRepo({
        'package.json': JSON.stringify({ name: 'bun-mono', private: true }),
        'bun.lock': '{\n  "lockfileVersion": 1\n}\n',
    });
    t.after(() => fs.rmSync(repoDir, { recursive: true, force: true }));

    const bunCalls = [];
    const customExecFile = async (cmd, args, opts = {}) => {
        if (cmd === 'bun') {
            bunCalls.push({ args, opts });
            if (args.includes('--frozen-lockfile')) {
                throw new Error('Lockfile mismatch');
            }
            // Simulate bun mutating bun.lock during non-frozen offline install
            fs.writeFileSync(path.join(opts.cwd, 'bun.lock'), '{\n  "lockfileVersion": 99\n}\n', 'utf8');
            return { stdout: '', stderr: '' };
        }
        return execFileAsync(cmd, args, opts);
    };

    const wt = await createIsolatedWorktree({
        repoDir,
        prNumber: 54,
        headSha,
        execFileFn: customExecFile,
        hasBun: true,
    });

    try {
        assert.equal(bunCalls.length, 2);
        assert.deepEqual(bunCalls[0].args, ['install', '--offline', '--ignore-scripts', '--frozen-lockfile']);
        assert.deepEqual(bunCalls[1].args, ['install', '--offline', '--ignore-scripts']);
        assert.equal(bunCalls[0].opts.cwd, wt.worktreeDir);
        assert.equal(bunCalls[0].opts.env.GITHUB_TOKEN, undefined);
        // Verify tracked bun.lock was restored after non-frozen install
        assert.equal(fs.readFileSync(path.join(wt.worktreeDir, 'bun.lock'), 'utf8'), '{\n  "lockfileVersion": 1\n}\n');
    } finally {
        await wt.cleanup();
    }

    assert.equal(fs.existsSync(wt.worktreeDir), false);
    const wtList = execFileSync('git', ['-C', repoDir, 'worktree', 'list', '--porcelain'], { encoding: 'utf8' });
    assert.equal(wtList.trim().split('\n\n').length, 1);
});

test('resolveLocalImports resolves TS/ESM relative imports with priority and enforces read-only boundary in stagePrFixes', async (t) => {
    const indexContent = [
        "import { helper } from './helper.js';",
        "import { type BuildState } from './types.js';",
        "import { ManifestSchema } from './manifest/schema';",
        "import '../.env';",
        "import '../../outside.js';",
        'export function run(s: BuildState) {',
        '  return helper(s.privacy);',
        '}',
        '',
    ].join('\n');

    const { dir: repoDir, headSha } = createTempGitRepo({
        'package.json': JSON.stringify({ name: 'ts-repo', private: true, type: 'module' }),
        'SHA256SUMS': 'abc src/index.ts\n',
        'src/index.ts': indexContent,
        'src/types.ts': 'export interface BuildState { privacy: string; }\n',
        'src/manifest/schema.ts': 'export const ManifestSchema = { version: 1 };\n',
        'src/helper.ts': 'export function helper(v: string) { return v; }\n',
    });
    const stagedDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-staged-imp-'));
    t.after(() => {
        fs.rmSync(repoDir, { recursive: true, force: true });
        fs.rmSync(stagedDir, { recursive: true, force: true });
    });

    const resolved = resolveLocalImports('src/index.ts', indexContent, repoDir, compileProtectedMatchers(['**/SHA256SUMS']));
    assert.deepEqual(resolved, ['src/types.ts', 'src/manifest/schema.ts', 'src/helper.ts']);

    // Verify stagePrFixes injects src/types.ts as read-only context, while rejecting edits targeting src/types.ts
    const stateDb = openReviewStateDb(':memory:');
    try {
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 91,
            headSha,
            audit: {
                verdict: 'CHANGES_REQUESTED',
                findings: [{
                    severity: 'WARNING',
                    file: 'src/index.ts',
                    line: 7,
                    rule: 'TYPE-CHECK',
                    description: 'Missing privacy guard',
                    trigger: 'run(state)',
                }],
            },
        });

        let capturedPrompt = '';
        const res = await stagePrFixes({
            repoSlug: 'Acme/Platform',
            prNumber: 91,
            workdir: repoDir,
            stateDb,
            stagedDir,
            skipTests: true,
            maxRetries: 1,
            chatJsonFn: async (_sys, prompt) => {
                capturedPrompt = prompt;
                return {
                    canFix: true,
                    summary: 'Attempt disallowed edit on read-only import',
                    edits: [{ file: 'src/types.ts', search: 'privacy: string;', replace: 'privacy?: string;' }],
                };
            },
        });

        assert.match(capturedPrompt, /Read-Only Imported Context src\/types\.ts \(do NOT edit\):/);
        assert.match(capturedPrompt, /export interface BuildState/);
        assert.equal(res.data.verifiedCount, 0);
        assert.equal(res.data.failedCount, 1);
        assert.match(res.data.results[0].reason, /Disallowed|out-of-scope/);
    } finally {
        stateDb.close();
    }
});
