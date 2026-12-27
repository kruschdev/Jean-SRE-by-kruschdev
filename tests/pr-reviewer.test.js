import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import {
    STATUS_CONTEXT,
    REVIEW_MARKER,
    escapeHtml,
    sliceUtf16Safe,
    parseRepoSlug,
    parseLocalRepoMap,
    parseReviewerCliArgs,
    mintGitHubAppJwt,
    openReviewStateDb,
    createGitHubAuthProvider,
    runDeterministicDiffGuards,
    auditPullRequestWithChairs,
    formatReviewMarkdown,
    runGitHubAppManifestBootstrap,
    reviewPullRequest,
    sweepOpenPullRequests,
    resolvePollSeconds,
    parseNextLinkHeader,
    resolveSystemOneThresholds,
} from '../src/pr-reviewer.js';
import { parseProjectMap, getPrDossier, upsertLessonRow, formatRepoLessonsForPrompt } from '../src/pr-memory.js';
import { recordSymwalPrGuardrail } from '../src/pr-symwal.js';

function jsonResponse(status, body, extraHeaders = {}) {
    const raw = typeof body === 'string' ? body : JSON.stringify(body);
    const lowerHeaders = Object.fromEntries(
        Object.entries({ 'content-type': 'application/json', ...extraHeaders }).map(([k, v]) => [k.toLowerCase(), v])
    );
    return {
        status,
        ok: status >= 200 && status < 300,
        headers: {
            get(name) {
                return lowerHeaders[String(name || '').toLowerCase()] ?? null;
            },
        },
        async text() {
            return raw;
        },
        async json() {
            return JSON.parse(raw);
        },
    };
}

test('parseRepoSlug validates owner/repo strictly, allows .github, and blocks single-dot or traversal (C1-9)', () => {
    const parsed = parseRepoSlug('Acme-Org/Platform');
    assert.equal(parsed.owner, 'Acme-Org');
    assert.equal(parsed.repo, 'Platform');
    assert.equal(parsed.fullName, 'Acme-Org/Platform');

    const dotGh = parseRepoSlug('Acme-Org/.github');
    assert.equal(dotGh.repo, '.github');

    for (const bad of ['', 'no-slash', '.', './Acme', 'Acme/.', '../etc/passwd', 'org/../repo', 'org/repo/extra', 'org/repo;rm']) {
        assert.throws(() => parseRepoSlug(bad), /Invalid GitHub repository slug/);
    }
});

test('parseReviewerCliArgs enforces strict option parsing and rejects bare --pr or --repo flags (C1-3)', () => {
    const valid = parseReviewerCliArgs(['--repo', 'Acme/Platform', '--pr', '42', '--dry-run']);
    assert.equal(valid.repo, 'Acme/Platform');
    assert.equal(valid.pr, '42');
    assert.equal(valid['dry-run'], true);

    assert.throws(() => parseReviewerCliArgs(['--repo', 'Acme/Platform', '--pr']));
    assert.throws(() => parseReviewerCliArgs(['--repo']));
    assert.throws(() => parseReviewerCliArgs(['--unknown-flag']));
});

test('mintGitHubAppJwt signs valid RS256 GitHub App JWT', () => {
    const { privateKey, publicKey } = crypto.generateKeyPairSync('rsa', {
        modulusLength: 2048,
        publicKeyEncoding: { type: 'spki', format: 'pem' },
        privateKeyEncoding: { type: 'pkcs8', format: 'pem' },
    });

    const jwt = mintGitHubAppJwt({ appId: 987654, privateKeyPem: privateKey, nowSec: 1_800_000_000 });
    const parts = jwt.split('.');
    assert.equal(parts.length, 3);

    const header = JSON.parse(Buffer.from(parts[0], 'base64url').toString('utf8'));
    const payload = JSON.parse(Buffer.from(parts[1], 'base64url').toString('utf8'));
    assert.deepEqual(header, { alg: 'RS256', typ: 'JWT' });
    assert.equal(payload.iss, '987654');
    assert.equal(payload.iat, 1_800_000_000 - 60);
    assert.equal(payload.exp, 1_800_000_000 + 540);

    const verifier = crypto.createVerify('RSA-SHA256');
    verifier.update(`${parts[0]}.${parts[1]}`);
    verifier.end();
    assert.equal(verifier.verify(publicKey, Buffer.from(parts[2], 'base64url')), true);
});

test('runDeterministicDiffGuards catches tokens, deletions/renames of protected files, private removal, and respects public repos (C1-2, C1-4)', () => {
    const cleanDiff = [
        '+++ b/packages/foo/package.json',
        '-  "private": true,',
        '+  "private": true,',
        '+  "license": "UNLICENSED"',
    ].join('\n');
    assert.equal(runDeterministicDiffGuards(cleanDiff, { isPrivateRepo: true, protectedPatterns: ['SHA256SUMS'] }).length, 0);

    const fakeToken = `ghp_${'A'.repeat(28)}`;
    const badDiff = [
        '+++ b/packages/foo/package.json',
        '-  "private": true,',
        '-  "license": "UNLICENSED",',
        `+  "token": "${fakeToken}"`,
        'diff --git a/SHA256SUMS b/SHA256SUMS',
        'deleted file mode 100644',
        '--- a/SHA256SUMS',
        '+++ /dev/null',
        '-abc  file.js',
        'diff --git "a/docs/sealed.json" "b/docs/sealed.bak"',
        'rename from "docs/sealed.json"',
        'rename to "docs/sealed.bak"',
    ].join('\n');

    const findings = runDeterministicDiffGuards(badDiff, {
        isPrivateRepo: true,
        protectedPatterns: ['SHA256SUMS', 'docs/*.json'],
    });
    const rules = findings.map((f) => f.rule);
    assert.ok(rules.includes('MANIFEST-PRIVATE-GUARD'));
    assert.ok(rules.includes('MANIFEST-LICENSE-GUARD'));
    assert.ok(rules.includes('ZERO-LEAK-SECRET'));
    assert.equal(findings.filter((f) => f.rule === 'SEALED-BASELINE-IMMUTABILITY').length, 2);

    // Public OSS repositories must NOT be flagged for "private": false or MIT license
    const publicOssDiff = [
        '+++ b/package.json',
        '+  "private": false,',
        '+  "license": "MIT"',
    ].join('\n');
    assert.equal(runDeterministicDiffGuards(publicOssDiff, { isPrivateRepo: false }).length, 0);
});

const reviewPr = {
    number: 13, title: 'Foundation', head: { sha: 'a'.repeat(40) },
    base: { ref: 'main', sha: 'b'.repeat(40), repo: { private: true } },
};

function patch(file, text) {
    const lines = text.split('\n');
    return ['diff --git a/' + file + ' b/' + file, '--- a/' + file, '+++ b/' + file,
        '@@ -0,0 +1,' + lines.length + ' @@', ...lines.map(s => '+' + s)].join('\n') + '\n';
}

const wall = 'apps/bedrock/ai/calculator.js';
const original = 'export function move(wall) {\n  return wall.endXZ[0];\n}';
const hit = { file: wall, line: 2, severity: 'WARNING', rule: 'coordinates',
    description: 'Unvalidated coordinate pair', trigger: 'previousWalls contains {id: "bad"}' };
const confirmed = { file: wall, line: 2, verdict: 'confirmed', quote: 'return wall.endXZ[0];',
    failurePath: 'Calling move({}) reads index 0 from undefined.', reason: 'Missing field',
    counterevidence: 'No validation precedes the read.' };

function evaluate(decision, overrides = {}) {
    let calls = 0;
    return auditPullRequestWithChairs({
        pr: reviewPr, diffText: patch(wall, original), readSource: async () => original,
        chatJsonFn: async () => {
            if (++calls === 1) return { summary: 'unverified allegation', findings: [hit] };
            if (decision instanceof Error) throw decision;
            return decision;
        },
        ...overrides,
    });
}

test('confirmed missing wall coordinates require a real changed line, a trigger and independent evidence', async () => {
    const result = await evaluate(confirmed);
    assert.equal(result.verdict, 'CHANGES_REQUESTED');
    assert.equal(result.statusState, 'failure');
    const body = formatReviewMarkdown({ audit: result, headSha: reviewPr.head.sha });
    assert.ok(body.includes(wall + ':2'));
    assert.ok(body.includes(confirmed.failurePath));
    assert.ok(body.includes(confirmed.counterevidence));
    assert.ok(!body.includes('unverified allegation'));
    for (const bad of [{ line: 3 }, { file: 'invented.js' }, { quote: 'fabricated' },
        { failurePath: '' }, { counterevidence: '' }]) {
        const audit = await evaluate({ ...confirmed, ...bad });
        assert.equal(audit.verdict, 'COMMENT');
        assert.equal(audit.findings[0].severity, 'ADVISORY');
    }
});

test('absent changed lines and missing triggers never authorize code fetches or block a review', async () => {
    const diffText = 'diff --git a/a.js b/a.js\n--- a/a.js\n+++ b/a.js\n@@ -5,2 +5,2 @@\n guard();\n-old();\n+newFn();\n';
    const findings = [{ file: 'a.js', line: 5 }, { file: 'a.js', line: 6, trigger: '' },
        { file: 'missing.js', line: 6 }, { file: '../a.js', line: 6 }].map(f => ({ ...hit, ...f }));
    let reads = 0;
    const output = await evaluate(null, { diffText, readSource: async () => { reads++; },
        chatJsonFn: async () => ({ findings }) });
    assert.equal(reads, 0);
    assert.equal(output.verdict, 'COMMENT');
    assert.equal(output.statusState, 'success');
    assert.ok(output.findings.every(f => f.severity === 'ADVISORY'));
});

test('timeouts, malformed referee output and stale head evidence yield incomplete instead of a verified defect', async () => {
    for (const answer of [new Error('timeout'), null, { findings: [] }, { verdict: 'confirmed' }]) {
        const output = await evaluate(answer);
        assert.equal(output.verdict, 'INCOMPLETE');
        assert.equal(output.statusState, 'error');
        assert.equal(output.findings[0].severity, 'ADVISORY');
    }
    const stale = await evaluate(confirmed, { readSource: async () => 'unrelated' });
    assert.equal(stale.verdict, 'INCOMPLETE');
    const uncertain = await evaluate({ verdict: 'uncertain', reason: 'missing caller' });
    assert.equal(uncertain.verdict, 'COMMENT');
});

test('custom walls return before the generated wall division, including unchanged guards outside the hunk', async () => {
    const source = ['function notice(walls) {', '  if (walls.length) return;', '  const width = Math.max(4, generated);',
        '  return x / width;', '}'].join('\n');
    const diffText = '--- a/' + wall + '\n+++ b/' + wall + '\n@@ -4 +4 @@\n-  return x;\n+  return x / width;\n';
    let prompt;
    const audit = await evaluate(null, { diffText, readSource: async () => source,
        chatJsonFn: async (system, user) => {
            if (!prompt) {
                prompt = 'primary';
                return { findings: [{ ...hit, line: 4, trigger: 'custom wall with zero span' }] };
            }
            prompt = user;
            return { verdict: 'dismissed', reason: 'Guard returns early and width is positive' };
        } });
    assert.ok(prompt.includes('if (walls.length) return;'));
    assert.ok(prompt.includes('Math.max(4, generated)'));
    assert.equal(audit.findings.length, 0);
    assert.equal(audit.verdict, 'APPROVED');
});

test('photo replay supplies changed caller and unchanged middleware at the reviewed SHA to the referee', async () => {
    const photo = 'apps/bedrock/ai/vision.js';
    const sources = {
        [photo]: 'export function analyzePhoto(file) {\n  return readFileSync(file);\n}',
        'apps/bedrock/server.js': "import { createApp } from '../../lib/factory.js';\ncreateApp({analyzePhoto: (await import('./ai/vision.js')).analyzePhoto});",
        'lib/factory.js': "import {photos} from './routes.js';\nexport function createApp({analyzePhoto}) { return photos(analyzePhoto); }",
        'lib/routes.js': 'export function photos(analyzePhoto) {\n  limitBytes();\n  checkMagic();\n  analyzePhoto(file);\n}',
    };
    const diff = patch(photo, sources[photo]) + patch('apps/bedrock/server.js', sources['apps/bedrock/server.js']);
    const urls = [];
    let evidence = '';
    const output = await reviewPullRequest({
        repoSlug: 'Acme/Platform', prNumber: 13, dryRun: true,
        authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
        fetchImpl: async (url, options) => {
            assert.equal(options.method, 'GET');
            if (url.endsWith('/pulls/13')) return jsonResponse(200, options.headers.Accept.includes('diff') ? diff : reviewPr);
            const file = new URL(url).pathname.split('/contents/')[1];
            if (sources[file]) urls.push(url);
            return jsonResponse(sources[file] ? 200 : 404, sources[file] || '');
        },
        chatJsonFn: async (system, user) => {
            if (!user.includes('Source ' + photo)) return { findings: [{ ...hit, file: photo, trigger: 'oversized upload' }] };
            evidence = user;
            return { verdict: 'dismissed', reason: 'Middleware validates bytes and type first' };
        },
    });
    assert.ok(evidence.includes('limitBytes();') && evidence.includes('checkMagic();'));
    assert.equal(urls.length, 4);
    assert.ok(urls.every(url => url.endsWith('?ref=' + reviewPr.head.sha)));
    assert.equal(output.data.findings.length, 0);
});

test('full-diff guards block protected files even outside the model budget and with an unavailable reviewer', async () => {
    const diffText = patch('large.js', 'x'.repeat(30_000)) + patch('SHA256SUMS', 'replaced');
    const output = await evaluate(null, { diffText, maxWindows: 1, chatJsonFn: async () => assert.fail('must not infer') });
    assert.equal(output.statusState, 'failure');
    assert.equal(output.findings[0].rule, 'SEALED-BASELINE-IMMUTABILITY');
});

test('directory interleaving reaches the installer beyond a large package and reports omitted sections', async () => {
    const diffText = patch('pkg/a.js', 'a'.repeat(17_000)) + patch('pkg/b.js', 'b'.repeat(16_000)) +
        patch('scripts/install.js', 'verifySourceFilesMatch(data)');
    let prompt;
    const output = await evaluate(null, { diffText, maxWindows: 1, chatJsonFn: async (_, user) => {
        prompt = user;
        return { findings: [] };
    } });
    assert.ok(prompt.includes('+1 verifySourceFilesMatch(data)'));
    assert.deepEqual(output.coverage.skipped, ['pkg/b.js']);
    assert.equal(output.verdict, 'COMMENT');
    assert.equal(output.diffTruncated, true);
});

test('sliceUtf16Safe avoids lone surrogates and truncated diffs force COMMENT instead of blind APPROVE (C1-8)', async () => {
    const emoji = '🚀'; // 2 UTF-16 code units: 0xD83D, 0xDE80
    const s = `abcd${emoji}ef`;
    assert.equal(sliceUtf16Safe(s, 5), 'abcd');
    assert.equal(sliceUtf16Safe(s, 6), `abcd${emoji}`);

    const stateDb = openReviewStateDb(':memory:');
    const hugeDiff = `+++ b/docs/notes.md\n+${'a'.repeat(30_000)}\n`;
    const reviewsPosted = [];

    const fetchMock = async (url, init = {}) => {
        if (url.endsWith('/user')) return jsonResponse(200, { login: 'reviewer-bot' });
        if (url.match(/\/pulls\/5$/)) {
            if ((init.headers?.Accept || '').includes('diff')) return jsonResponse(200, hugeDiff);
            return jsonResponse(200, {
                number: 5,
                title: 'Large PR',
                html_url: 'https://github.com/Acme/Platform/pull/5',
                user: { login: 'collaborator' },
                head: { ref: 'feat/large', sha: '5555555555555555555555555555555555555555' },
                base: { ref: 'main', repo: { private: true } },
            });
        }
        if (url.includes('/contents/')) return jsonResponse(404, 'not found');
        if (url.includes('/statuses/')) return jsonResponse(201, {});
        if (url.endsWith('/reviews')) {
            reviewsPosted.push(JSON.parse(init.body));
            return jsonResponse(200, { id: 901, html_url: 'https://github.com/Acme/Platform/pull/5#review-901' });
        }
        throw new Error(`Unexpected URL: ${url}`);
    };

    const authProvider = createGitHubAuthProvider({
        appCredsFile: path.join(os.tmpdir(), 'missing-creds.json'),
        fallbackToken: 'tok',
        fetchImpl: fetchMock,
    });

    const out = await reviewPullRequest({
        repoSlug: 'Acme/Platform',
        prNumber: 5,
        stateDb,
        authProvider,
        fetchImpl: fetchMock,
        chatJsonFn: async () => ({ summary: 'First window clean.', findings: [] }),
    });
    assert.equal(out.data.diffTruncated, true);
    assert.equal(out.data.reviewEvent, 'COMMENT');
    assert.equal(reviewsPosted[0].event, 'COMMENT');
    assert.ok(reviewsPosted[0].body.includes('Partial coverage'));
    stateDb.close();
});

test('reviewPullRequest validates prNumber, clears pending status to error on failure, and isolates sweep errors (C1-3, C1-5, C1-10, C1-11)', async () => {
    const stateDb = openReviewStateDb(':memory:');
    const statusStates = [];
    const reviewEvents = [];

    const openPrsPage1 = [
        {
            number: 1,
            draft: false,
            title: 'Broken diff PR',
            html_url: 'https://github.com/Acme/Platform/pull/1',
            user: { login: 'alice' },
            head: { ref: 'feat/broken', sha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' },
            base: { ref: 'main', repo: { private: true } },
        },
    ];
    const openPrsPage2 = [
        {
            number: 2,
            draft: false,
            title: 'Self review 422 fallback PR',
            html_url: 'https://github.com/Acme/Platform/pull/2',
            user: { login: 'unknown-self' },
            head: { ref: 'feat/self422', sha: 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb' },
            base: { ref: 'main', repo: { private: true } },
        },
    ];

    const fetchMock = async (url, init = {}) => {
        assert.equal(init.headers?.['X-GitHub-Api-Version'], '2022-11-28');
        if (url.endsWith('/user')) return jsonResponse(403, { message: 'Integration token cannot read /user' });
        if (url.includes('/pulls?state=open&per_page=100')) {
            return jsonResponse(200, openPrsPage1, {
                link: '<https://api.github.com/repos/Acme/Platform/pulls?page=2>; rel="next"',
            });
        }
        if (url.includes('/pulls?page=2')) {
            return jsonResponse(200, openPrsPage2);
        }
        if (url.endsWith('/pulls/1')) {
            if ((init.headers?.Accept || '').includes('diff')) return jsonResponse(406, 'diff too large');
            return jsonResponse(200, openPrsPage1[0]);
        }
        if (url.endsWith('/pulls/2')) {
            if ((init.headers?.Accept || '').includes('diff')) return jsonResponse(200, '+++ b/a.js\n+1\n');
            return jsonResponse(200, openPrsPage2[0]);
        }
        if (url.includes('/contents/')) return jsonResponse(404, '');
        if (url.includes('/statuses/')) {
            const parsed = JSON.parse(init.body);
            statusStates.push({ url, state: parsed.state });
            return jsonResponse(201, {});
        }
        if (url.endsWith('/pulls/2/reviews')) {
            const parsed = JSON.parse(init.body);
            reviewEvents.push(parsed.event);
            if (parsed.event === 'APPROVE') {
                return jsonResponse(422, { message: 'Can not approve your own pull request' });
            }
            return jsonResponse(200, { id: 88, html_url: 'https://github.com/Acme/Platform/pull/2#review-88' });
        }
        throw new Error(`Unexpected URL: ${url}`);
    };

    const authProvider = createGitHubAuthProvider({
        appCredsFile: path.join(os.tmpdir(), 'no-app.json'),
        fallbackToken: 'tok-fine-grained',
        fetchImpl: fetchMock,
    });

    for (const badPr of ['abc', 0, -5, NaN]) {
        await assert.rejects(
            () => reviewPullRequest({ repoSlug: 'Acme/Platform', prNumber: badPr, stateDb, authProvider, fetchImpl: fetchMock }),
            /Invalid pull request number/
        );
    }

    const sweep = await sweepOpenPullRequests({
        repos: ['Acme/Platform'],
        stateDb,
        authProvider,
        fetchImpl: fetchMock,
        chatJsonFn: async () => ({ summary: 'OK', findings: [] }),
    });

    assert.equal(sweep.data.actionsCount, 2);
    assert.equal(sweep.data.results[0].ok, false);
    assert.equal(sweep.data.results[0].error.code, 'PR_REVIEW_FAILED');
    // PR #1 posted pending, then error (never left stuck in pending!)
    const pr1Statuses = statusStates.filter((s) => s.url.endsWith('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa')).map((s) => s.state);
    assert.deepEqual(pr1Statuses, ['pending', 'error']);

    // PR #2 still succeeded despite PR #1 failing, and retried 422 APPROVE -> COMMENT!
    assert.equal(sweep.data.results[1].ok, true);
    assert.deepEqual(reviewEvents, ['APPROVE', 'COMMENT']);

    stateDb.close();
});

test('createGitHubAuthProvider throws on non-404 App errors and caches key file by mtimeMs (C1-10)', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-app-auth-'));
    const credsFile = path.join(tmpDir, 'github-app.json');
    const { privateKey } = crypto.generateKeyPairSync('rsa', {
        modulusLength: 2048,
        publicKeyEncoding: { type: 'spki', format: 'pem' },
        privateKeyEncoding: { type: 'pkcs8', format: 'pem' },
    });
    fs.writeFileSync(credsFile, JSON.stringify({ id: 42, slug: 'jean-sre', pem: privateKey }));

    const failingAppAuth = createGitHubAuthProvider({
        appCredsFile: credsFile,
        fallbackToken: 'should-not-silently-use-this-on-401',
        fetchImpl: async () => jsonResponse(401, { message: 'Bad JWT clock skew' }),
    });
    await assert.rejects(() => failingAppAuth.resolveForRepo('Acme/Platform'), /GitHub App installation lookup failed \(401\)/);

    let instCalls = 0;
    const cachingAppAuth = createGitHubAuthProvider({
        appCredsFile: credsFile,
        fetchImpl: async (url) => {
            if (url.endsWith('/installation')) {
                instCalls++;
                return jsonResponse(200, { id: 99 });
            }
            return jsonResponse(201, { token: 'ghs_cached', expires_at: new Date(Date.now() + 3600_000).toISOString() });
        },
    });
    const t1 = await cachingAppAuth.resolveForRepo('Acme/Platform');
    const t2 = await cachingAppAuth.resolveForRepo('Acme/Platform');
    assert.equal(t1.token, 'ghs_cached');
    assert.equal(t2.token, 'ghs_cached');
    assert.equal(instCalls, 1);

    fs.rmSync(tmpDir, { recursive: true, force: true });
});

test('escapeHtml & runGitHubAppManifestBootstrap escape XSS payloads and reject cleanly on EADDRINUSE (C1-7)', async () => {
    assert.equal(escapeHtml('<script>"alert(\'1\')&"</script>'), '&lt;script&gt;&quot;alert(&#39;1&#39;)&amp;&quot;&lt;/script&gt;');

    const blocker = (await import('node:net')).default.createServer();
    await new Promise((resolve) => blocker.listen(0, '127.0.0.1', resolve));
    const occupiedPort = blocker.address().port;

    try {
        await assert.rejects(
            () => runGitHubAppManifestBootstrap({ org: 'Acme', appName: '<b>Test</b>', port: occupiedPort }),
            /EADDRINUSE/
        );
    } finally {
        await new Promise((resolve) => blocker.close(resolve));
    }
});

test('formatReviewMarkdown scrubs private LAN IPs before posting to GitHub', () => {
    const sampleIp = ['192', '168', '99', '42'].join('.');
    const md = formatReviewMarkdown({
        headSha: 'abcdef123456',
        audit: {
            verdict: 'APPROVED',
            modelChain: 'qwen4-35b-a3b:arete-wave82',
            summary: `Audited via http://${sampleIp}:18080 cleanly.`,
            findings: [],
        },
    });
    assert.equal(md.includes(sampleIp), false);
    assert.ok(md.includes(REVIEW_MARKER));
});

test('Phase 4 delta: primary response without findings array fails closed (no approval)', async () => {
    const pr = {
        number: 3,
        title: 't',
        user: { login: 'x' },
        head: { ref: 'h', sha: 'c'.repeat(40) },
        base: { ref: 'main', repo: { private: true } },
    };
    for (const drifted of [{ summary: 'ok', issues: [] }, { error: 'context exceeded' }, null]) {
        await assert.rejects(
            () => auditPullRequestWithChairs({ pr, diffText: '+++ b/a.js\n+1\n', chatJsonFn: async () => drifted }),
            /missing required "findings" array/
        );
    }
});

test('Phase 4 delta: protected files caught on binary, mode-only, and empty deletions; **/ globs match root and nested', () => {
    const opts = { isPrivateRepo: true, protectedPatterns: ['**/SHA256SUMS', 'dist/**'] };
    const binaryDiff = ['diff --git a/SHA256SUMS b/SHA256SUMS', 'Binary files a/SHA256SUMS and b/SHA256SUMS differ'].join('\n');
    const modeDiff = ['diff --git a/packages/x/SHA256SUMS b/packages/x/SHA256SUMS', 'old mode 100644', 'new mode 100755'].join('\n');
    const emptyDelete = ['diff --git a/dist/kernel.bin b/dist/kernel.bin', 'deleted file mode 100644', 'index e69de29..0000000'].join('\n');
    for (const diff of [binaryDiff, modeDiff, emptyDelete]) {
        const findings = runDeterministicDiffGuards(diff, opts);
        assert.ok(findings.some((f) => f.rule === 'SEALED-BASELINE-IMMUTABILITY'), diff);
    }
    assert.equal(runDeterministicDiffGuards('diff --git a/README.md b/README.md\n+++ b/README.md\n+hi\n', opts).length, 0);
});

test('Phase 4 delta: poll interval is bounded and Link pagination is restricted to the GitHub API origin', () => {
    assert.equal(resolvePollSeconds('Infinity'), 45);
    assert.equal(resolvePollSeconds('3600000'), 86_400);
    assert.equal(resolvePollSeconds('2'), 15);
    assert.equal(resolvePollSeconds(undefined, 60), 60);

    assert.equal(
        parseNextLinkHeader('<https://api.github.com/repos/a/b/pulls?page=2>; rel="next"'),
        'https://api.github.com/repos/a/b/pulls?page=2'
    );
    assert.equal(parseNextLinkHeader('<https://evil.example/steal?page=2>; rel="next"'), null);
    assert.equal(parseNextLinkHeader('<not a url>; rel="next"'), null);
});

test('a referee timeout posts an incomplete comment and error status without requesting changes', async () => {
    const events = [];
    const statuses = [];
    const output = await reviewPullRequest({
        repoSlug: 'Acme/Platform', prNumber: 13,
        authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
        fetchImpl: async (url, options) => {
            if (url.endsWith('/pulls/13')) {
                return jsonResponse(200, options.headers.Accept.includes('diff') ? patch(wall, original) : reviewPr);
            }
            if (url.includes('/contents/' + wall)) return jsonResponse(200, original);
            if (url.includes('/contents/')) return jsonResponse(404, '');
            if (url.includes('/statuses/')) statuses.push(JSON.parse(options.body).state);
            else if (url.endsWith('/reviews')) events.push(JSON.parse(options.body));
            else assert.fail('unexpected API request');
            return jsonResponse(201, {});
        },
        chatJsonFn: async system => {
            if (system.startsWith('Independently')) throw new Error('timeout');
            return { findings: [hit] };
        },
    });
    assert.deepEqual(statuses, ['pending', 'error']);
    assert.equal(output.data.verdict, 'INCOMPLETE');
    assert.deepEqual(events.map(e => e.event), ['COMMENT']);
    assert.match(events[0].body, /INCOMPLETE/);
    assert.match(events[0].body, /Referee timed out/);
    assert.doesNotMatch(events[0].body, /ACTION REQUIRED|PASS/);
});

test('real stale artifact regression after a large file is seen in a later pass', async () => {
    const file = 'scripts/setup.mjs';
    const source = 'function install() {\n  useReleaseWithoutVerification();\n}';
    let primaries = 0;
    const output = await auditPullRequestWithChairs({
        pr: reviewPr, maxWindows: 2,
        diffText: patch('src/big.js', 'a'.repeat(27_850)) + patch(file, source),
        readSource: async () => source,
        chatJsonFn: async (system, user) => {
            if (system.startsWith('Independently')) {
                return { ...confirmed, file, quote: 'useReleaseWithoutVerification();',
                    failurePath: 'A release predating the new theorem is installed without comparing its manifest.' };
            }
            primaries++;
            return { findings: user.includes('+2   useReleaseWithoutVerification()')
                ? [{ ...hit, file, trigger: 'source tree has new proofs' }] : [] };
        },
    });
    assert.equal(primaries, 2);
    assert.equal(output.statusState, 'failure');
    assert.equal(output.coverage.omitted, 0);
});

test('build review includes the static entry and server alongside Dockerfile', async () => {
    const src = {
        'app/Dockerfile': 'COPY . .\nCMD ["node","server.js"]',
        'app/public/index.html': '<h1>Application</h1>',
        'app/server.js': 'serveStatic("public");',
        'app/package.json': '{"private":true}',
    };
    const diffText = Object.entries(src).map(([file, body]) => patch(file, body)).join('');
    let evidence = '';
    const result = await evaluate(null, {
        diffText,
        readSource: async file => src[file],
        chatJsonFn: async (system, user) => {
            if (!system.startsWith('Independently')) return { findings: [{ ...hit, file: 'app/Dockerfile', trigger: 'Build image' }] };
            evidence = user;
            return { verdict: 'dismissed', reason: 'Page is served directly.' };
        },
    });
    assert.ok(evidence.includes('serveStatic("public")') && evidence.includes('<h1>Application</h1>'));
    assert.equal(result.findings.length, 0);
});

test('a new commit arriving during inference cannot receive an outdated approval', async () => {
    let requests = 0;
    const statuses = [];
    let posted = false;
    await assert.rejects(reviewPullRequest({
        repoSlug: 'Acme/Platform', prNumber: 13,
        authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
        fetchImpl: async (url, options) => {
            if (url.endsWith('/pulls/13')) {
                if (options.headers.Accept.includes('diff')) return jsonResponse(200, patch(wall, original));
                return jsonResponse(200, ++requests === 1 ? reviewPr : { ...reviewPr, head: { sha: 'c'.repeat(40) } });
            }
            if (url.includes('/contents/')) return jsonResponse(404, '');
            if (url.includes('/statuses/')) statuses.push(JSON.parse(options.body).state);
            if (url.endsWith('/reviews')) posted = true;
            return jsonResponse(201, {});
        },
        chatJsonFn: async () => ({ summary: 'OK', findings: [] }),
    }), /changed during review/);
    assert.equal(posted, false);
    assert.deepEqual(statuses, ['pending', 'error']);
});

test('an exhausted referee budget cannot turn an empty response into a confirmed defect', async () => {
    const budgets = [];
    const output = await evaluate(null, {
        chatJsonFn: async (system, _, config) => {
            if (!system.startsWith('Independently')) return { findings: [hit] };
            budgets.push(config.maxTokens);
            throw new Error('parseAIJson: input must be a non-empty string');
        },
    });
    assert.deepEqual(budgets, [6144, 12288]);
    assert.equal(output.verdict, 'INCOMPLETE');
    assert.equal(output.statusState, 'error');
    assert.equal(output.findings[0].severity, 'ADVISORY');
    assert.doesNotMatch(output.summary, /parseAIJson/);
});

test('GitHub error envelopes, empty diffs and unexpected bodies cannot receive approval', async () => {
    for (const [status, body, pattern] of [
        [406, 'diff too large', /Failed to fetch diff.*406/],
        [200, '', /empty or invalid/],
        [200, '{"message":"unavailable"}', /empty or invalid/],
    ]) {
        const statuses = [];
        let inferred = false;
        let posted = false;
        await assert.rejects(reviewPullRequest({
            repoSlug: 'Acme/Platform', prNumber: 13,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
            fetchImpl: async (url, options) => {
                let response = jsonResponse(201, {});
                if (url.endsWith('/pulls/13')) {
                    response = options.headers.Accept.includes('diff') ? jsonResponse(status, body) : jsonResponse(200, reviewPr);
                }
                if (url.includes('/statuses/')) statuses.push(JSON.parse(options.body).state);
                if (url.endsWith('/reviews')) posted = true;
                return { ok: true, data: { response } };
            },
            chatJsonFn: async () => { inferred = true; return { findings: [] }; },
        }), pattern);
        assert.equal(inferred, false);
        assert.equal(posted, false);
        assert.deepEqual(statuses, ['pending', 'error']);
    }
});

test('a length-limited model response is retried even if its JSON looks complete', async t => {
    const requests = [];
    t.mock.method(globalThis, 'fetch', async (_, options) => {
        const { max_tokens, messages } = JSON.parse(options.body);
        requests.push({ max_tokens, messages });
        const truncated = requests.length === 1;
        const payload = truncated ? { findings: [] } : requests.length === 2 ? { findings: [hit] } : confirmed;
        return Response.json({ choices: [{ finish_reason: truncated ? 'length' : 'stop',
            message: { content: JSON.stringify(payload) } }] });
    });
    const output = await auditPullRequestWithChairs({
        pr: reviewPr, diffText: patch(wall, original), readSource: async () => original, refereeMode: 'chat',
    });
    assert.deepEqual(requests.map(call => call.max_tokens), [6144, 12288, 6144]);
    assert.deepEqual(requests[0].messages, requests[1].messages);
    assert.equal(output.coverage.retries, 1);
    assert.equal(output.verdict, 'CHANGES_REQUESTED');
});

test('a failed primary window leaves the others intact and never receives approval', async () => {
    const budgets = [];
    const result = await evaluate(null, {
        maxWindows: 2,
        diffText: patch('a.js', 'a'.repeat(17000)) + patch('b.js', 'b'.repeat(16000)),
        chatJsonFn: async (_, user, config) => {
            budgets.push(config.maxTokens);
            if (user.includes('File b.js')) throw new Error('timeout');
            return { findings: [] };
        },
    });
    assert.deepEqual(budgets, [6144, 6144, 12288]);
    assert.equal(result.statusState, 'error');
    assert.equal(result.verdict, 'INCOMPLETE');
    assert.deepEqual(result.coverage.skipped, ['b.js']);
    assert.equal(result.coverage.reviewedFiles, 1);
    assert.equal(result.coverage.fullyReviewedFiles, 1);
    assert.equal(result.coverage.failedWindows, 1);
    assert.match(formatReviewMarkdown({ audit: result, headSha: reviewPr.head.sha }), /1 window\(s\) failed/);
});

test('a referee retry preserves the evidence and can dismiss a primary warning', async () => {
    const calls = [];
    const result = await evaluate(null, {
        chatJsonFn: async (system, user, config) => {
            if (!system.startsWith('Independently')) return { findings: [hit] };
            calls.push({ user, max: config.maxTokens });
            if (calls.length === 1) throw new Error('parseAIJson: input must be a non-empty string');
            return { verdict: 'dismissed', reason: 'Caller validates the coordinates' };
        },
    });
    assert.deepEqual(calls.map(c => c.max), [6144, 12288]);
    assert.equal(calls[0].user, calls[1].user);
    assert.equal(result.verdict, 'APPROVED');
});

test('build scripts take priority and partial files are counted separately', async () => {
    const installer = 'packages/tool/scripts/build-kernel.sh';
    const large = Array.from({ length: 1800 }, (_, i) => 'function sample' + i + '() {}').join('\n');
    const seen = [];
    const result = await evaluate(null, {
        maxWindows: 1, diffText: patch('packages/a.js', large) + patch(installer, 'lake build'),
        chatJsonFn: async (_, user) => { seen.push(user); return { findings: [] }; },
    });
    assert.ok(seen[0].indexOf(installer) < seen[0].indexOf('packages/a.js'));
    assert.equal(result.coverage.reviewedFiles, 2);
    assert.equal(result.coverage.fullyReviewedFiles, 1);
    assert.deepEqual(result.coverage.skipped, ['packages/a.js']);
    assert.equal(result.verdict, 'COMMENT');
});

test('an added installer outside the primary budget still requires independent confirmation', async () => {
    const file = 'scripts/build-kernel.sh';
    const command = 'curl -sSf https://downloads.example.org/main/install.sh | sh -s -- -y';
    const filler = 'echo ' + 'x'.repeat(19000);
    let checks = 0;
    for (const verdict of ['confirmed', 'uncertain']) {
        const result = await evaluate(null, {
            maxWindows: 1, diffText: patch('scripts/a.sh', filler) + patch(file, filler + '\n' + command),
            readSource: async () => filler + '\n' + command,
            chatJsonFn: async (system, user) => {
                if (!system.startsWith('Independently')) {
                    assert.ok(!user.includes(command));
                    return { findings: [] };
                }
                checks++;
                assert.ok(user.includes(command));
                return { ...confirmed, verdict, file, line: 2, quote: command,
                    reason: 'Checked installer', failurePath: 'CI passes an unverified download directly to sh.' };
            },
        });
        assert.equal(result.findings[0].rule, 'UNVERIFIED-INSTALLER');
        assert.equal(result.verdict, verdict === 'confirmed' ? 'CHANGES_REQUESTED' : 'COMMENT');
    }
    assert.equal(checks, 2);
});

test('verified file downloads, removed pipelines, examples and comments are not installer candidates', async () => {
    const command = 'curl -sSf https://downloads.example.org/main/install.sh | sh';
    const result = await evaluate(null, {
        diffText: patch('build.sh', '# ' + command + '\ncurl -fsSL https://downloads.example.org/1.0/tool -o tool') +
            patch('README.md', command) + patch('old.sh', 'true').replace('+true', '-' + command + '\n+true'),
        chatJsonFn: async () => ({ findings: [] }),
    });
    assert.equal(result.verdict, 'APPROVED');
    assert.deepEqual(result.findings, []);
});

test('a workflow installer seen by both passes uses the primary trigger and one referee call', async () => {
    const file = '.github/workflows/release.yml';
    const source = '  - run: curl -fsSL https://downloads.example.org/setup | bash';
    let attempts = 0;
    const result = await evaluate(null, {
        diffText: patch(file, source), readSource: async () => source,
        chatJsonFn: async (system, user) => {
            if (!system.startsWith('Independently')) {
                return { findings: [{ ...hit, file, line: 1, description: 'Unverified installer',
                    severity: 'CRITICAL', trigger: 'Run on a clean Linux release runner' }] };
            }
            attempts++;
            assert.match(user, /clean Linux release runner/);
            return { ...confirmed, file, line: 1, quote: source.trim(),
                failurePath: 'Release executes the unverified installer.' };
        },
    });
    assert.equal(attempts, 1);
    assert.equal(result.findings.length, 1);
    assert.equal(result.findings[0].severity, 'CRITICAL');
    assert.equal(result.statusState, 'failure');
});

test('System-1 (/v1/systemone) referee confirms calibrated defects, dismisses false positives, downgrades borderline to ADVISORY, and fails closed on timeout', async () => {
    const file = 'apps/bedrock/Dockerfile';
    const source = 'FROM node:22-alpine\nCOPY src ./src\nCMD ["node", "src/server.js"]';
    const baseOpts = {
        pr: reviewPr,
        diffText: patch(file, source),
        readSource: async () => source,
        refereeModel: 'vllm-d3:q4_k_m',
        refereeMode: 'systemone',
        systemOneUrl: 'http://127.0.0.1:18080',
        chatJsonFn: async () => ({
            findings: [{
                severity: 'WARNING',
                file,
                line: 2,
                rule: 'MISSING-BUILD',
                description: 'Dockerfile omits frontend build before serving ./dist.',
                trigger: 'Start container and request /',
            }],
        }),
    };

    // 1. Confirmed defect with high calibrated probabilities
    const confirmedRes = await auditPullRequestWithChairs({
        ...baseOpts,
        systemOneFn: async ({ state, questions, timeoutMs }) => {
            assert.equal(timeoutMs, 270_000);
            assert.match(state, /MISSING-BUILD/);
            assert.ok(questions.verdict && questions.has_concrete_failure && questions.guards_prevent_failure && questions.severity);
            return {
                ok: true,
                model: 'vllm-d3:q4_k_m',
                answers: {
                    verdict: { type: 'choice', choice: 'confirmed', probabilities: { confirmed: 0.91, dismissed: 0.02, uncertain: 0.07 }, confidence: 0.85 },
                    has_concrete_failure: { type: 'noul', noul: 0.96 },
                    guards_prevent_failure: { type: 'noul', noul: 0.04 },
                    severity: { type: 'choice', choice: 'CRITICAL', probabilities: { CRITICAL: 0.72, WARNING: 0.25, NIT: 0.03 }, confidence: 0.65 },
                },
                usage: { input_tokens: 710, output_tokens: 0 },
                latencyMs: 95,
                mode: 'systemone',
            };
        },
    });
    assert.equal(confirmedRes.verdict, 'CHANGES_REQUESTED');
    assert.equal(confirmedRes.statusState, 'failure');
    assert.equal(confirmedRes.findings.length, 1);
    assert.equal(confirmedRes.findings[0].severity, 'CRITICAL');
    assert.match(confirmedRes.findings[0].reason, /System-1 \(vllm-d3:q4_k_m\): confirmed 91%/);
    assert.match(confirmedRes.modelChain, /vllm-d3:q4_k_m/);

    // 2. Dismissed false positive
    const dismissedRes = await auditPullRequestWithChairs({
        ...baseOpts,
        systemOneFn: async () => ({
            ok: true,
            model: 'vllm-d3:q4_k_m',
            answers: {
                verdict: { type: 'choice', choice: 'dismissed', probabilities: { confirmed: 0.03, dismissed: 0.95, uncertain: 0.02 }, confidence: 0.90 },
                has_concrete_failure: { type: 'noul', noul: 0.01 },
                guards_prevent_failure: { type: 'noul', noul: 0.93 },
                severity: { type: 'choice', choice: 'NIT', probabilities: { CRITICAL: 0.01, WARNING: 0.04, NIT: 0.95 }, confidence: 0.9 },
            },
            usage: { input_tokens: 710, output_tokens: 0 },
            latencyMs: 88,
            mode: 'systemone',
        }),
    });
    assert.equal(dismissedRes.verdict, 'APPROVED');
    assert.equal(dismissedRes.findings.length, 0);

    // 3. Borderline confidence becomes non-blocking ADVISORY (COMMENT, not CHANGES_REQUESTED)
    const borderlineRes = await auditPullRequestWithChairs({
        ...baseOpts,
        systemOneFn: async () => ({
            ok: true,
            model: 'vllm-d3:q4_k_m',
            answers: {
                verdict: { type: 'choice', choice: 'confirmed', probabilities: { confirmed: 0.52, dismissed: 0.28, uncertain: 0.20 }, confidence: 0.31 },
                has_concrete_failure: { type: 'noul', noul: 0.55 },
                guards_prevent_failure: { type: 'noul', noul: 0.38 },
                severity: { type: 'choice', choice: 'WARNING', probabilities: { CRITICAL: 0.1, WARNING: 0.6, NIT: 0.3 }, confidence: 0.4 },
            },
            usage: { input_tokens: 710, output_tokens: 0 },
            latencyMs: 91,
            mode: 'systemone',
        }),
    });
    assert.equal(borderlineRes.verdict, 'COMMENT');
    assert.equal(borderlineRes.statusState, 'success');
    assert.equal(borderlineRes.findings.length, 1);
    assert.equal(borderlineRes.findings[0].severity, 'ADVISORY');

    // 4. Timeout fails closed as INCOMPLETE / error status
    const timeoutRes = await auditPullRequestWithChairs({
        ...baseOpts,
        systemOneFn: async () => {
            const err = new Error('The operation was aborted due to timeout');
            err.name = 'AbortError';
            throw err;
        },
    });
    assert.equal(timeoutRes.verdict, 'INCOMPLETE');
    assert.equal(timeoutRes.statusState, 'error');
    assert.match(timeoutRes.summary, /Referee timed out/);

    // 5. Malformed null/boolean probabilities fail closed (INCOMPLETE / error) instead of coercing to 0/1 (W2), and sensitive strings in finding/addition are scrubbed (W6)
    let capturedS1State = '';
    const dummyPat = ['ghp', '1'.repeat(36)].join('_');
    const malformedRes = await auditPullRequestWithChairs({
        ...baseOpts,
        chatJsonFn: async () => ({
            findings: [{
                severity: 'WARNING',
                file,
                line: 2,
                rule: 'MISSING-BUILD',
                description: `Leaked Authorization: Bearer ${dummyPat} in startup`,
                trigger: 'Start container',
            }],
        }),
        systemOneFn: async ({ state }) => {
            capturedS1State = state;
            return {
                ok: true,
                model: 'vllm-d3:q4_k_m',
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: null, dismissed: true } },
                    has_concrete_failure: { noul: null },
                    guards_prevent_failure: { noul: true },
                },
            };
        },
    });
    assert.ok(!capturedS1State.includes(dummyPat), 'Candidate finding tokens must be scrubbed before sending to System-1');
    assert.equal(malformedRes.verdict, 'INCOMPLETE');
    assert.equal(malformedRes.statusState, 'error');
});

function verificationFixture(t, count = 11) {
    const stateDb = openReviewStateDb(':memory:');
    t.after(() => stateDb.close());
    const calls = { primary: 0, triggers: [], events: [], statuses: [] };
    const warnings = Array.from({ length: count }, (_, i) => ({ ...hit, trigger: 'input-' + i }));
    const fixture = {
        pr: structuredClone(reviewPr), diff: patch(wall, original), governance: 'Reviewer policy',
        decide: () => ({ verdict: 'dismissed', reason: 'Handled by caller' }),
        run: options => reviewPullRequest({
            repoSlug: 'Acme/Platform', prNumber: 13, stateDb,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
            fetchImpl: async (url, init) => {
                if (url.endsWith('/pulls/13')) {
                    return jsonResponse(200, init.headers.Accept.includes('diff') ? fixture.diff : fixture.pr);
                }
                if (url.includes('/contents/' + wall)) return jsonResponse(200, original);
                if (url.includes('/contents/SECURITY.md')) return jsonResponse(200, fixture.governance);
                if (url.includes('/contents/')) return jsonResponse(404, '');
                if (url.includes('/statuses/')) calls.statuses.push(JSON.parse(init.body).state);
                else if (url.endsWith('/reviews')) calls.events.push(JSON.parse(init.body).event);
                else assert.fail('Unexpected URL ' + url);
                return jsonResponse(201, { id: 42 });
            },
            chatJsonFn: async (system, input) => {
                if (!system.startsWith('Independently')) {
                    calls.primary++;
                    return { findings: warnings };
                }
                const trigger = input.match(/input-\d+/)[0];
                calls.triggers.push(trigger);
                return fixture.decide(trigger);
            },
            ...options,
        }),
    };
    return { fixture, stateDb, calls };
}

test('PR shadow observes persisted progress only on posted reviews and real resumes', async t => {
    const { fixture, stateDb, calls } = verificationFixture(t);
    const seen = [];
    const observePrShadow = input => {
        const saved = stateDb.queryOne('SELECT verdict FROM pr_reviews');
        const cache = stateDb.queryOne('SELECT payload_json FROM http_etags');
        seen.push({ input, saved: saved?.verdict, checkpoint: Boolean(cache), status: calls.statuses.at(-1) });
    };
    const first = await fixture.run({ observePrShadow });
    const skip = await fixture.run({ observePrShadow });
    const dry = await fixture.run({ observePrShadow, resume: true, dryRun: true });
    assert.equal(skip.data.skipped, true);
    assert.equal(dry.data.dryRun, true);
    assert.equal(seen.length, 1);
    const second = await fixture.run({ observePrShadow, resume: true });
    assert.equal(seen.length, 2);
    for (const [index, result] of [first, second].entries()) {
        const { input, saved, checkpoint, status } = seen[index];
        const { audit, ...progress } = input;
        assert.deepEqual(progress, index === 0
            ? { resume: false, before: 0, after: 7 }
            : { resume: true, before: 7, after: 12 });
        assert.equal(saved, result.data.verdict);
        assert.equal(status, result.data.statusState);
        assert.equal(checkpoint, index === 0);
        assert.deepEqual(audit.coverage, result.data.coverage);
        assert.deepEqual(audit.findings, result.data.findings);
    }
    assert.equal(second.data.coverage.reusedChecks, 6);
    assert.deepEqual(calls.events, ['COMMENT', 'APPROVE']);
    assert.deepEqual(calls.statuses, ['pending', 'error', 'pending', 'success']);
});

test('PR shadow errors cannot undo a posted verdict or interrupt resumption', async t => {
    const { fixture, calls } = verificationFixture(t);
    let observations = 0;
    const observePrShadow = () => {
        observations++;
        if (observations === 1) throw new Error('observer offline');
        return Promise.reject(new Error('observer rejected'));
    };
    const first = await fixture.run({ observePrShadow });
    const second = await fixture.run({ observePrShadow, resume: true });
    assert.equal(observations, 2);
    assert.equal(first.data.verdict, 'INCOMPLETE');
    assert.equal(second.data.verdict, 'APPROVED');
    assert.equal(calls.primary, 1);
    assert.equal(calls.triggers.length, 11);
    assert.deepEqual(calls.statuses, ['pending', 'error', 'pending', 'success']);
});

test('PR shadow ignores static guard results and failed review transactions', async t => {
    const { fixture, calls, stateDb } = verificationFixture(t);
    const seen = [];
    const observePrShadow = input => seen.push(input);
    fixture.diff = patch('SHA256SUMS', 'replaced');
    const blocked = await fixture.run({ observePrShadow, protectedPatterns: ['SHA256SUMS'] });
    assert.equal(blocked.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(calls.primary, 0);
    fixture.diff = patch(wall, original);
    stateDb.run("CREATE TEMP TRIGGER reject_review BEFORE INSERT ON pr_reviews BEGIN SELECT RAISE(ABORT, 'save failed'); END");
    await assert.rejects(fixture.run({ observePrShadow, force: true }), /save failed/);
    assert.equal(calls.primary, 1);
    assert.deepEqual(seen, []);
});

test('a failed earlier window can resume without losing a later blocker or rechecking it', async t => {
    const { fixture, calls, stateDb } = verificationFixture(t);
    fixture.diff = patch('first.js', 'a'.repeat(16_000)) + patch(wall, original + '\n' + 'b'.repeat(16_000));
    const primary = [];
    const checks = [];
    let offline = true;
    const run = options => fixture.run({
        ...options,
        chatJsonFn: async (system, input) => {
            if (system.startsWith('Independently')) {
                checks.push(input.includes('new warning') ? 'early' : 'late');
                return confirmed;
            }
            if (input.includes('File first.js')) {
                primary.push('early');
                if (offline) throw new Error('timeout');
                return { findings: [{ ...hit, file: 'first.js', line: 1, trigger: '', description: 'new warning' }] };
            }
            primary.push('late');
            return { findings: [hit] };
        },
    });
    const first = await run({});
    assert.equal(first.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(first.data.coverage.failedWindows, 1);
    assert.match(first.data.summary, /--resume/);
    const key = 'verification:v1:Acme/Platform#13';
    const saved = () => stateDb.queryOne('SELECT payload_json FROM http_etags WHERE cache_key = ?', [key]);
    assert.deepEqual(JSON.parse(saved().payload_json).windows.map(Boolean), [false, true]);
    assert.equal((await run({})).data.skipped, true);
    offline = false;
    const second = await run({ resume: true });
    assert.equal(second.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(second.data.coverage.failedWindows, 0);
    assert.equal(second.data.coverage.reusedWindows, 1);
    assert.equal(second.data.coverage.reusedChecks, 1);
    assert.deepEqual(primary, ['early', 'early', 'late', 'early']);
    assert.deepEqual(checks, ['late']);
    assert.deepEqual(second.data.findings.map(f => f.severity), ['ADVISORY', 'WARNING']);
    assert.deepEqual(calls.statuses, ['pending', 'failure', 'pending', 'failure']);
    assert.ok(!saved());
    await assert.rejects(run({ resume: true }), /checkpoint|no incomplete/i);
    assert.equal(calls.events.length, 2);
});

test('a blocking verdict retains pending checks across a dry resume and a stale input', async t => {
    const { fixture, calls } = verificationFixture(t, 7);
    fixture.decide = trigger => trigger === 'input-0' ? confirmed : { verdict: 'dismissed', reason: 'Handled' };
    const first = await fixture.run();
    assert.equal(first.data.verdict, 'CHANGES_REQUESTED');
    assert.match(first.data.summary, /--resume/);
    fixture.governance += '!';
    await assert.rejects(fixture.run({ resume: true }), /checkpoint/i);
    fixture.governance = 'Reviewer policy';
    const dry = await fixture.run({ resume: true, dryRun: true });
    assert.equal(dry.data.coverage.reusedChecks, 6);
    assert.deepEqual(calls.events, ['REQUEST_CHANGES']);
    const final = await fixture.run({ resume: true });
    assert.equal(final.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(final.data.findings[0].description, confirmed.failurePath);
    assert.equal(final.data.coverage.reusedChecks, 6);
    assert.deepEqual(calls.triggers.slice(6), ['input-6', 'input-6']);
    assert.doesNotMatch(final.data.summary, /--resume/);
    await assert.rejects(fixture.run({ resume: true }), /checkpoint|no incomplete/i);
});

test('a failed primary window alone is recoverable and cannot initially approve', async t => {
    const { fixture } = verificationFixture(t);
    const first = await fixture.run({ chatJsonFn: async () => { throw new Error('timeout'); } });
    assert.equal(first.data.verdict, 'INCOMPLETE');
    assert.match(first.data.summary, /--resume/);
    const recovered = await fixture.run({ resume: true, chatJsonFn: async () => ({ findings: [] }) });
    assert.equal(recovered.data.verdict, 'APPROVED');
    assert.equal(recovered.data.coverage.reusedWindows, 0);
});

test('stock redistribution needs both arms and the first-piece bound before refuting an overrun', async () => {
    const source = [
        'const MIN_STOCK_TO_LAP_RATIO = 2.5;',
        'const stockForLap = (lapM: number): number => Math.max(stockLenM, lapM * MIN_STOCK_TO_LAP_RATIO);',
        'const footingStockM = stockForLap(lapM);',
        'const usableAdvanceM = Math.max(1.0, footingStockM - lapM);',
        'const staggerShiftM = lineIdx % 2 === 1 ? Math.min(usableAdvanceM * 0.45, Math.max(lapM * 1.5, 1.2)) : 0;',
        'let cursorStartM = runStartM;',
        'let pieceIdx = 0;',
        'let firstPieceTargetLen = footingStockM - staggerShiftM;',
        'if (firstPieceTargetLen < lapM * 2) { firstPieceTargetLen = footingStockM; }',
        'while (cursorStartM < runEndM - 1e-4) {',
        '  const maxPieceLen = pieceIdx === 0 ? firstPieceTargetLen : footingStockM;',
        '  let cursorEndM = Math.min(runEndM, cursorStartM + maxPieceLen);',
        '  if (runEndM - cursorEndM > 1e-4 && runEndM - cursorEndM < lapM * 1.25) {',
        '    cursorEndM = Math.max(',
        '      cursorStartM + lapM * 1.5,',
        '      (cursorStartM + runEndM + lapM) * 0.5,',
        '    );',
        '    cursorEndM = Math.min(runEndM, cursorEndM);',
        '  }',
        '  cursorStartM = cursorEndM - lapM;',
        '}',
    ].join('\n');
    const file = 'src/splice.ts';
    async function check(text, failurePath = 'The redistributed piece can be longer than footingStockM.') {
        const line = text.split('\n').findIndex(row => row.includes('cursorEndM = Math.max(')) + 1;
        return evaluate(null, {
            diffText: patch(file, text), readSource: async () => text,
            chatJsonFn: async system => system.startsWith('Independently')
                ? { ...confirmed, file, line, quote: 'cursorEndM = Math.max(', failurePath }
                : { findings: [{ ...hit, file, line, description: failurePath }] },
        });
    }
    const safe = await check(source);
    assert.equal(safe.verdict, 'COMMENT');
    assert.equal(safe.findings[0].severity, 'ADVISORY');
    assert.match(safe.findings[0].reason, /2\.25/);
    for (const [from, to] of [
        ['2.5;', '2.1;'], ['1.25)', '1.75)'], ['1.5,\n', '2.6,\n'],
        [' * 0.5,', ' * 0.75,'], [' - staggerShiftM', ' + staggerShiftM'],
        ['usableAdvanceM * 0.45', 'usableAdvanceM * -0.45'],
        ['stockForLap(lapM)', 'stockLenM'], ['Math.max(stockLenM', 'Math.min(stockLenM'],
        ['cursorStartM + maxPieceLen', 'cursorStartM + maxPieceLen + lapM'],
        ['cursorStartM = cursorEndM', 'firstPieceTargetLen *= 2; cursorStartM = cursorEndM'],
    ]) {
        const altered = source.replace(from, to);
        assert.notEqual(altered, source);
        assert.equal((await check(altered)).verdict, 'CHANGES_REQUESTED', to);
    }
    assert.equal((await check(source, 'The computed stock can exceed nominal stockBarLengthFt.')).verdict, 'CHANGES_REQUESTED');
});

test('resume completes 11 checks in batches of six and five, reusing only completed work', async t => {
    const { fixture, calls } = verificationFixture(t);
    const first = await fixture.run();
    assert.equal(first.data.verdict, 'INCOMPLETE');
    assert.equal(first.data.findings.length, 5);
    assert.equal(calls.triggers.length, 6);
    assert.match(first.data.summary, /--resume/);
    assert.equal((await fixture.run()).data.skipped, true);
    const second = await fixture.run({ resume: true });
    assert.equal(second.data.verdict, 'APPROVED');
    assert.equal(second.data.coverage.reusedChecks, 6);
    assert.equal(calls.primary, 1);
    assert.deepEqual(calls.triggers, Array.from({ length: 11 }, (_, i) => 'input-' + i));
    assert.deepEqual(calls.events, ['COMMENT', 'APPROVE']);
    assert.deepEqual(calls.statuses, ['pending', 'error', 'pending', 'success']);
    await assert.rejects(fixture.run({ resume: true }), /no incomplete/i);
});

test('resume carries advisories, retries missing decisions and preserves a later blocker', async t => {
    const { fixture, calls } = verificationFixture(t, 7);
    fixture.decide = trigger => {
        if (trigger === 'input-0') throw new Error('unavailable');
        if (trigger === 'input-1') return { verdict: 'uncertain', reason: 'Unknown guard' };
        return { verdict: 'dismissed', reason: 'Guard found' };
    };
    assert.equal((await fixture.run()).data.verdict, 'INCOMPLETE');
    fixture.decide = trigger => trigger === 'input-6' ? confirmed : { verdict: 'dismissed', reason: 'Guard found' };
    const result = await fixture.run({ resume: true });
    assert.equal(result.data.verdict, 'CHANGES_REQUESTED');
    assert.deepEqual(result.data.findings.map(f => f.severity), ['ADVISORY', 'WARNING']);
    assert.deepEqual(calls.triggers.slice(6), ['input-0', 'input-6']);
    assert.equal(calls.events.at(-1), 'REQUEST_CHANGES');
});

test('dry-run leaves the checkpoint intact, multiple resumes progress, and force starts over', async t => {
    const { fixture, calls } = verificationFixture(t, 13);
    await fixture.run();
    const dry = await fixture.run({ resume: true, dryRun: true });
    assert.equal(dry.data.findings.length, 1);
    assert.deepEqual(calls.events, ['COMMENT']);
    assert.equal((await fixture.run({ resume: true })).data.findings.length, 1);
    assert.equal((await fixture.run({ resume: true })).data.verdict, 'APPROVED');
    assert.equal(calls.primary, 1);
    const fresh = await fixture.run({ force: true });
    assert.equal(fresh.data.findings.length, 7);
    assert.equal(calls.primary, 2);
});

test('resume rejects stale inputs and corrupted checkpoint data before posting anything', async t => {
    const { fixture, stateDb, calls } = verificationFixture(t);
    await fixture.run();
    for (const [object, key] of [[fixture, 'diff'], [fixture, 'governance'], [fixture.pr, 'title'],
        [fixture.pr.head, 'sha'], [fixture.pr.base, 'sha']]) {
        const before = object[key];
        object[key] += 'changed';
        await assert.rejects(fixture.run({ resume: true }), /checkpoint|no incomplete/i);
        object[key] = before;
    }
    stateDb.run("UPDATE http_etags SET payload_json = '{}'");
    await assert.rejects(fixture.run({ resume: true }), /checkpoint/i);
    assert.deepEqual(calls.statuses, ['pending', 'error']);
    assert.equal(calls.primary, 1);
});

test('resume is explicit and restricted to one PR', () => {
    const args = ['--repo', 'Acme/Platform', '--pr', '13', '--resume'];
    assert.equal(parseReviewerCliArgs(args).resume, true);
    assert.throws(() => parseReviewerCliArgs([...args, '--force']));
    assert.throws(() => parseReviewerCliArgs(['--resume']));
    assert.throws(() => parseReviewerCliArgs([...args, '--sweep']));
});

test('explicit resume budget completes all 11 checks after a verifier outage, including late blockers', async t => {
    const { fixture, calls } = verificationFixture(t);
    fixture.decide = () => { throw new Error('batch too large'); };
    assert.equal((await fixture.run()).data.verdict, 'INCOMPLETE');
    assert.equal(calls.triggers.length, 6);
    fixture.decide = trigger => trigger === 'input-10' ? confirmed : { verdict: 'dismissed', reason: 'Guard' };
    const result = await fixture.run({ resume: true, resumeChecks: 11 });
    assert.equal(result.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(calls.primary, 1);
    assert.deepEqual(calls.triggers.slice(6), Array.from({ length: 11 }, (_, index) => 'input-' + index));
    assert.deepEqual(calls.events, ['COMMENT', 'REQUEST_CHANGES']);
});

test('resume budget is bounded and never increases the initial review budget', async t => {
    const { fixture, calls } = verificationFixture(t);
    assert.throws(() => parseReviewerCliArgs(['--resume-checks', '11']), /requires --resume/);
    await assert.rejects(fixture.run({ resumeChecks: 11 }), /requires --resume/);
    for (const resumeChecks of [0, -1, 1.1, 25, NaN]) {
        await assert.rejects(fixture.run({ resume: true, resumeChecks }), /between 1 and 24/);
    }
    assert.deepEqual(calls.statuses, []);
});

test('resume caches confirmed System-1 findings (downgraded to NIT) without starving the remaining verification budget (W3)', async t => {
    const { fixture, calls } = verificationFixture(t, 7);
    const s1Triggers = [];
    const s1Fn = async ({ state }) => {
        const trigger = state.match(/input-\d+/)[0];
        s1Triggers.push(trigger);
        const isFinalBlocker = trigger === 'input-6';
        return {
            ok: true,
            model: 'vllm-d3:q4_k_m',
            answers: {
                verdict: { choice: 'confirmed', probabilities: { confirmed: 0.92, dismissed: 0.03, uncertain: 0.05 } },
                has_concrete_failure: { noul: 0.94 },
                guards_prevent_failure: { noul: 0.05 },
                severity: {
                    choice: isFinalBlocker ? 'WARNING' : 'NIT',
                    probabilities: isFinalBlocker
                        ? { CRITICAL: 0.1, WARNING: 0.85, NIT: 0.05 }
                        : { CRITICAL: 0.01, WARNING: 0.09, NIT: 0.90 },
                },
            },
        };
    };

    const first = await fixture.run({ systemOneFn: s1Fn });
    assert.equal(first.data.verdict, 'INCOMPLETE');
    assert.equal(s1Triggers.length, 6);

    const second = await fixture.run({ resume: true, systemOneFn: s1Fn });
    assert.equal(second.data.verdict, 'CHANGES_REQUESTED');
    assert.equal(second.data.coverage.reusedChecks, 6);
    assert.equal(s1Triggers.length, 7, 'Resume must reuse the 6 cached confirmed findings and only adjudicate input-6');
    assert.equal(s1Triggers[6], 'input-6');
    assert.equal(second.data.findings.length, 7);
    assert.equal(calls.primary, 1);
});

test('HTTP 406 oversized diff falls back to paginated /files, withholds auto-approve on omitted patches, and records idempotency', async t => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-pr-406-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));
    const stateDb = openReviewStateDb(path.join(tmpDir, 'state.sqlite'));
    t.after(() => stateDb.close());

    const statuses = [];
    const reviewEvents = [];
    let primaryCalls = 0;

    const runReview = (extra = {}) =>
        reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 16,
            stateDb,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
            fetchImpl: async (url, options = {}) => {
                let response = jsonResponse(201, { id: 901, html_url: 'https://github.com/Acme/Platform/pull/16#review-901' });
                if (url.endsWith('/pulls/16')) {
                    response = options.headers?.Accept?.includes('diff')
                        ? jsonResponse(406, { message: 'Sorry, the diff exceeded the maximum number of lines (20000)' })
                        : jsonResponse(200, { ...reviewPr, number: 16, state: 'open', changed_files: 3 });
                } else if (url.includes('/pulls/16/files?per_page=100') && !url.includes('page=2')) {
                    response = new Response(
                        JSON.stringify([
                            {
                                filename: 'src/openings.ts',
                                status: 'added',
                                additions: 2,
                                deletions: 0,
                                changes: 2,
                                patch: '@@ -0,0 +1,2 @@\n+export const ok = true;\n+export const version = 4;',
                            },
                        ]),
                        {
                            status: 200,
                            headers: {
                                'content-type': 'application/json',
                                link: '<https://api.github.com/repos/Acme/Platform/pulls/16/files?per_page=100&page=2>; rel="next"',
                            },
                        }
                    );
                } else if (url.includes('/pulls/16/files?per_page=100&page=2')) {
                    response = jsonResponse(200, [
                        {
                            filename: 'packages/openings/lab.ts',
                            status: 'added',
                            additions: 0,
                            deletions: 0,
                            changes: 3200,
                        },
                        {
                            filename: 'packages/openings/package.json',
                            status: 'added',
                            additions: 0,
                            deletions: 0,
                            changes: 0,
                        },
                    ]);
                } else if (url.includes('/contents/packages/openings/package.json')) {
                    response = new Response(JSON.stringify({ name: '@acme/openings', private: true, license: 'UNLICENSED' }), {
                        status: 200,
                        headers: { 'content-type': 'text/plain' },
                    });
                } else if (url.includes('/contents/')) {
                    response = jsonResponse(404, { message: 'Not Found' });
                } else if (url.includes('/statuses/')) {
                    statuses.push(JSON.parse(options.body).state);
                } else if (url.endsWith('/reviews')) {
                    const parsed = JSON.parse(options.body);
                    reviewEvents.push(parsed.event);
                }
                return { ok: true, data: { response } };
            },
            chatJsonFn: async () => {
                primaryCalls++;
                return { summary: 'Reviewed openings slice.', findings: [] };
            },
            ...extra,
        });

    const first = await runReview();
    assert.equal(first.data.skipped, false);
    assert.equal(first.data.verdict, 'COMMENT');
    assert.equal(first.data.statusState, 'success');
    assert.equal(first.data.diffTruncated, true);
    assert.equal(first.data.coverage.files, 3);
    assert.equal(first.data.coverage.reviewedFiles, 1);
    assert.equal(first.data.coverage.omittedPatches, 2);
    assert.deepEqual(first.data.coverage.skipped, ['packages/openings/lab.ts', 'packages/openings/package.json']);
    assert.deepEqual(reviewEvents, ['COMMENT']);
    assert.deepEqual(statuses, ['pending', 'success']);
    assert.equal(primaryCalls, 1);

    const second = await runReview();
    assert.equal(second.data.skipped, true);
    assert.equal(primaryCalls, 1);
    assert.deepEqual(statuses, ['pending', 'success']);
});

test('HTTP 406 fallback blocks protected baseline files and invalid private manifests even when GitHub omits their patch', async () => {
    for (const [omittedFile, headContent, expectedRule] of [
        ['SHA256SUMS', null, 'SEALED-BASELINE-IMMUTABILITY'],
        ['packages/openings/package.json', JSON.stringify({ name: '@acme/openings', private: false, license: 'MIT' }), 'MANIFEST-PRIVATE-GUARD'],
    ]) {
        const res = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 16,
            dryRun: true,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
            fetchImpl: async (url, options = {}) => {
                let response = jsonResponse(404, {});
                if (url.endsWith('/pulls/16')) {
                    response = options.headers?.Accept?.includes('diff')
                        ? jsonResponse(406, { message: 'diff too large' })
                        : jsonResponse(200, { ...reviewPr, number: 16, state: 'open', changed_files: 2 });
                } else if (url.includes('/pulls/16/files')) {
                    response = jsonResponse(200, [
                        {
                            filename: 'src/ok.ts',
                            status: 'modified',
                            patch: '@@ -1 +1 @@\n-export const a = 1;\n+export const a = 2;',
                        },
                        {
                            filename: omittedFile,
                            status: 'modified',
                            changes: 0,
                        },
                    ]);
                } else if (headContent && url.includes('/contents/')) {
                    response = new Response(headContent, { status: 200 });
                }
                return { ok: true, data: { response } };
            },
            chatJsonFn: async () => ({ findings: [] }),
        });
        assert.equal(res.data.verdict, 'CHANGES_REQUESTED');
        assert.equal(res.data.statusState, 'failure');
        assert.ok(res.data.findings.some((f) => f.rule === expectedRule), `Expected ${expectedRule}`);
    }
});

test('non-open pull requests are skipped before posting a pending status unless --force is set', async () => {
    const statuses = [];
    let inferred = false;
    const closedResult = await reviewPullRequest({
        repoSlug: 'Acme/Platform',
        prNumber: 27,
        authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'app' }) },
        fetchImpl: async (url, options = {}) => {
            if (url.includes('/statuses/')) statuses.push(JSON.parse(options.body).state);
            if (url.endsWith('/pulls/27')) {
                return { ok: true, data: { response: jsonResponse(200, { ...reviewPr, number: 27, state: 'closed' }) } };
            }
            return { ok: true, data: { response: jsonResponse(404, {}) } };
        },
        chatJsonFn: async () => {
            inferred = true;
            return { findings: [] };
        },
    });
    assert.equal(closedResult.data.skipped, true);
    assert.equal(closedResult.data.state, 'closed');
    assert.equal(inferred, false);
    assert.deepEqual(statuses, []);
});

test('end-to-end reviewPullRequest posts inline suggestions, saves dossier + blocker memory, and invalidates when fixed', async () => {
    const stateDb = openReviewStateDb(':memory:');
    const added = [];
    const invalidated = [];
    const contextEngine = {
        async addMemory(args) {
            const id = 500 + added.length;
            added.push({ id, ...args });
            return { id };
        },
        async invalidateMemory(args) {
            invalidated.push(args);
            return { ok: true };
        },
    };
    const projectMap = parseProjectMap('Acme/Platform=acme-platform');
    const postedReviews = [];
    const sha1 = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
    const sha2 = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    let currentSha = sha1;
    let currentSource = original;
    let currentDiff = patch(wall, original);

    const runOne = (prNum, opts = {}) =>
        reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: prNum,
            stateDb,
            memoryEnabled: true,
            suggestionsEnabled: true,
            projectMap,
            contextEngine,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl: async (url, init = {}) => {
                if (init.method === 'POST' && url.endsWith(`/pulls/${prNum}/reviews`)) {
                    const payload = JSON.parse(init.body);
                    postedReviews.push(payload);
                    return jsonResponse(200, { id: 900 + postedReviews.length, html_url: 'https://github.com/Acme/Platform/pull/60#pullrequestreview-1' });
                }
                if (init.method === 'POST' && url.includes('/statuses/')) {
                    return jsonResponse(201, { state: JSON.parse(init.body).state });
                }
                if (url.endsWith(`/pulls/${prNum}`)) {
                    if (init.headers?.Accept?.includes('diff')) return new Response(currentDiff, { status: 200 });
                    return jsonResponse(200, { ...reviewPr, number: prNum, state: 'open', head: { sha: currentSha } });
                }
                if (url.includes(`/contents/${wall}`)) {
                    return new Response(currentSource, { status: 200 });
                }
                return jsonResponse(404, {});
            },
            chatJsonFn: async (system, user, config) => {
                assert.equal(typeof system, 'string');
                assert.equal(typeof user, 'string');
                assert.ok(config && config.provider === 'ollama');
                if (system.includes('Propose a minimal, safe code fix')) {
                    return {
                        canSuggest: true,
                        startLine: 2,
                        endLine: 2,
                        replacement: '  return wall?.endXZ?.[0] ?? 0;',
                        explanation: 'Guard optional endXZ access.',
                    };
                }
                return {
                    summary: 'Checked calculator',
                    findings: currentSha === sha1 ? [hit] : [],
                };
            },
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'confirmed', probabilities: { confirmed: 0.92, dismissed: 0.05, uncertain: 0.03 } },
                    has_concrete_failure: { noul: 0.88 },
                    guards_prevent_failure: { noul: 0.1 },
                    severity: { choice: 'WARNING' },
                },
            }),
            ...opts,
        });

    try {
        const res1 = await runOne(60);
        assert.equal(res1.data.verdict, 'CHANGES_REQUESTED');
        assert.equal(res1.data.inlineCommentsCount, 1);
        assert.equal(postedReviews[0].comments.length, 1);
        assert.equal(postedReviews[0].comments[0].path, wall);
        assert.equal(postedReviews[0].comments[0].line, 2);
        assert.match(postedReviews[0].comments[0].body, /```suggestion\n {2}return wall\?\.endXZ\?\.\[0\] \?\? 0;\n```/);

        assert.equal(added.length, 1);
        assert.equal(added[0].category, 'blocker');
        assert.equal(added[0].project, 'acme-platform');

        const dossier1 = getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 60 });
        assert.equal(dossier1.findings.length, 1);
        assert.equal(dossier1.findings[0].symbol, 'move');
        assert.equal(dossier1.findings[0].suggestedFix.valid, true);

        // Second commit fixes the issue -> APPROVED + invalidates memory
        currentSha = sha2;
        currentSource = 'export function move(wall) {\n  return wall?.endXZ?.[0] ?? 0;\n}';
        currentDiff = patch(wall, currentSource);

        const res2 = await runOne(60);
        assert.equal(res2.data.verdict, 'APPROVED');
        assert.equal(res2.data.inlineCommentsCount, 0);
        assert.equal(invalidated.length, 1);
        assert.equal(invalidated[0].id, 500);
        assert.equal(getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 60 }).findings.length, 0);
    } finally {
        stateDb.close();
    }
});

test('reviewPullRequest drops inline comments cleanly on HTTP 422 and still publishes verdict and failure status', async () => {
    const stateDb = openReviewStateDb(':memory:');
    const reviewPayloads = [];
    const statuses = [];
    try {
        const res = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 61,
            stateDb,
            suggestionsEnabled: true,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl: async (url, init = {}) => {
                if (init.method === 'POST' && url.endsWith('/pulls/61/reviews')) {
                    const body = JSON.parse(init.body);
                    reviewPayloads.push(body);
                    if (Array.isArray(body.comments) && body.comments.length > 0) {
                        return jsonResponse(422, { message: 'Unprocessable Entity: line out of hunk' });
                    }
                    return jsonResponse(200, { id: 777, html_url: 'https://github.com/Acme/Platform/pull/61#pullrequestreview-777' });
                }
                if (init.method === 'POST' && url.includes('/statuses/')) {
                    statuses.push(JSON.parse(init.body).state);
                    return jsonResponse(201, {});
                }
                if (url.endsWith('/pulls/61')) {
                    if (init.headers?.Accept?.includes('diff')) return new Response(patch(wall, original), { status: 200 });
                    return jsonResponse(200, { ...reviewPr, number: 61, state: 'open' });
                }
                if (url.includes(`/contents/${wall}`)) {
                    return new Response(original, { status: 200 });
                }
                return jsonResponse(404, {});
            },
            chatJsonFn: async (system, user, config) => {
                assert.equal(typeof system, 'string');
                assert.equal(typeof user, 'string');
                assert.ok(config && config.provider === 'ollama');
                if (system.includes('Propose a minimal, safe code fix')) {
                    return {
                        canSuggest: true,
                        startLine: 2,
                        endLine: 2,
                        replacement: '  return wall?.endXZ?.[0] ?? 0;',
                        explanation: 'Guard endXZ.',
                    };
                }
                return { summary: 'Found bug', findings: [hit] };
            },
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'confirmed', probabilities: { confirmed: 0.9, dismissed: 0.05, uncertain: 0.05 } },
                    has_concrete_failure: { noul: 0.9 },
                    guards_prevent_failure: { noul: 0.1 },
                    severity: { choice: 'WARNING' },
                },
            }),
        });

        assert.equal(res.data.verdict, 'CHANGES_REQUESTED');
        assert.equal(res.data.inlineCommentsCount, 0);
        assert.equal(reviewPayloads.length, 2);
        assert.equal(reviewPayloads[0].comments.length, 1);
        assert.equal(reviewPayloads[1].comments, undefined);
        assert.equal(reviewPayloads[1].event, 'REQUEST_CHANGES');
        assert.deepEqual(statuses, ['pending', 'failure']);
    } finally {
        stateDb.close();
    }
});

test('parseReviewerCliArgs accepts --dossier [--all] and rejects invalid combinations', () => {
    const basic = parseReviewerCliArgs(['--dossier', '--repo', 'Acme/Platform', '--pr', '42']);
    assert.equal(basic.dossier, true);
    assert.equal(basic.all, false);
    assert.equal(basic.repo, 'Acme/Platform');
    assert.equal(basic.pr, '42');

    const withAll = parseReviewerCliArgs(['--dossier', '--all', '--repo', 'Acme/Platform', '--pr', '42']);
    assert.equal(withAll.dossier, true);
    assert.equal(withAll.all, true);

    assert.throws(() => parseReviewerCliArgs(['--dossier', '--daemon', '--repo', 'Acme/Platform', '--pr', '42']));
    assert.throws(() => parseReviewerCliArgs(['--all', '--repo', 'Acme/Platform', '--pr', '42']));
    assert.throws(() => parseReviewerCliArgs(['--dossier', '--repo', 'Acme/Platform']));
});

test('closed PR reconciliation runs in reviewPullRequest and sweepOpenPullRequests when memoryEnabled', async () => {
    const stateDb = openReviewStateDb(':memory:');
    const invalidated = [];
    const added = [];
    const contextEngine = {
        async addMemory(args) {
            const id = 800 + added.length;
            added.push({ id, ...args });
            return { id };
        },
        async invalidateMemory(args) {
            invalidated.push(args);
            return { ok: true };
        },
    };
    const projectMap = parseProjectMap('Acme/Platform=acme-platform');
    try {
        // Seed two open PR findings in SQLite + mock context engine
        const { recordPrReviewMemory } = await import('../src/pr-memory.js');
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 70,
            headSha: '1111111111111111111111111111111111111111',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [hit] },
            projectMap,
            contextEngine,
        });
        await recordPrReviewMemory({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 71,
            headSha: '2222222222222222222222222222222222222222',
            audit: { verdict: 'CHANGES_REQUESTED', findings: [hit] },
            projectMap,
            contextEngine,
        });
        assert.equal(added.filter((m) => m.category === 'blocker').length, 2);
        assert.equal(added.filter((m) => m.category === 'lesson').length, 1);

        // 1. Direct reviewPullRequest sees PR #70 is closed
        await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 70,
            stateDb,
            memoryEnabled: true,
            projectMap,
            contextEngine,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl: async (url) => {
                if (url.endsWith('/pulls/70')) return jsonResponse(200, { ...reviewPr, number: 70, state: 'closed' });
                return jsonResponse(404, {});
            },
        });
        assert.equal(invalidated.length, 1);
        assert.equal(invalidated[0].id, 800);

        // 2. sweepOpenPullRequests returns empty open PR list (complete) -> closes PR #71
        await sweepOpenPullRequests({
            repos: ['Acme/Platform'],
            stateDb,
            memoryEnabled: true,
            projectMap,
            contextEngine,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl: async () => jsonResponse(200, []),
        });
        assert.equal(invalidated.length, 2);
        assert.equal(invalidated[1].id, 801);
        assert.equal(getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 70 }).findings.length, 0);
        assert.equal(getPrDossier(stateDb, { repo: 'Acme/Platform', prNumber: 71 }).findings.length, 0);
    } finally {
        stateDb.close();
    }
});

test('reviewPullRequest injects pr_lessons + SymWAL guardrails into prompts and records review telemetry', async () => {
    const stateDb = openReviewStateDb(':memory:');
    const symwalDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-pr-symwal-rev-'));
    const wallFile = 'packages/scene/src/wall.ts';
    const sourceCode = 'export function move(wall) {\n  return wall.endXZ[0];\n}';
    const diffText = [
        `diff --git a/${wallFile} b/${wallFile}`,
        `new file mode 100644`,
        `--- /dev/null`,
        `+++ b/${wallFile}`,
        '@@ -0,0 +1,3 @@',
        '+export function move(wall) {',
        '+  return wall.endXZ[0];',
        '+}',
        '',
    ].join('\n');
    const prPayload = {
        number: 72,
        state: 'open',
        title: 'Guard wall endXZ access',
        body: 'Refactored helper',
        html_url: 'https://github.com/Acme/Platform/pull/72',
        user: { login: 'dev-user' },
        base: { ref: 'main', sha: '0000000000000000000000000000000000000000', repo: { full_name: 'Acme/Platform' } },
        head: { ref: 'feat/wall', sha: 'cccccccccccccccccccccccccccccccccccccccc', repo: { full_name: 'Acme/Platform' } },
        changed_files: 1,
        additions: 1,
        deletions: 1,
    };

    const capturedPrompts = [];
    try {
        upsertLessonRow(stateDb, {
            repo: 'Acme/Platform',
            lessonKey: 'fp:guard-validated',
            kind: 'human_fp_guard',
            rule: 'Do not flag wall.length after validateWall() already asserts non-empty array',
            prNumber: 65,
            summary: 'Validated upstream by schema',
            nowMs: Date.now(),
        });
        recordSymwalPrGuardrail({
            modelId: 'qwen4-35b-a3b:arete-wave82',
            repo: 'Acme/Platform',
            patternKey: 'symwal:fp:style-only',
            category: 'pr_false_positive',
            ruleText: 'Avoid blocking PRs over naming preferences without runtime impact',
            source: 'test',
            storeDir: symwalDir,
        });
        // Non-PR category must NOT leak into PR prompt
        recordSymwalPrGuardrail({
            modelId: 'qwen4-35b-a3b:arete-wave82',
            repo: 'Acme/Platform',
            patternKey: 'symwal:sweep:unrelated',
            category: 'phase_budget',
            ruleText: 'UNRELATED_SWEEP_BUDGET_RULE_SHOULD_NOT_APPEAR',
            source: 'test',
            storeDir: symwalDir,
        });

        const res = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 72,
            stateDb,
            memoryEnabled: true,
            telemetryEnabled: true,
            symwalStoreDir: symwalDir,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl: async (url, init = {}) => {
                if (init.method === 'POST' && url.endsWith('/pulls/72/reviews')) {
                    return jsonResponse(200, { id: 888, html_url: 'https://github.com/Acme/Platform/pull/72#pullrequestreview-888' });
                }
                if (init.method === 'POST' && url.includes('/statuses/')) {
                    return jsonResponse(201, {});
                }
                if (url.endsWith('/pulls/72')) {
                    if (init.headers?.Accept?.includes('diff')) return new Response(diffText, { status: 200 });
                    return jsonResponse(200, prPayload);
                }
                if (url.includes(`/contents/${wallFile}`)) {
                    return new Response(sourceCode, { status: 200 });
                }
                if (url.includes('/issues/72/comments') || url.includes('/pulls/72/reviews') || url.includes('/pulls/72/comments')) {
                    return jsonResponse(200, []);
                }
                return jsonResponse(404, {});
            },
            chatJsonFn: async (system, user) => {
                capturedPrompts.push({ system, user });
                return {
                    summary: 'Checked wall.ts',
                    findings: [
                        {
                            severity: 'WARNING',
                            file: wallFile,
                            line: 2,
                            rule: 'NULL-DEREF-GUARD',
                            trigger: 'wall.endXZ[0]',
                            description: 'Unchecked wall.endXZ index access throws TypeError when wall.endXZ is undefined.',
                        },
                        {
                            severity: 'WARNING',
                            file: wallFile,
                            line: 1,
                            rule: 'SPECULATIVE-NIT',
                            trigger: 'function move(wall)',
                            description: 'Speculative style nit about unclear helper naming.',
                        },
                    ],
                };
            },
            systemOneFn: async (arg) => {
                const text = typeof arg === 'string' ? arg : JSON.stringify(arg ?? {});
                if (text.includes('Speculative style nit')) {
                    return {
                        answers: {
                            verdict: { choice: 'dismissed', probabilities: { confirmed: 0.08, dismissed: 0.88, uncertain: 0.04 } },
                            has_concrete_failure: { noul: 0.1 },
                            guards_prevent_failure: { noul: 0.8 },
                            severity: { choice: 'NIT' },
                        },
                    };
                }
                return {
                    answers: {
                        verdict: { choice: 'confirmed', probabilities: { confirmed: 0.91, dismissed: 0.05, uncertain: 0.04 } },
                        has_concrete_failure: { noul: 0.89 },
                        guards_prevent_failure: { noul: 0.11 },
                        severity: { choice: 'WARNING' },
                    },
                };
            },
        });

        assert.equal(res.data.verdict, 'CHANGES_REQUESTED');
        assert.ok(capturedPrompts.length >= 1);
        const combinedPrompt = `${capturedPrompts[0].system}\n${capturedPrompts[0].user}`;
        assert.match(combinedPrompt, /\[human_fp_guard\] Validated upstream by schema/);
        assert.match(combinedPrompt, /\[pr_false_positive\] Avoid blocking PRs over naming preferences/);
        assert.doesNotMatch(combinedPrompt, /UNRELATED_SWEEP_BUDGET_RULE_SHOULD_NOT_APPEAR/);

        const rows = stateDb.query(
            'SELECT kind, referee_verdict, prob_confirmed, prob_dismissed, prob_failure, prob_guards, outcome FROM pr_training_examples WHERE repo = ? AND pr_number = ? ORDER BY id',
            ['Acme/Platform', 72]
        );
        assert.equal(rows.length, 2);
        const kinds = rows.map((r) => r.kind).sort();
        assert.deepEqual(kinds, ['primary_confirmed', 'primary_dismissed']);
        const confirmedRow = rows.find((r) => r.kind === 'primary_confirmed');
        assert.equal(confirmedRow.referee_verdict, 'confirmed');
        assert.equal(confirmedRow.prob_confirmed, 0.91);
        assert.equal(confirmedRow.outcome, 'pending');
        const dismissedRow = rows.find((r) => r.kind === 'primary_dismissed');
        assert.equal(dismissedRow.referee_verdict, 'dismissed');
        assert.equal(dismissedRow.prob_dismissed, 0.88);
        assert.equal(dismissedRow.outcome, 'false_positive');
    } finally {
        stateDb.close();
        fs.rmSync(symwalDir, { recursive: true, force: true });
    }
});

test('parseReviewerCliArgs accepts --calibration, --export-training, --harvest-feedback and rejects invalid combinations', () => {
    const cal = parseReviewerCliArgs(['--calibration']);
    assert.equal(cal.calibration, true);

    const exp = parseReviewerCliArgs(['--export-training', '--repo', 'Acme/Platform']);
    assert.equal(exp['export-training'], true);
    assert.equal(exp.repo, 'Acme/Platform');

    const harv = parseReviewerCliArgs(['--harvest-feedback', '--repo', 'Acme/Platform', '--pr', '42']);
    assert.equal(harv['harvest-feedback'], true);
    assert.equal(harv.repo, 'Acme/Platform');
    assert.equal(harv.pr, '42');

    assert.throws(() => parseReviewerCliArgs(['--calibration', '--pr', '42']));
    assert.throws(() => parseReviewerCliArgs(['--export-training', '--daemon']));
    assert.throws(() => parseReviewerCliArgs(['--harvest-feedback', '--repo', 'Acme/Platform']));
});

test('reviewPullRequest logs borderline System-1 uncertain candidate without requesting changes when telemetryEnabled', async () => {
    const stateDb = openReviewStateDb(':memory:');
    const targetFile = 'packages/core/src/calc.ts';
    const sourceCode = 'export function calc(n: number) {\n  return n > 0 ? n : 0;\n}';
    const diffText = [
        `diff --git a/${targetFile} b/${targetFile}`,
        'new file mode 100644',
        '--- /dev/null',
        `+++ b/${targetFile}`,
        '@@ -0,0 +1,3 @@',
        '+export function calc(n: number) {',
        '+  return n > 0 ? n : 0;',
        '+}',
        '',
    ].join('\n');
    const prPayload = {
        number: 73,
        state: 'open',
        title: 'Add calc helper',
        body: 'Borderline test',
        html_url: 'https://github.com/Acme/Platform/pull/73',
        user: { login: 'dev-user' },
        base: { ref: 'main', sha: '0000000000000000000000000000000000000000', repo: { full_name: 'Acme/Platform' } },
        head: { ref: 'feat/calc', sha: 'dddddddddddddddddddddddddddddddddddddddd', repo: { full_name: 'Acme/Platform' } },
        changed_files: 1,
        additions: 3,
        deletions: 0,
    };

    try {
        const res = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 73,
            stateDb,
            telemetryEnabled: true,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl: async (url, init = {}) => {
                if (init.method === 'POST' && url.endsWith('/pulls/73/reviews')) {
                    return jsonResponse(200, { id: 889, html_url: 'https://github.com/Acme/Platform/pull/73#pullrequestreview-889' });
                }
                if (init.method === 'POST' && url.includes('/statuses/')) {
                    return jsonResponse(201, {});
                }
                if (url.endsWith('/pulls/73')) {
                    if (init.headers?.Accept?.includes('diff')) return new Response(diffText, { status: 200 });
                    return jsonResponse(200, prPayload);
                }
                if (url.includes(`/contents/${targetFile}`)) {
                    return new Response(sourceCode, { status: 200 });
                }
                if (url.includes('/issues/73/comments') || url.includes('/pulls/73/reviews') || url.includes('/pulls/73/comments')) {
                    return jsonResponse(200, []);
                }
                return jsonResponse(404, {});
            },
            chatJsonFn: async () => ({
                summary: 'Checked calc.ts',
                findings: [
                    {
                        severity: 'WARNING',
                        file: targetFile,
                        line: 2,
                        rule: 'NAN-BORDER',
                        trigger: 'calc(NaN)',
                        description: 'NaN falls through ternary to 0, possibly masking invalid input.',
                    },
                ],
            }),
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'uncertain', probabilities: { confirmed: 0.58, dismissed: 0.30, uncertain: 0.12 } },
                    has_concrete_failure: { noul: 0.52 },
                    guards_prevent_failure: { noul: 0.25 },
                    severity: { choice: 'WARNING' },
                },
            }),
        });

        assert.notEqual(res.data.verdict, 'CHANGES_REQUESTED');
        const rows = stateDb.query(
            'SELECT kind, referee_verdict, prob_confirmed, outcome, outcome_source FROM pr_training_examples WHERE repo = ? AND pr_number = ?',
            ['Acme/Platform', 73]
        );
        assert.equal(rows.length, 1);
        assert.equal(rows[0].kind, 'primary_uncertain');
        assert.equal(rows[0].referee_verdict, 'uncertain');
        assert.equal(rows[0].prob_confirmed, 0.58);
        assert.equal(rows[0].outcome, 'uncertain');
        assert.equal(rows[0].outcome_source, 'referee_uncertain');
    } finally {
        stateDb.close();
    }
});

test('System-1 default 0.85/0.75 cutoffs downgrade 0.78/0.79 to ADVISORY while >=0.85 blocks and env/overrides work', async () => {
    // 1. Threshold resolver defaults, clamping, and explicit overrides
    const defaults = resolveSystemOneThresholds();
    assert.equal(defaults.minConfirmed, 0.85);
    assert.equal(defaults.minFailure, 0.75);
    assert.equal(defaults.maxGuards, 0.45);

    const prevConf = process.env.JEAN_PR_SYSTEMONE_MIN_CONFIRMED;
    const prevFail = process.env.JEAN_PR_SYSTEMONE_MIN_FAILURE;
    const prevGuards = process.env.JEAN_PR_SYSTEMONE_MAX_GUARDS;
    try {
        process.env.JEAN_PR_SYSTEMONE_MIN_CONFIRMED = '1.5';
        process.env.JEAN_PR_SYSTEMONE_MIN_FAILURE = 'invalid';
        process.env.JEAN_PR_SYSTEMONE_MAX_GUARDS = '0.01';
        const clamped = resolveSystemOneThresholds();
        assert.equal(clamped.minConfirmed, 0.99);
        assert.equal(clamped.minFailure, 0.75);
        assert.equal(clamped.maxGuards, 0.05);
    } finally {
        if (prevConf === undefined) delete process.env.JEAN_PR_SYSTEMONE_MIN_CONFIRMED;
        else process.env.JEAN_PR_SYSTEMONE_MIN_CONFIRMED = prevConf;
        if (prevFail === undefined) delete process.env.JEAN_PR_SYSTEMONE_MIN_FAILURE;
        else process.env.JEAN_PR_SYSTEMONE_MIN_FAILURE = prevFail;
        if (prevGuards === undefined) delete process.env.JEAN_PR_SYSTEMONE_MAX_GUARDS;
        else process.env.JEAN_PR_SYSTEMONE_MAX_GUARDS = prevGuards;
    }

    const runWithProbs = async (prNumber, probs, overrides = {}) => {
        const stateDb = openReviewStateDb(':memory:');
        const targetFile = 'packages/core/src/calc.ts';
        const sourceCode = 'export function f(x: number) {\n  return x * 2;\n}';
        const diffText = [
            `diff --git a/${targetFile} b/${targetFile}`,
            'new file mode 100644',
            '--- /dev/null',
            `+++ b/${targetFile}`,
            '@@ -0,0 +1,3 @@',
            '+export function f(x: number) {',
            '+  return x * 2;',
            '+}',
            '',
        ].join('\n');
        const sha = String(prNumber).padStart(40, 'a');
        try {
            const res = await reviewPullRequest({
                repoSlug: 'Acme/Platform',
                prNumber,
                stateDb,
                telemetryEnabled: true,
                authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
                fetchImpl: async (url, init = {}) => {
                    if (init.method === 'POST' && url.endsWith(`/pulls/${prNumber}/reviews`)) {
                        return jsonResponse(200, { id: 900 + prNumber, html_url: `https://github.com/Acme/Platform/pull/${prNumber}#review` });
                    }
                    if (init.method === 'POST' && url.includes('/statuses/')) {
                        return jsonResponse(201, {});
                    }
                    if (url.endsWith(`/pulls/${prNumber}`)) {
                        if (init.headers?.Accept?.includes('diff')) return new Response(diffText, { status: 200 });
                        return jsonResponse(200, {
                            number: prNumber,
                            state: 'open',
                            title: 'Calc update',
                            body: '',
                            html_url: `https://github.com/Acme/Platform/pull/${prNumber}`,
                            user: { login: 'dev-user' },
                            base: { ref: 'main', sha: '0000000000000000000000000000000000000000', repo: { full_name: 'Acme/Platform' } },
                            head: { ref: 'feat/calc', sha, repo: { full_name: 'Acme/Platform' } },
                            changed_files: 1,
                            additions: 3,
                            deletions: 0,
                        });
                    }
                    if (url.includes(`/contents/${targetFile}`)) return new Response(sourceCode, { status: 200 });
                    return jsonResponse(200, []);
                },
                chatJsonFn: async () => ({
                    summary: 'Checked calc.ts',
                    findings: [{ severity: 'WARNING', file: targetFile, line: 2, rule: 'TEST-RULE', trigger: 'f(1)', description: 'Defect.' }],
                }),
                systemOneFn: async () => ({
                    answers: {
                        verdict: { choice: 'confirmed', probabilities: { confirmed: probs.confirmed, dismissed: probs.dismissed ?? 0.05, uncertain: 0.05 } },
                        has_concrete_failure: { noul: probs.failure },
                        guards_prevent_failure: { noul: probs.guards },
                        severity: { choice: 'WARNING' },
                    },
                }),
                ...overrides,
            });
            const telemetryRows = stateDb.query(
                'SELECT kind, outcome, prob_confirmed FROM pr_training_examples WHERE repo = ? AND pr_number = ?',
                ['Acme/Platform', prNumber]
            );
            return { verdict: res.data.verdict, telemetryRows };
        } finally {
            stateDb.close();
        }
    };

    // 2. Borderline confirmed (0.78 / 0.79 / 0.03) downgrades to COMMENT and logs primary_uncertain under default 0.85/0.75
    const downgraded = await runWithProbs(74, { confirmed: 0.78, dismissed: 0.09, failure: 0.79, guards: 0.03 });
    assert.equal(downgraded.verdict, 'COMMENT');
    assert.equal(downgraded.telemetryRows.length, 1);
    assert.equal(downgraded.telemetryRows[0].kind, 'primary_uncertain');
    assert.equal(downgraded.telemetryRows[0].outcome, 'uncertain');
    assert.equal(downgraded.telemetryRows[0].prob_confirmed, 0.78);

    // 3. Explicit lower override allows 0.78 to block
    const overridden = await auditPullRequestWithChairs({
        pr: { title: 'Test', body: '', base: { repo: { private: true } } },
        diffText: 'diff --git a/a.js b/a.js\nnew file mode 100644\n--- /dev/null\n+++ b/a.js\n@@ -0,0 +1,1 @@\n+const x = y.z;\n',
        readSource: async () => 'const x = y.z;\n',
        systemOneMinConfirmed: 0.70,
        systemOneMinFailure: 0.65,
        chatJsonFn: async () => ({
            summary: 'Checked a.js',
            findings: [{ severity: 'WARNING', file: 'a.js', line: 1, rule: 'NULL-DEREF', trigger: 'y undefined', description: 'y may be undefined' }],
        }),
        systemOneFn: async () => ({
            answers: {
                verdict: { choice: 'confirmed', probabilities: { confirmed: 0.78, dismissed: 0.09, uncertain: 0.13 } },
                has_concrete_failure: { noul: 0.79 },
                guards_prevent_failure: { noul: 0.03 },
                severity: { choice: 'WARNING' },
            },
        }),
    });
    assert.equal(overridden.verdict, 'CHANGES_REQUESTED');

    // 4. High confidence (0.95 / 0.93 / 0.00) still blocks cleanly under defaults
    const blocked = await runWithProbs(75, { confirmed: 0.95, dismissed: 0.01, failure: 0.93, guards: 0.00 });
    assert.equal(blocked.verdict, 'CHANGES_REQUESTED');
    assert.equal(blocked.telemetryRows.length, 1);
    assert.equal(blocked.telemetryRows[0].kind, 'primary_confirmed');
    assert.equal(blocked.telemetryRows[0].outcome, 'pending');
});

test('parseLocalRepoMap and HTTP 406 local-git diff + blob fallback synthesize full untruncated diffs and fall back on git errors', async () => {
    const parsedMap = parseLocalRepoMap('Acme/Platform=/tmp/repo-a, Foo/Bar=/tmp/repo-b');
    assert.equal(parsedMap.get('Acme/Platform'), path.resolve('/tmp/repo-a'));
    assert.equal(parsedMap.get('Foo/Bar'), path.resolve('/tmp/repo-b'));
    assert.throws(() => parseLocalRepoMap('Acme/Platform=relative/path'), /must be absolute/);
    assert.throws(() => parseLocalRepoMap('bad-entry-without-equals'), /Invalid JEAN_PR_LOCAL_REPOS/);

    const repoDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-pr-local-git-'));
    const stateDb = openReviewStateDb(':memory:');
    try {
        const git = (args) => execFileSync('git', ['-C', repoDir, ...args], { encoding: 'utf8' }).trim();
        git(['init']);
        git(['config', 'user.name', 'Test User']);
        git(['config', 'user.email', 'test@example.com']);
        fs.mkdirSync(path.join(repoDir, 'src'), { recursive: true });
        fs.writeFileSync(path.join(repoDir, 'src', 'app.js'), 'export function run(v) {\n  return v;\n}\n');
        git(['add', '.']);
        git(['commit', '-m', 'base commit']);
        const baseSha = git(['rev-parse', 'HEAD']);

        fs.writeFileSync(path.join(repoDir, 'src', 'app.js'), 'export function run(v) {\n  return v.trim();\n}\n');
        git(['add', '.']);
        git(['commit', '-m', 'head commit']);
        const headSha = git(['rev-parse', 'HEAD']);

        const contentsRequests = [];
        const localRepoMap = new Map([['Acme/Platform', repoDir]]);
        const prPayload = {
            number: 88,
            state: 'open',
            title: 'Large 406 local git fallback',
            body: 'Verify full diff',
            html_url: 'https://github.com/Acme/Platform/pull/88',
            user: { login: 'dev-user' },
            base: { ref: 'main', sha: baseSha, repo: { full_name: 'Acme/Platform', private: true } },
            head: { ref: 'feat/local-diff', sha: headSha, repo: { full_name: 'Acme/Platform' } },
            changed_files: 1,
        };

        const fetchImpl = async (url, init = {}) => {
            if (url.includes('/contents/')) {
                contentsRequests.push(url);
                return jsonResponse(404, '');
            }
            if (init.method === 'POST' && url.endsWith('/pulls/88/reviews')) {
                return jsonResponse(200, { id: 8801, html_url: 'https://github.com/Acme/Platform/pull/88#review' });
            }
            if (init.method === 'POST' && url.includes('/statuses/')) {
                return jsonResponse(201, {});
            }
            if (url.endsWith('/pulls/88')) {
                if ((init.headers?.Accept || '').includes('diff')) {
                    return jsonResponse(406, { message: 'Sorry, the diff exceeded the maximum number of lines (20000).' });
                }
                return jsonResponse(200, prPayload);
            }
            if (url.endsWith('/pulls/88/files?per_page=100')) {
                return jsonResponse(200, [{ filename: 'src/app.js', status: 'modified', patch: '@@ -1,3 +1,3 @@\n export function run(v) {\n-  return v;\n+  return v.trim();\n }' }]);
            }
            return jsonResponse(404, {});
        };

        const res = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 88,
            stateDb,
            localRepoMap,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => ({
                summary: 'Reviewed full local diff.',
                findings: [{
                    severity: 'WARNING',
                    file: 'src/app.js',
                    line: 2,
                    rule: 'NULL-DEREF',
                    trigger: 'run(undefined)',
                    description: 'Calling v.trim() throws when v is undefined.',
                }],
            }),
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.05, dismissed: 0.91, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.1 },
                    guards_prevent_failure: { noul: 0.85 },
                    severity: { choice: 'NIT' },
                },
            }),
        });

        assert.equal(res.data.verdict, 'APPROVED');
        assert.equal(res.data.coverage.omittedPatches, 0);
        assert.equal(res.data.coverage.omitted, 0);
        assert.ok(contentsRequests.every((u) => !u.includes('/contents/src/app.js')));

        // When gitSyncRunner fails, HTTP 406 cleanly falls back to GitHub /pulls/88/files
        const fallbackRes = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 88,
            stateDb,
            force: true,
            localRepoMap,
            gitSyncRunner: () => {
                throw new Error('git unavailable');
            },
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => ({ summary: 'Reviewed /files fallback.', findings: [] }),
        });
        assert.equal(fallbackRes.data.verdict, 'APPROVED');
    } finally {
        stateDb.close();
        fs.rmSync(repoDir, { recursive: true, force: true });
    }
});

test('reviewPullRequest --resume stays compatible with legacy /files 406 checkpoints even after localRepoMap is enabled', async () => {
    const repoDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-pr-legacy-resume-'));
    const stateDb = openReviewStateDb(':memory:');
    try {
        const git = (args) => execFileSync('git', ['-C', repoDir, ...args], { encoding: 'utf8' }).trim();
        git(['init']);
        git(['config', 'user.name', 'Test User']);
        git(['config', 'user.email', 'test@example.com']);
        fs.mkdirSync(path.join(repoDir, 'src'), { recursive: true });
        fs.writeFileSync(path.join(repoDir, 'src', 'legacy.js'), 'export function f(x) {\n  return 0;\n}\n');
        git(['add', '.']);
        git(['commit', '-m', 'base']);
        const baseSha = git(['rev-parse', 'HEAD']);

        const bodyLines = Array.from({ length: 8 }, (_, i) => `export const v${i} = x => x.k${i} + ${i};`);
        const fullHead = bodyLines.join('\n') + '\n';
        fs.writeFileSync(path.join(repoDir, 'src', 'legacy.js'), fullHead);
        git(['add', '.']);
        git(['commit', '-m', 'head']);
        const headSha = git(['rev-parse', 'HEAD']);

        const legacyPatch = `@@ -1,3 +1,${bodyLines.length} @@\n-export function f(x) {\n-  return 0;\n-}\n` + bodyLines.map((l) => `+${l}`).join('\n');
        const prPayload = {
            number: 89,
            state: 'open',
            title: 'Legacy 406 checkpoint',
            body: '',
            html_url: 'https://github.com/Acme/Platform/pull/89',
            user: { login: 'dev-user' },
            base: { ref: 'main', sha: baseSha, repo: { full_name: 'Acme/Platform', private: true } },
            head: { ref: 'feat/legacy-406', sha: headSha, repo: { full_name: 'Acme/Platform' } },
            changed_files: 2,
        };

        const fetchImpl = async (url, init = {}) => {
            if (url.includes('/contents/src/legacy.js')) return new Response(fullHead, { status: 200 });
            if (url.includes('/contents/')) return jsonResponse(404, '');
            if (init.method === 'POST' && url.endsWith('/pulls/89/reviews')) {
                return jsonResponse(200, { id: 8901, html_url: 'https://github.com/Acme/Platform/pull/89#review' });
            }
            if (init.method === 'POST' && url.includes('/statuses/')) return jsonResponse(201, {});
            if (url.endsWith('/pulls/89')) {
                if ((init.headers?.Accept || '').includes('diff')) return jsonResponse(406, 'too large');
                return jsonResponse(200, prPayload);
            }
            if (url.endsWith('/pulls/89/files?per_page=100')) {
                return jsonResponse(200, [
                    { filename: 'src/legacy.js', status: 'modified', patch: legacyPatch },
                    { filename: 'src/huge.bin', status: 'modified' },
                ]);
            }
            return jsonResponse(404, {});
        };

        let primaryCalls = 0;
        const findings = bodyLines.map((lineText, idx) => ({
            severity: 'WARNING',
            file: 'src/legacy.js',
            line: idx + 1,
            rule: `R${idx}`,
            trigger: `f${idx}(null)`,
            description: `Dereferences null at ${lineText}`,
        }));

        const firstRun = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 89,
            stateDb,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => {
                primaryCalls += 1;
                return { summary: 'Checked legacy', findings };
            },
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.04, dismissed: 0.92, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.05 },
                    guards_prevent_failure: { noul: 0.9 },
                    severity: { choice: 'NIT' },
                },
            }),
        });
        assert.equal(firstRun.data.verdict, 'INCOMPLETE');
        assert.equal(firstRun.data.coverage.omittedPatches, 1);

        const resumedRun = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 89,
            resume: true,
            resumeChecks: 12,
            stateDb,
            localRepoMap: new Map([['Acme/Platform', repoDir]]),
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => assert.fail('must reuse completed primary window on resume'),
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.04, dismissed: 0.92, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.05 },
                    guards_prevent_failure: { noul: 0.9 },
                    severity: { choice: 'NIT' },
                },
            }),
        });
        assert.equal(primaryCalls, 1);
        assert.equal(resumedRun.data.verdict, 'COMMENT');
        assert.equal(resumedRun.data.coverage.reusedWindows, 1);
        assert.equal(resumedRun.data.coverage.reusedChecks, 6);
    } finally {
        stateDb.close();
        fs.rmSync(repoDir, { recursive: true, force: true });
    }
});

test('sweepOpenPullRequests auto-resumes budget-exhausted INCOMPLETE checkpoints cleanly without looping on timeout failures', async () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const makeSrcLines = Array.from({ length: 8 }, (_, i) => `export const f${i} = x => x.p${i};`);
        const srcCode = makeSrcLines.join('\n') + '\n';
        const diff90 = [
            'diff --git a/src/auto.js b/src/auto.js',
            'new file mode 100644',
            '--- /dev/null',
            '+++ b/src/auto.js',
            `@@ -0,0 +1,${makeSrcLines.length} @@`,
            ...makeSrcLines.map((l) => `+${l}`),
            '',
        ].join('\n');

        const pr90 = {
            number: 90,
            draft: false,
            state: 'open',
            title: 'Auto resume budget',
            body: '',
            html_url: 'https://github.com/Acme/Platform/pull/90',
            user: { login: 'dev-user' },
            base: { ref: 'main', sha: '1111111111111111111111111111111111111111', repo: { full_name: 'Acme/Platform', private: true } },
            head: { ref: 'feat/auto-resume', sha: '2222222222222222222222222222222222222222', repo: { full_name: 'Acme/Platform' } },
            changed_files: 1,
        };
        const pr91 = {
            number: 91,
            draft: false,
            state: 'open',
            title: 'Timed out incomplete',
            body: '',
            html_url: 'https://github.com/Acme/Platform/pull/91',
            user: { login: 'dev-user' },
            base: { ref: 'main', sha: '1111111111111111111111111111111111111111', repo: { full_name: 'Acme/Platform', private: true } },
            head: { ref: 'feat/timeout-no-auto', sha: '3333333333333333333333333333333333333333', repo: { full_name: 'Acme/Platform' } },
            changed_files: 1,
        };

        stateDb.run(
            'INSERT INTO pr_reviews (repo, pr_number, head_sha, verdict, status_state, findings_count, review_id, auth_mode, model_chain, summary, reviewed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ['Acme/Platform', 91, pr91.head.sha, 'INCOMPLETE', 'error', 1, 910, 'github-app', 'qwen', 'Referee timed out. Retry with --force.', Date.now()]
        );

        const fetchImpl = async (url, init = {}) => {
            if (url.includes('/pulls?state=open&per_page=100')) return jsonResponse(200, [pr90, pr91]);
            if (url.endsWith('/pulls/90')) {
                if ((init.headers?.Accept || '').includes('diff')) return new Response(diff90, { status: 200 });
                return jsonResponse(200, pr90);
            }
            if (url.includes('/contents/src/auto.js')) return new Response(srcCode, { status: 200 });
            if (init.method === 'POST' && url.endsWith('/pulls/90/reviews')) {
                return jsonResponse(200, { id: 9001, html_url: 'https://github.com/Acme/Platform/pull/90#review' });
            }
            if (init.method === 'POST' && url.includes('/statuses/')) return jsonResponse(201, {});
            return jsonResponse(404, {});
        };

        const findings = makeSrcLines.map((l, idx) => ({
            severity: 'WARNING',
            file: 'src/auto.js',
            line: idx + 1,
            rule: `R${idx}`,
            trigger: `f${idx}(null)`,
            description: `Unsafe access on ${l}`,
        }));

        let primaryCalls = 0;
        const sweep1 = await sweepOpenPullRequests({
            repos: ['Acme/Platform'],
            stateDb,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => {
                primaryCalls += 1;
                return { summary: 'Checked auto.js', findings };
            },
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.03, dismissed: 0.93, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.05 },
                    guards_prevent_failure: { noul: 0.9 },
                    severity: { choice: 'NIT' },
                },
            }),
        });
        assert.equal(sweep1.data.actionsCount, 1);
        assert.equal(sweep1.data.results[0].data.verdict, 'INCOMPLETE');

        const sweep2 = await sweepOpenPullRequests({
            repos: ['Acme/Platform'],
            stateDb,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => assert.fail('must reuse window during auto-resume'),
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.03, dismissed: 0.93, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.05 },
                    guards_prevent_failure: { noul: 0.9 },
                    severity: { choice: 'NIT' },
                },
            }),
        });
        assert.equal(primaryCalls, 1);
        assert.equal(sweep2.data.actionsCount, 1);
        assert.equal(sweep2.data.results[0].data.verdict, 'APPROVED');
        assert.equal(sweep2.data.results[0].data.coverage.reusedChecks, 6);

        const sweep3 = await sweepOpenPullRequests({
            repos: ['Acme/Platform'],
            stateDb,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => assert.fail('no pending review after auto-resume completed'),
        });
        assert.equal(sweep3.data.actionsCount, 0);
    } finally {
        stateDb.close();
    }
});

test('reviewPullRequest --resume stays valid with memoryEnabled=true and telemetryEnabled=true when pass1 mutates pr_lessons', async () => {
    const stateDb = openReviewStateDb(':memory:');
    try {
        const makeSrcLines = Array.from({ length: 8 }, (_, i) => `export const g${i} = x => x.m${i};`);
        const srcCode = makeSrcLines.join('\n') + '\n';
        const diff92 = [
            'diff --git a/src/memresume.js b/src/memresume.js',
            'new file mode 100644',
            '--- /dev/null',
            '+++ b/src/memresume.js',
            `@@ -0,0 +1,${makeSrcLines.length} @@`,
            ...makeSrcLines.map((l) => `+${l}`),
            '',
        ].join('\n');

        const pr92 = {
            number: 92,
            state: 'open',
            title: 'Memory-enabled resume checkpoint stability',
            body: '',
            html_url: 'https://github.com/Acme/Platform/pull/92',
            user: { login: 'dev-user' },
            base: { ref: 'main', sha: '1111111111111111111111111111111111111111', repo: { full_name: 'Acme/Platform', private: true } },
            head: { ref: 'feat/mem-resume', sha: '4444444444444444444444444444444444444444', repo: { full_name: 'Acme/Platform' } },
            changed_files: 1,
        };

        const fetchImpl = async (url, init = {}) => {
            if (url.endsWith('/pulls/92')) {
                if ((init.headers?.Accept || '').includes('diff')) return new Response(diff92, { status: 200 });
                return jsonResponse(200, pr92);
            }
            if (url.includes('/contents/src/memresume.js')) return new Response(srcCode, { status: 200 });
            if (init.method === 'POST' && url.endsWith('/pulls/92/reviews')) {
                return jsonResponse(200, { id: 9201, html_url: 'https://github.com/Acme/Platform/pull/92#review' });
            }
            if (init.method === 'POST' && url.includes('/statuses/')) return jsonResponse(201, {});
            return jsonResponse(404, {});
        };

        const findings = makeSrcLines.map((l, idx) => ({
            severity: 'WARNING',
            file: 'src/memresume.js',
            line: idx + 1,
            rule: `MEM_RULE_${idx}`,
            trigger: `g${idx}(null)`,
            description: `Dereferences null at ${l}`,
        }));

        const beforeLessonsLen = formatRepoLessonsForPrompt(stateDb, 'Acme/Platform').length;
        const pass1 = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 92,
            stateDb,
            memoryEnabled: true,
            telemetryEnabled: true,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => ({ summary: 'Checked memresume.js', findings }),
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.04, dismissed: 0.92, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.05 },
                    guards_prevent_failure: { noul: 0.9 },
                    severity: { choice: 'NIT' },
                },
            }),
        });
        assert.equal(pass1.data.verdict, 'INCOMPLETE');
        assert.equal(pass1.data.coverage.pendingWork, true);
        const afterLessonsLen = formatRepoLessonsForPrompt(stateDb, 'Acme/Platform').length;
        assert.notEqual(afterLessonsLen, beforeLessonsLen);

        const pass2 = await reviewPullRequest({
            repoSlug: 'Acme/Platform',
            prNumber: 92,
            resume: true,
            resumeChecks: 12,
            stateDb,
            memoryEnabled: true,
            telemetryEnabled: true,
            authProvider: { resolveForRepo: async () => ({ token: 'test', mode: 'github-app' }) },
            fetchImpl,
            chatJsonFn: async () => assert.fail('must reuse window even after pass1 updated pr_lessons'),
            systemOneFn: async () => ({
                answers: {
                    verdict: { choice: 'dismissed', probabilities: { confirmed: 0.04, dismissed: 0.92, uncertain: 0.04 } },
                    has_concrete_failure: { noul: 0.05 },
                    guards_prevent_failure: { noul: 0.9 },
                    severity: { choice: 'NIT' },
                },
            }),
        });
        assert.equal(pass2.data.verdict, 'APPROVED');
        assert.equal(pass2.data.coverage.pendingWork, false);
        assert.equal(pass2.data.coverage.reusedWindows, 1);
        assert.equal(pass2.data.coverage.reusedChecks, 6);
    } finally {
        stateDb.close();
    }
});
