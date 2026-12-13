import assert from 'node:assert/strict';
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
} from '../src/pr-reviewer.js';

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

test('auditPullRequestWithChairs fails closed when referee errors or omits verifiedFindings, and downgrades verified false positives (C1-1)', async () => {
    const pr = {
        number: 12,
        title: 'chore(ci): bump checkout action',
        body: 'Bumps actions/checkout',
        user: { login: 'dependabot[bot]' },
        head: { ref: 'dependabot/checkout', sha: 'abcdef1234567' },
        base: { ref: 'main', repo: { private: true } },
    };

    // 1. Clean Qwen 4 pass skips referee
    let calls = 0;
    const cleanAudit = await auditPullRequestWithChairs({
        pr,
        diffText: '+++ b/.github/workflows/ci.yml\n+- uses: actions/checkout@v5\n',
        chatJsonFn: async () => {
            calls++;
            return { summary: 'Safe action version bump.', findings: [] };
        },
    });
    assert.equal(calls, 1);
    assert.equal(cleanAudit.verdict, 'APPROVED');

    // 2. Referee downgrades speculative WARNING to NIT -> APPROVED
    let step = 0;
    const downgradedAudit = await auditPullRequestWithChairs({
        pr,
        diffText: '+++ b/src/app.js\n+const x = 1;\n',
        chatJsonFn: async () => {
            step++;
            if (step === 1) {
                return {
                    summary: 'Checked app.js',
                    findings: [{ severity: 'WARNING', file: 'src/app.js', rule: 'STYLE', description: 'Unused variable x' }],
                };
            }
            return {
                verifiedFindings: [{ severity: 'NIT', file: 'src/app.js', rule: 'STYLE', description: 'Minor unused const' }],
            };
        },
    });
    assert.equal(step, 2);
    assert.equal(downgradedAudit.verdict, 'APPROVED');

    // 3. Fail-closed: Referee returns key-drifted { findings: [...] } without verifiedFindings -> retains CRITICAL!
    let driftStep = 0;
    const failClosedDrift = await auditPullRequestWithChairs({
        pr,
        diffText: '+++ b/src/auth.js\n+bypass();\n',
        chatJsonFn: async () => {
            driftStep++;
            if (driftStep === 1) {
                return {
                    summary: 'Auth bypass',
                    findings: [{ severity: 'CRITICAL', file: 'src/auth.js', rule: 'AUTH', description: 'Unauthenticated bypass' }],
                };
            }
            return { findings: [] };
        },
    });
    assert.equal(failClosedDrift.verdict, 'CHANGES_REQUESTED');
    assert.equal(failClosedDrift.statusState, 'failure');
    assert.equal(failClosedDrift.findings[0].severity, 'CRITICAL');

    // 4. Fail-closed: Referee throws timeout -> retains CRITICAL!
    let errStep = 0;
    const failClosedErr = await auditPullRequestWithChairs({
        pr,
        diffText: '+++ b/src/auth.js\n+bypass();\n',
        chatJsonFn: async () => {
            errStep++;
            if (errStep === 1) {
                return {
                    summary: 'Auth bypass',
                    findings: [{ severity: 'CRITICAL', file: 'src/auth.js', rule: 'AUTH', description: 'Unauthenticated bypass' }],
                };
            }
            throw new Error('1st Chair timeout');
        },
    });
    assert.equal(failClosedErr.verdict, 'CHANGES_REQUESTED');
    assert.equal(failClosedErr.statusState, 'failure');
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
    assert.ok(reviewsPosted[0].body.includes('PARTIAL LLM WINDOW'));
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
