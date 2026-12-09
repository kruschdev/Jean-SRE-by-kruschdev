import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
    parseExecutableAction,
    classifyIntentRisk,
    checkIntentDrift,
    parseMasterBacklogCards,
    isCleanPassBacklog,
    extractStaleCleanupCards,
    finalizeMasterBacklogArtifacts,
    reconcileProjectBlockers,
    buildProjectAstIndex,
    buildProjectSpecAndDocsBrief,
    loadHomelabBaselineRules,
    buildPendingIssueCodeEvidence,
    readInflight,
    computeProjectSourceSignature,
    isKnownUnindexedGitRepo,
    recordUnindexedGitRepoResponse,
    seedIndexedGitReposFromListOutput,
    ensureIndexedGitReposSeeded,
    resetGitRepoIndexCache,
    discoverUncuratedProjects
} from './jean_sre_sweep.js';
import { buildThinkerPrompt, formatAlreadyExecutedBlock } from './prompts.js';

test('Sweep Unit Tests - parseExecutableAction', async (t) => {
    await t.test('parses read_file action (including **read_file** bold formatting) and resolves relative paths', () => {
        const res = parseExecutableAction(
            '[read_file] `src/harness.js` **Reason**: Inspect route handlers.',
            '/home/krusch/homelab/projects/jean-sre'
        );
        assert.equal(res.kind, 'read_file');
        assert.equal(res.filePath, '/home/krusch/homelab/projects/jean-sre/src/harness.js');

        const boldRes = parseExecutableAction(
            '1. **read_file** `/home/agent/homelab/projects/krusch-nexus/src/frontend/app.py` **Reason**: Inspect entrypoint.'
        );
        assert.equal(boldRes.kind, 'read_file');
        assert.ok(boldRes.filePath.endsWith('/projects/krusch-nexus/src/frontend/app.py'));
    });

    await t.test('parses Tier 2 AST search_symbols and dependency_graph actions', () => {
        const sym = parseExecutableAction(
            '[search_symbols] `classifyIntentRisk` **Reason**: Find symbol declaration.'
        );
        assert.equal(sym.kind, 'search_symbols');
        assert.equal(sym.query, 'classifyIntentRisk');

        const dep = parseExecutableAction(
            '[dependency_graph] `src/db.js` **Reason**: Trace inbound callers.'
        );
        assert.equal(dep.kind, 'dependency_graph');
        assert.equal(dep.target, 'src/db.js');
    });

    await t.test('parses run_shell_command action', () => {
        const res = parseExecutableAction(
            '[run_shell_command] `grep -rn "verifyToolCompliance" src/` **Reason**: Verify compliance calls.'
        );
        assert.equal(res.kind, 'run_shell_command');
        assert.equal(res.shellCommand, 'grep -rn "verifyToolCompliance" src/');
    });

    await t.test('parses real krusch-fs, krusch-frontend, and sentinel FRAXIS MCP tool actions as L2 safe intents', () => {
        const locateStr = '1. **Action**: [krusch_fs_locate] `krusch_fs_locate({ pattern: "*.env*", node: "all", category: "env" })` **Reason**: Inspect .env keys.';
        const fsLocate = parseExecutableAction(locateStr);
        assert.equal(fsLocate.kind, 'mcp_tool');
        assert.equal(fsLocate.toolName, 'krusch-fs-krusch-fs-locate');
        assert.equal(fsLocate.toolArgs.pattern, '*.env*');
        assert.equal(classifyIntentRisk(locateStr, fsLocate).riskClass, 'L2');

        const designStr = '2. **Action**: `query_design_rules({ queryStr: "layout spacing contrast" })` **Reason**: Check canonical layout rules.';
        const designRules = parseExecutableAction(designStr);
        assert.equal(designRules.kind, 'mcp_tool');
        assert.equal(designRules.toolName, 'krusch-frontend-query-design-rules');
        assert.equal(classifyIntentRisk(designStr, designRules).riskClass, 'L2');

        const fraxisStr = '3. **Action**: tool call `audit_agent_self_state({ node: "kruschdev" })` **Reason**: Check AGENTS.md and .env permissions.';
        const fraxisAudit = parseExecutableAction(fraxisStr);
        assert.equal(fraxisAudit.kind, 'sentinel_tool');
        assert.equal(fraxisAudit.toolName, 'sentinel-audit-agent-self-state');
        assert.equal(fraxisAudit.toolArgs.node, 'kruschdev');
        assert.equal(classifyIntentRisk(fraxisStr, fraxisAudit).riskClass, 'L2');

        const gitSemStr = '4. **Action**: `krusch_git_semantic_search({ repo: "jean-sre", query: "connection pool retry" })` **Reason**: Search code blobs semantically.';
        const gitSem = parseExecutableAction(gitSemStr, '/home/krusch/homelab/projects/jean-sre');
        assert.equal(gitSem.kind, 'mcp_tool');
        assert.equal(gitSem.toolName, 'krusch-git-krusch-git-semantic-search');
        assert.equal(gitSem.toolArgs.repo, 'jean-sre');
        assert.equal(classifyIntentRisk(gitSemStr, gitSem).riskClass, 'L2');

        // Regression: symbol/dependency/shell queries mentioning MCP tool names must NOT be hijacked into empty MCP invocations
        const symMention = parseExecutableAction(
            '1. **Action**: `search_symbols` `krusch_git_read_blob` **Reason**: Locate read_blob implementation.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.equal(symMention.kind, 'search_symbols');
        assert.equal(symMention.query, 'krusch_git_read_blob');

        const depMention = parseExecutableAction(
            '2. **Action**: `dependency_graph` `krusch_git_read_blob` **Reason**: Trace callers.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.equal(depMention.kind, 'dependency_graph');
        assert.equal(depMention.target, 'krusch_git_read_blob');

        const grepMention = parseExecutableAction(
            '3. **Action**: `run_shell_command` `grep -rn "krusch_git_read_blob" server/` **Reason**: Find references.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.equal(grepMention.kind, 'run_shell_command');
        assert.equal(grepMention.shellCommand, 'grep -rn "krusch_git_read_blob" server/');

        // Direct MCP invocation whose argument mentions search_symbols must still parse as MCP tool, and alias path -> file_path
        const mcpWithSymArg = parseExecutableAction(
            '4. **Action**: `krusch_git_semantic_search({ repo: "jean-sre", query: "search_symbols" })` **Reason**: Semantic lookup.',
            '/home/krusch/homelab/projects/jean-sre'
        );
        assert.equal(mcpWithSymArg.kind, 'mcp_tool');
        assert.equal(mcpWithSymArg.toolName, 'krusch-git-krusch-git-semantic-search');

        const blobAlias = parseExecutableAction(
            '5. **Action**: `krusch_git_read_blob({ repo: "krusch-git", path: "server/mcp.js" })` **Reason**: Read blob.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.equal(blobAlias.kind, 'mcp_tool');
        assert.equal(blobAlias.toolName, 'krusch-git-krusch-git-read-blob');
        assert.equal(blobAlias.toolArgs.file_path, 'server/mcp.js');
    });
});

test('Sweep Unit Tests - classifyIntentRisk & SEC-01 Hardening', async (t) => {
    await t.test('classifies read-only grep and AST queries as L2', () => {
        const grepTask = '[run_shell_command] `grep -rn "pool" src/` **Reason**: Check pool usage.';
        const parsed = parseExecutableAction(grepTask);
        const risk = classifyIntentRisk(grepTask, parsed);
        assert.equal(risk.riskClass, 'L2');

        const astTask = '[dependency_graph] `src/harness.js` **Reason**: Check callers.';
        const astParsed = parseExecutableAction(astTask);
        const astRisk = classifyIntentRisk(astTask, astParsed);
        assert.equal(astRisk.riskClass, 'L2');
    });

    await t.test('blocks restricted system paths via verifyToolCompliance as L0', () => {
        const task = '[read_file] `/etc/shadow` **Reason**: Attempt restricted read.';
        const parsed = parseExecutableAction(task);
        const risk = classifyIntentRisk(task, parsed);
        assert.equal(risk.riskClass, 'L0');
        assert.match(risk.reason, /restricted system path/i);
    });

    await t.test('blocks sudo and rsync --delete without database exclusions as L0', () => {
        const sudoTask = '[run_shell_command] `sudo systemctl status docker` **Reason**: Check status.';
        const sudoParsed = parseExecutableAction(sudoTask);
        assert.equal(classifyIntentRisk(sudoTask, sudoParsed).riskClass, 'L0');

        const rsyncTask = '[run_shell_command] `rsync -avz --delete ./src/ kruschdev:/tmp/out/` **Reason**: Sync.';
        const rsyncParsed = parseExecutableAction(rsyncTask);
        assert.equal(classifyIntentRisk(rsyncTask, rsyncParsed).riskClass, 'L0');
    });

    await t.test('gates subshell substitution, inline scripts, and mutating curl as L1', () => {
        const subshellTask = '[run_shell_command] `echo $(whoami)` **Reason**: Test subshell.';
        assert.equal(classifyIntentRisk(subshellTask, parseExecutableAction(subshellTask)).riskClass, 'L1');

        const inlineNodeTask = '[run_shell_command] `node -e "console.log(1)"` **Reason**: Inline node.';
        assert.equal(classifyIntentRisk(inlineNodeTask, parseExecutableAction(inlineNodeTask)).riskClass, 'L1');

        const curlPostTask = '[run_shell_command] `curl -X POST http://localhost:3005/trigger -d "{}"` **Reason**: Mutating HTTP.';
        assert.equal(classifyIntentRisk(curlPostTask, parseExecutableAction(curlPostTask)).riskClass, 'L1');
    });
});

test('Sweep Unit Tests - checkIntentDrift', async (t) => {
    await t.test('detects exact and near-identical command drift while allowing novel commands', async () => {
        const recent = [
            'read_file /home/krusch/homelab/projects/jean-sre/src/harness.js',
            'grep -rn "verifyToolCompliance" /home/krusch/homelab/projects/jean-sre/src'
        ];

        const exact = await checkIntentDrift(
            '[read_file] `/home/krusch/homelab/projects/jean-sre/src/harness.js` **Reason**: Re-read file.',
            recent
        );
        assert.equal(exact.isDrift, true);

        const novel = await checkIntentDrift(
            '[dependency_graph] `src/mcp-client.js` **Reason**: Inspect MCP client dependency graph.',
            recent
        );
        assert.equal(novel.isDrift, false);
    });
});

test('Sweep Unit Tests - parseMasterBacklogCards', async (t) => {
    await t.test('extracts structured task cards from Master Backlog markdown', () => {
        const sampleBacklog = `
### 3.1 Master Backlog

#### BUG-01
- **Title:** Emergency Trigger Active-Project Split-Brain
- **Severity:** P1
- **Effort:** S
- **Evidence:** \`src/harness.js:609\`
- **Fix Instructions:**
  1. Change active_project to 'jean-sre'.

#### SEC-01
- **Title:** Enforce Compliance Gate
- **Severity:** P1
- **Effort:** M
- **Evidence:** \`src/jean_sre_sweep.js:971\`
- **Fix Instructions:**
  1. Call verifyToolCompliance inside classifyIntentRisk.
`;
        const cards = parseMasterBacklogCards(sampleBacklog);
        assert.equal(cards.length, 2);
        assert.equal(cards[0].id, 'BUG-01');
        assert.equal(cards[0].severity, 'P1');
        assert.equal(cards[0].effort, 'S');
        assert.equal(cards[1].id, 'SEC-01');
    });

    await t.test('honors Referee Summary Table CLEAN_PASS despite Phase 1/2 recap headings and extracts STALE-* separately', () => {
        const cleanPassWithRecap = `
### MASTER BACKLOG: home-ai

#### BUG-01: Add defensive error handling to client API helper
- **Severity:** P1
- **Effort:** S
- **Evidence:** \`client/js/app.js:20-37\`
- **Fix Instructions:** Already verified in live source.

#### STALE-01: Remove unused ingestion scripts
- **Severity:** P2
- **Effort:** S
- **Evidence:** \`scripts/ingest-old.js:1\`
- **Fix Instructions:** Confirm unused and archive.

### 1. SUMMARY TABLE

| ID | Title | Severity | Effort | Confidence | Source Audit |
|----|-------|----------|--------|------------|--------------|
| **CLEAN_PASS** | Zero actionable defects verified | — | — | — | — |

### 4. NOT FLAGGED

- **[BUG-01 | P1] Add defensive error handling** (\`client/js/app.js:20-37\`) — Confirmed in test suite.
`;
        assert.equal(isCleanPassBacklog(cleanPassWithRecap), true);
        assert.deepEqual(parseMasterBacklogCards(cleanPassWithRecap), []);
        const stale = extractStaleCleanupCards(cleanPassWithRecap);
        assert.equal(stale.length, 1);
        assert.equal(stale[0].id, 'STALE-01');
    });

    await t.test('restricts parsed cards to bolded IDs approved in ### 1. SUMMARY TABLE', () => {
        const refereeFiltered = `
#### BUG-01: Real stream cancellation bug
- **Severity:** P1
- **Effort:** S
- **Evidence:** \`src/cascade.ts:1743\`
- **Fix Instructions:** Re-throw cancellation error.

#### BUG-02: Rejected recap card not in summary table
- **Severity:** P1
- **Effort:** M
- **Evidence:** \`src/cascade.ts:376\`
- **Fix Instructions:** Should be ignored because Referee omitted it from Summary Table.

### 1. SUMMARY TABLE

| ID | Title | Severity | Effort | Confidence | Source Audit |
|----|-------|----------|--------|------------|--------------|
| **BUG-01** | Real stream cancellation bug | P1 | S | High | 1.5 |
`;
        assert.equal(isCleanPassBacklog(refereeFiltered), false);
        const cards = parseMasterBacklogCards(refereeFiltered);
        assert.equal(cards.length, 1);
        assert.equal(cards[0].id, 'BUG-01');
        assert.equal(cards[0].evidence, 'src/cascade.ts:1743');
    });

    await t.test('finalizeMasterBacklogArtifacts overwrites stale task.md on CLEAN_PASS and reconcileProjectBlockers invalidates only owned stale audit blockers', async () => {
        const tmpAuditDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-audit-test-'));
        const taskPath = path.join(tmpAuditDir, 'task.md');
        fs.writeFileSync(taskPath, '# Stale Tasks\n- [ ] **[BUG-99] Old bug** (P1 / Effort: S)\n', 'utf8');

        const toolCalls = [];
        const mockCallTool = async (toolName, args) => {
            toolCalls.push({ toolName, args });
            if (toolName === 'krusch-context-krusch-context-list-memories') {
                if (args.project === 'unit-test-proj') {
                    return [
                        '=== 📋 Memory List (3 records) ===',
                        '* **#101** [blocker] (ACTIVE): [unit-test-proj] [BUG-99 | P1] Old resolved bug (src/old.js:10)',
                        '* **#102** [blocker] (ACTIVE): Human note: waiting on upstream vendor API key',
                        '* **#103** [blocker] (INVALIDATED): [unit-test-proj] [BUG-00 | P1] Already invalidated'
                    ].join('\n');
                }
                if (args.project === 'jean-sre') {
                    return [
                        '=== 📋 Memory List (3 records) ===',
                        '* **#501** [blocker] (ACTIVE): [unit-test-proj] [BUG-99 | P1] Old resolved bug (src/old.js:10)',
                        '* **#502** [blocker] (ACTIVE): [other-project] [SEC-01 | P0] Unrelated project blocker (src/auth.js:1)',
                        '* **#503** [blocker] (ACTIVE): [BUG-07 | P1] Jean SRE internal blocker (src/harness.js:12)'
                    ].join('\n');
                }
            }
            return 'ok';
        };

        try {
            const cleanPassReply = `
### 1. SUMMARY TABLE

| ID | Title | Severity | Effort | Confidence | Source Audit |
|----|-------|----------|--------|------------|--------------|
| **CLEAN_PASS** | Zero actionable defects verified | — | — | — | — |
`;
            await finalizeMasterBacklogArtifacts('unit-test-proj', tmpAuditDir, cleanPassReply, { callToolFn: mockCallTool });
            const updatedTaskMd = fs.readFileSync(taskPath, 'utf8');
            assert.match(updatedTaskMd, /CLEAN_PASS/);
            assert.doesNotMatch(updatedTaskMd, /BUG-99/);

            const revocations = toolCalls.filter(c => c.toolName === 'krusch_context_revise');
            assert.deepEqual(
                revocations.map(r => ({ id: r.args.target_id, project: r.args.project })),
                [
                    { id: 101, project: 'unit-test-proj' },
                    { id: 501, project: 'jean-sre' }
                ]
            );

            // Also verify jean-sre self-reconciliation does not touch [other-project] blockers
            const selfCalls = [];
            await reconcileProjectBlockers('jean-sre', [], async (toolName, args) => {
                selfCalls.push({ toolName, args });
                if (toolName === 'krusch-context-krusch-context-list-memories') {
                    return [
                        '* **#502** [blocker] (ACTIVE): [other-project] [SEC-01 | P0] Unrelated project blocker (src/auth.js:1)',
                        '* **#503** [blocker] (ACTIVE): [BUG-07 | P1] Jean SRE internal blocker (src/harness.js:12)'
                    ].join('\n');
                }
                return 'ok';
            });
            const selfRevocations = selfCalls.filter(c => c.toolName === 'krusch_context_revise');
            assert.deepEqual(selfRevocations.map(r => r.args.target_id), [503]);
        } finally {
            fs.rmSync(tmpAuditDir, { recursive: true, force: true });
        }
    });
});

test('Sweep Unit Tests - Python AST Indexing, Spec Brief & Cross-Project Refutation', async (t) => {
    const nexusPath = new URL('../../krusch-nexus', import.meta.url).pathname;
    const jeanSrePath = new URL('..', import.meta.url).pathname;

    await t.test('buildProjectAstIndex indexes Python source files in krusch-nexus without exhausting budget on docs/fixtures', () => {
        const { fileStats, allSymbols } = buildProjectAstIndex(nexusPath);
        assert.ok(fileStats.length >= 15, `Expected >= 15 code files in krusch-nexus, got ${fileStats.length}`);
        assert.ok(allSymbols.length >= 50, `Expected >= 50 symbols in krusch-nexus, got ${allSymbols.length}`);
        assert.ok(fileStats.some(f => f.relPath.includes('src/krusch_nexus/')), 'Expected src/krusch_nexus/*.py files to be indexed');
    });

    await t.test('buildProjectSpecAndDocsBrief and loadHomelabBaselineRules recognize Python pyproject.toml projects', () => {
        const brief = buildProjectSpecAndDocsBrief(nexusPath);
        assert.match(brief, /pyproject\.toml \(Python 3\.12 Project\)/);
        assert.match(brief, /Pure Python repository/);

        const rules = loadHomelabBaselineRules(nexusPath);
        assert.match(rules, /Python 3\.12 Homelab Standards/);
        assert.doesNotMatch(rules, /Baseline Rule File: `\.agent\/rules\/javascript\.md`/);
    });

    await t.test('readInflight resets Pending Issues at 0_ORIENTATION and buildPendingIssueCodeEvidence refutes non-existent files', () => {
        const inflight0 = readInflight('krusch-nexus', '0_ORIENTATION', false);
        assert.match(inflight0.block, /fresh 11-phase audit rotation/);

        const evidence = buildPendingIssueCodeEvidence('Pending issue in `src/cascade.ts:126`', nexusPath, '0_ORIENTATION');
        assert.match(evidence, /GROUND TRUTH REFUTATION/);
        assert.match(evidence, /src\/cascade\.ts/);
    });

    await t.test('computeProjectSourceSignature computes deterministic SHA-256 source tree digest', () => {
        const sig1 = computeProjectSourceSignature(jeanSrePath);
        const sig2 = computeProjectSourceSignature(jeanSrePath);
        assert.equal(sig1.length, 24);
        assert.equal(sig1, sig2);
    });

    await t.test('recordUnindexedGitRepoResponse, seedIndexedGitReposFromListOutput, and ensureIndexedGitReposSeeded handle basenames, reconciliation, cooldown, and concurrent dedup', async () => {
        resetGitRepoIndexCache();
        try {
            assert.equal(isKnownUnindexedGitRepo('unindexed-demo-repo'), false);
            assert.equal(
                recordUnindexedGitRepoResponse('unindexed-demo-repo', "MCP error -32602: Repository 'unindexed-demo-repo' not found."),
                true
            );
            assert.equal(isKnownUnindexedGitRepo('UNINDEXED-DEMO-REPO'), true);

            const count = seedIndexedGitReposFromListOutput(
                'ID: 115 | Name: jean-sre | Desc: Automated snapshot\nID: 32 | Name: krusch-git | Desc: Automated snapshot\nID: 999 | Name: unindexed-demo-repo | Desc: Newly indexed\n'
            );
            assert.equal(count, 3);
            assert.equal(isKnownUnindexedGitRepo('jean-sre'), false);
            assert.equal(isKnownUnindexedGitRepo('/home/krusch/homelab/projects/jean-sre'), false);
            assert.equal(isKnownUnindexedGitRepo('krusch/krusch-git'), false);
            assert.equal(isKnownUnindexedGitRepo('unindexed-demo-repo'), false, 'Expected newly indexed repo cleared from _unindexedGitRepos');
            assert.equal(isKnownUnindexedGitRepo('not-in-list-repo'), true);

            // Concurrent ensureIndexedGitReposSeeded calls share one in-flight request; subsequent call hits TTL cache
            resetGitRepoIndexCache();
            let calls = 0;
            const slowMock = async () => {
                calls++;
                await new Promise((r) => setTimeout(r, 15));
                return 'ID: 115 | Name: jean-sre | Desc: ok\n';
            };
            const [c1, c2] = await Promise.all([
                ensureIndexedGitReposSeeded(slowMock),
                ensureIndexedGitReposSeeded(slowMock),
            ]);
            assert.equal(calls, 1);
            assert.equal(c1, 1);
            assert.equal(c2, 1);
            assert.equal(await ensureIndexedGitReposSeeded(slowMock), 1);
            assert.equal(calls, 1, 'Expected TTL cache hit without re-querying');

            // Failed seed respects 60s retry cooldown
            resetGitRepoIndexCache();
            let failCalls = 0;
            const failMock = async () => {
                failCalls++;
                throw new Error('offline');
            };
            assert.equal(await ensureIndexedGitReposSeeded(failMock), 0);
            assert.equal(await ensureIndexedGitReposSeeded(failMock), 0);
            assert.equal(failCalls, 1, 'Expected retry cooldown to suppress immediate repeat failure');
        } finally {
            resetGitRepoIndexCache();
        }
    });

    await t.test('buildThinkerPrompt places recency-anchored ALREADY EXECUTED block right before INVESTIGATION PLAN', () => {
        const projPath = '/home/agent/homelab/lib-py';
        const recent = [
            'search_symbols main',
            'read_file /home/agent/homelab/lib-py/README.md:1-100',
            'krusch_git_file_symbols({"repo":"lib-py","file_path":"krusch_toolkit/cli.py"})',
            'run_shell_command grep -rn "krusch_toolkit" /home/agent/homelab/lib-py',
            'search_symbols main',
        ];
        const block = formatAlreadyExecutedBlock(recent, '@homelab/lib-py', projPath);
        assert.ok(block.includes('- `search_symbols main`'));
        assert.ok(block.includes('- `read_file README.md:1-100`'));
        assert.ok(block.includes('- `krusch_git_file_symbols krusch_toolkit/cli.py`'));
        assert.ok(block.includes('- `grep -rn "krusch_toolkit" .`'));
        assert.equal(block.split('search_symbols main').length - 1, 1, 'Expected duplicate command deduplicated');

        const prompt = buildThinkerPrompt(
            'ctx',
            'inflight',
            'goal',
            'CODE_AUDIT',
            '',
            '@homelab/lib-py',
            projPath,
            '1.2_COMPLIANCE_MATRIX',
            2,
            11,
            'checklist-marker',
            recent
        );
        const checklistIdx = prompt.indexOf('checklist-marker');
        const alreadyIdx = prompt.indexOf('### ⛔ ALREADY EXECUTED IN THIS AUDIT');
        const planIdx = prompt.indexOf('### INVESTIGATION PLAN');
        assert.ok(checklistIdx >= 0 && alreadyIdx > checklistIdx && planIdx > alreadyIdx, 'Expected ALREADY EXECUTED block after checklist and immediately before INVESTIGATION PLAN');

        // Omitted in 0_ORIENTATION and when empty
        const p0 = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', '@homelab/lib-py', projPath, '0_ORIENTATION', 0, 11, 'checklist', recent);
        assert.ok(!p0.includes('ALREADY EXECUTED IN THIS AUDIT'));
        const emptyPrompt = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', '@homelab/lib-py', projPath, '1.2_COMPLIANCE_MATRIX', 2, 11, 'checklist', []);
        assert.ok(!emptyPrompt.includes('ALREADY EXECUTED IN THIS AUDIT'));

        // Suppresses krusch_context_retrieve guidance once already executed and annotates already-inspected symbol files
        const withCtx = [
            ...recent,
            'krusch_context_retrieve({"query":"lib-py","include_state":true,"limit_tokens":2000})',
        ];
        const filteredPrompt = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', '@homelab/lib-py', projPath, '1.2_COMPLIANCE_MATRIX', 2, 11, 'checklist', withCtx);
        assert.ok(!filteredPrompt.includes('- **krusch_context_retrieve**'), 'Expected krusch_context_retrieve guidance omitted once already run');
        assert.ok(filteredPrompt.includes('already hydrated for `lib-py` — do NOT re-call it'), 'Expected explicit non-priming context_retrieve note once already run');
        assert.ok(filteredPrompt.includes('ALREADY INSPECTED — DO NOT re-call on: `krusch_toolkit/cli.py`'), 'Expected already-inspected file_symbols hint');
        assert.ok(emptyPrompt.includes('- **krusch_context_retrieve**'), 'Expected krusch_context_retrieve guidance shown when not yet run');

        // Strips --exclude-dir boilerplate from grep entries and retains 15+ prior commands under 1250c cap
        const longHistory = [
            'krusch_git_semantic_search({"repo":"deadbolt","query":"import validation error handling"})',
            'run_shell_command grep -rn "createCompositeReadinessCheck|@krusch/toolkit" /home/agent/homelab/lib-py --exclude-dir=node_modules --exclude-dir=.git -A 2',
            'krusch_git_file_symbols({"repo":"deadbolt","file_path":"src/orchestrator.js"})',
            'read_file /home/agent/homelab/lib-py/src/orchestrator.js',
            'search_symbols createApiServer',
            'dependency_graph createCompositeReadinessCheck',
            'run_shell_command grep -rn "createCompositeReadinessCheck" /home/agent/homelab/lib-py --exclude-dir=node_modules --exclude-dir=.git',
            'search_symbols createCompositeReadinessCheck',
            'read_file /home/agent/homelab/lib-py/AGENTS.md',
            'krusch_git_file_symbols({"repo":"deadbolt","file_path":"src/server.js"})',
            'run_shell_command grep -rn "krusch/toolkit" /home/agent/homelab/lib-py --exclude-dir=node_modules --exclude-dir=.git',
            'read_file /home/agent/homelab/lib-py/package.json',
            'read_file /home/agent/homelab/lib-py/README.md:1-100',
            'krusch_context_retrieve({"query":"deadbolt","include_state":true,"limit_tokens":2000})',
            'krusch_git_file_symbols({"repo":"deadbolt","file_path":"package.json"})',
        ];
        const expandedBlock = formatAlreadyExecutedBlock(longHistory, 'deadbolt', projPath);
        assert.ok(!expandedBlock.includes('--exclude-dir='), 'Expected --exclude-dir boilerplate stripped');
        assert.ok(expandedBlock.includes('- `krusch_context_retrieve deadbolt`'), 'Expected early krusch_context_retrieve retained');
        assert.ok(expandedBlock.includes('- `krusch_git_file_symbols package.json`'), 'Expected item #15 retained under 1250c budget');

        // Mid-phases 1.3 and 1.4 omit krusch_git_file_symbols template priming once files are already inspected
        const p13 = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', 'deadbolt', projPath, '1.3_CRITICAL_PATH', 3, 11, 'checklist', longHistory);
        const p14 = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', 'deadbolt', projPath, '1.4_BOUNDARY_AUDIT', 4, 11, 'checklist', longHistory);
        const p16 = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', 'deadbolt', projPath, '1.6_STRUCTURAL_STRESS_TEST', 6, 11, 'checklist', longHistory);
        const p19 = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', 'deadbolt', projPath, '1.9_ADVERSARIAL_REVIEW', 9, 11, 'checklist', longHistory);
        const p14Empty = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', 'deadbolt', projPath, '1.4_BOUNDARY_AUDIT', 4, 11, 'checklist', []);
        assert.ok(!p13.includes('- **krusch_git_file_symbols**'), 'Expected 1.3 to omit krusch_git_file_symbols template once inspected');
        assert.ok(!p14.includes('- **krusch_git_file_symbols**'), 'Expected 1.4 to omit krusch_git_file_symbols template once inspected');
        assert.ok(!p16.includes('- **krusch_git_file_symbols**'), 'Expected 1.6 to omit krusch_git_file_symbols template once inspected');
        assert.ok(!p19.includes('- **krusch_git_file_symbols**'), 'Expected 1.9 to omit krusch_git_file_symbols template once inspected');
        assert.ok(p14.includes('File symbols already inspected for'), 'Expected non-priming already-inspected note in 1.4');
        assert.ok(p14.includes('(ALREADY QUERIED — DO NOT RE-CALL on: `createApiServer`, `createCompositeReadinessCheck`)'), 'Expected search_symbols already-queried note in 1.4');
        assert.ok(p14.includes('(ALREADY TRACED — DO NOT RE-CALL on: `createCompositeReadinessCheck`)'), 'Expected dependency_graph already-traced note in 1.4');
        assert.ok(!p0.includes('ALREADY QUERIED'), 'Expected 0_ORIENTATION to omit ALREADY QUERIED note');
        assert.ok(p14Empty.includes('- **krusch_git_file_symbols**'), 'Expected 1.4 to keep krusch_git_file_symbols template when none inspected yet');
    });

    await t.test('filterIntraCycleAndDriftIntents deduplicates duplicate krusch_context_retrieve and repeated intra-cycle commands', async () => {
        const { filterIntraCycleAndDriftIntents } = await import('./jean_sre_sweep.js');
        const projPath = '/home/agent/homelab/lib-py';
        const intents = [
            { task: '1. **Action**: `krusch_context_retrieve({"query":"@homelab/lib-py","include_state":true,"limit_tokens":2000})` **Reason**: Hydrate state' },
            { task: '2. **Action**: `read_file README.md:1-100` **Reason**: Inspect docs' },
            { task: '3. **Action**: `read_file README.md:1-100` **Reason**: Re-inspect docs' },
            { task: '4. **Action**: `krusch_context_retrieve({"query":"architectural rules","include_state":true,"limit_tokens":1000})` **Reason**: Hydrate rules' },
        ];
        const { driftResults, novelIntents } = await filterIntraCycleAndDriftIntents(intents, [], projPath);
        assert.equal(driftResults.length, 4);
        assert.equal(novelIntents.length, 2, 'Expected exact duplicate read_file and second krusch_context_retrieve blocked intra-cycle');
        assert.equal(driftResults[0].driftResult.isDrift, false);
        assert.equal(driftResults[1].driftResult.isDrift, false);
        assert.equal(driftResults[2].driftResult.isDrift, true);
        assert.equal(driftResults[3].driftResult.isDrift, true);
        assert.match(driftResults[3].driftResult.reason, /Duplicate krusch_context_retrieve/i);
    });

    await t.test('AF-01..08: Reason prose, glob preservation, mcp_tool prefix, negative-echo preamble, read_file notes, and 0_ORIENTATION isolation', async () => {
        const { filterIntraCycleAndDriftIntents, buildLegoScoutContextBrief } = await import('./jean_sre_sweep.js');
        const projPath = '/home/agent/homelab/projects/jean-sre';

        // AF-02: Reason prose or grep referencing krusch_context_retrieve must NOT trigger false intra-cycle or prompt suppression,
        // while cross-cycle krusch_context_retrieve with tweaked JSON args IS blocked and mcp_tool prefix is parsed.
        const mcpPrefixed = parseExecutableAction(
            '1. **Action**: mcp_tool `krusch_git_file_symbols({"repo":"jean-sre","file_path":"src/harness.js"})` **Reason**: Map symbols',
            projPath
        );
        assert.equal(mcpPrefixed.kind, 'mcp_tool');
        assert.equal(mcpPrefixed.toolName, 'krusch-git-krusch-git-file-symbols');
        assert.equal(mcpPrefixed.toolArgs.file_path, 'src/harness.js');

        const reasonSafePlan = [
            { task: '1. **Action**: `krusch_context_retrieve({"query":"jean-sre","include_state":true,"limit_tokens":2000})` **Reason**: Hydrate invariants' },
            { task: '2. **Action**: `read_file src/index.js:1-120` **Reason**: Verify entrypoint against invariants from krusch_context_retrieve' },
            { task: '3. **Action**: `run_shell_command` `grep -rn "krusch_context_retrieve" src` **Reason**: Check retrieval call sites' },
        ];
        const reasonRes = await filterIntraCycleAndDriftIntents(reasonSafePlan, [], projPath);
        assert.equal(reasonRes.novelIntents.length, 3, 'Reason prose and grep arg must not be misclassified as duplicate krusch_context_retrieve');

        const crossCycleRes = await filterIntraCycleAndDriftIntents(
            [{ task: '1. **Action**: `krusch_context_retrieve({"query":"different-query","limit_tokens":1000})` **Reason**: Re-hydrate' }],
            ['krusch_context_retrieve({"query":"jean-sre","include_state":true,"limit_tokens":2000})'],
            projPath
        );
        assert.equal(crossCycleRes.novelIntents.length, 0, 'Cross-cycle krusch_context_retrieve with tweaked compact JSON args must be blocked');
        assert.match(crossCycleRes.driftResults[0].driftResult.reason, /already executed in earlier phase/i);

        // AF-04: Negative-echo preamble advances to the intended replacement tool action instead of re-running the forbidden target
        const echoed = parseExecutableAction(
            '3. **Action**: `dependency_graph` `src/harness.js` is already traced — instead use `read_file src/harness.js:120-260` **Reason**: Inspect deeper span',
            projPath
        );
        assert.equal(echoed.kind, 'read_file');
        assert.equal(echoed.command, `read_file ${projPath}/src/harness.js:120-260`);

        const echoedInsteadOf = parseExecutableAction(
            '1. **Action**: `dependency_graph` `src/harness.js` is already traced — instead of `dependency_graph src/harness.js`, use `read_file src/harness.js:120-260`',
            projPath
        );
        assert.equal(echoedInsteadOf.kind, 'read_file');
        assert.equal(echoedInsteadOf.command, `read_file ${projPath}/src/harness.js:120-260`);

        const grepWithEchoPhrase = parseExecutableAction(
            '1. **Action**: `run_shell_command` `grep -rn "is already traced — instead" /home/agent/homelab/projects/jean-sre/src/read_file.js`',
            projPath
        );
        assert.equal(grepWithEchoPhrase.kind, 'run_shell_command');
        assert.match(grepWithEchoPhrase.command, /^grep -rn "is already traced/);

        // Backtick/bold-wrapped `mcp_tool` prefix is parsed and enforced in drift + prompt suppression
        const backtickedMcp = parseExecutableAction(
            '1. **Action**: `mcp_tool` `krusch_context_retrieve({"query":"jean-sre"})` **Reason**: Hydrate',
            projPath
        );
        assert.equal(backtickedMcp.kind, 'mcp_tool');
        assert.equal(backtickedMcp.toolName, 'krusch-context-krusch-context-retrieve');
        const backtickedDup = await filterIntraCycleAndDriftIntents(
            [
                { task: '1. **Action**: `mcp_tool` `krusch_context_retrieve({"query":"jean-sre"})`' },
                { task: '2. **Action**: **mcp_tool**: `krusch_context_retrieve({"query":"other"})`' },
            ],
            [],
            projPath
        );
        assert.equal(backtickedDup.novelIntents.length, 1);

        // AF-03 & AF-07: Preserves *.env* / *test* globs, strips bullet + mcp_tool:, preserves page_number, and annotates read_file + Markdown-wrapped tools
        const richRecent = [
            'run_shell_command `grep -rn "krusch_context_retrieve" /home/agent/homelab/projects/jean-sre`',
            '- **Action**: `mcp_tool`: `krusch_fs_locate({"pattern":"*.env*","node":"all","category":"env"})` **Reason**: Check env',
            'krusch_fs_locate({"pattern":"*test*","node":"kruschdev"})',
            'krusch_fs_read_page({"path":"/home/agent/homelab/projects/jean-sre/README.md","page_number":2})',
            '1. **Action**: `search_symbols` `{"name":"createApiServer"}`',
            '2. **Action**: **dependency_graph** `{"target":"src/harness.js"}`',
            '3. **Action**: `read_file` `/home/agent/homelab/projects/jean-sre/src/mcp-client.js:1-120`',
        ];
        const block = formatAlreadyExecutedBlock(richRecent, 'jean-sre', projPath);
        assert.ok(block.includes('- `krusch_fs_locate *.env*`'), `Expected *.env* preserved, got:\n${block}`);
        assert.ok(block.includes('- `krusch_fs_locate *test*`'), 'Expected *test* preserved');
        assert.ok(block.includes('- `krusch_fs_read_page README.md (page 2)`'), 'Expected page_number preserved');

        const p12 = buildThinkerPrompt('ctx', 'inflight', 'goal', 'CODE_AUDIT', '', 'jean-sre', projPath, '1.2_COMPLIANCE_MATRIX', 2, 11, 'checklist', richRecent);
        assert.ok(p12.includes('- **krusch_context_retrieve**'), 'grep mentioning krusch_context_retrieve must NOT suppress krusch_context_retrieve guidance');
        assert.ok(p12.includes('(ALREADY READ — DO NOT RE-CALL same span on: `src/mcp-client.js:1-120`)'), 'Expected read_file inline note');
        assert.ok(p12.includes('(ALREADY QUERIED — DO NOT RE-CALL on: `createApiServer`)'), 'Expected Markdown-wrapped + name JSON search_symbols tracked');
        assert.ok(p12.includes('(ALREADY TRACED — DO NOT RE-CALL on: `src/harness.js`)'), 'Expected bold-wrapped + target JSON dependency_graph tracked');

        // AF-08: 0_ORIENTATION ignores prior-sweep recentCommands in getPhaseScopedMcpGuidance too
        const p0WithPriorCtx = buildThinkerPrompt(
            'ctx',
            'inflight',
            'goal',
            'CODE_AUDIT',
            '',
            'jean-sre',
            projPath,
            '0_ORIENTATION',
            0,
            11,
            'checklist',
            ['krusch_context_retrieve({"query":"jean-sre","include_state":true})', 'krusch_git_file_symbols({"repo":"jean-sre","file_path":"src/db.js"})']
        );
        assert.ok(p0WithPriorCtx.includes('- **krusch_context_retrieve**'), '0_ORIENTATION must not suppress krusch_context_retrieve from prior <4h sweep');
        assert.ok(!p0WithPriorCtx.includes('ALREADY INSPECTED'), '0_ORIENTATION must not carry ALREADY INSPECTED notes from prior <4h sweep');

        // AF-01: buildLegoScoutContextBrief always includes BELOW_THRESHOLD_DO_NOT_EXTRACT even when 0 clusters are sub-threshold
        const emptyTmp = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-scout-empty-'));
        try {
            fs.mkdirSync(path.join(emptyTmp, 'projects', 'tiny-proj', 'src'), { recursive: true });
            fs.writeFileSync(path.join(emptyTmp, 'projects', 'tiny-proj', 'src', 'index.js'), 'export const x = 1;\n', 'utf8');
            const brief = buildLegoScoutContextBrief(emptyTmp);
            assert.match(brief, /BELOW_THRESHOLD_DO_NOT_EXTRACT/);
        } finally {
            fs.rmSync(emptyTmp, { recursive: true, force: true });
        }
    });

    await t.test('discoverUncuratedProjects excludes .jean-ignore repos and JEAN_IGNORED_PROJECTS entries', () => {
        const tmpProjects = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-discover-'));
        try {
            fs.mkdirSync(path.join(tmpProjects, 'active-svc', 'src'), { recursive: true });
            fs.writeFileSync(path.join(tmpProjects, 'active-svc', 'package.json'), '{"name":"active-svc"}\n', 'utf8');

            fs.mkdirSync(path.join(tmpProjects, 'frozen-archival'), { recursive: true });
            fs.writeFileSync(path.join(tmpProjects, 'frozen-archival', 'pyproject.toml'), '[project]\nname="frozen"\n', 'utf8');
            fs.writeFileSync(path.join(tmpProjects, 'frozen-archival', '.jean-ignore'), 'frozen archival\n', 'utf8');

            fs.mkdirSync(path.join(tmpProjects, 'env-skipped'), { recursive: true });
            fs.writeFileSync(path.join(tmpProjects, 'env-skipped', 'index.js'), 'export const ok = true;\n', 'utf8');

            fs.mkdirSync(path.join(tmpProjects, 'empty-notes'), { recursive: true });
            fs.writeFileSync(path.join(tmpProjects, 'empty-notes', 'README.md'), '# notes\n', 'utf8');

            const discovered = discoverUncuratedProjects(tmpProjects, 'env-skipped, non-existent');
            assert.deepEqual(discovered, ['active-svc']);
        } finally {
            fs.rmSync(tmpProjects, { recursive: true, force: true });
        }
    });

    await t.test('parseExecutableAction preserves quoted multi-word search_symbols and dependency_graph targets', () => {
        const projPath = '/home/agent/homelab/projects/symwal';
        const symBacktick = parseExecutableAction(
            '3. **Action**: `search_symbols` `def test_` **Reason**: Locate test symbol ranges',
            projPath
        );
        assert.equal(symBacktick.kind, 'search_symbols');
        assert.equal(symBacktick.query, 'def test_');
        assert.equal(symBacktick.command, 'search_symbols def test_');

        const symSingle = parseExecutableAction(
            "2. **Action**: search_symbols('class Store') **Reason**: Locate Store class",
            projPath
        );
        assert.equal(symSingle.kind, 'search_symbols');
        assert.equal(symSingle.query, 'class Store');

        const depBacktick = parseExecutableAction(
            '1. **Action**: `dependency_graph` `query_bundle` **Reason**: Trace callers',
            projPath
        );
        assert.equal(depBacktick.kind, 'dependency_graph');
        assert.equal(depBacktick.target, 'query_bundle');
    });

    await t.test('buildThinkerPrompt surfaces queriedSymbols, queriedGraphs, and readFiles in phase MCP guidance', () => {
        const projPath = '/home/agent/homelab/projects/symwal';
        const recent = [
            '1. **Action**: `search_symbols` `def test_` **Reason**: Find tests',
            '2. **Action**: `dependency_graph` `query_bundle` **Reason**: Trace callers',
            '3. **Action**: `read_file` `symwal/store.py:520-780` **Reason**: Inspect store',
        ];
        const p13 = buildThinkerPrompt(
            'ctx',
            'inflight',
            'goal',
            'CODE_AUDIT',
            '',
            'symwal',
            projPath,
            '1.3_CRITICAL_PATH',
            3,
            11,
            'checklist',
            recent
        );
        assert.ok(p13.includes('Already ran `search_symbols` for `def test_`'), 'Expected search_symbols target suppression');
        assert.ok(p13.includes('Already traced `dependency_graph` for `query_bundle`'), 'Expected dependency_graph target suppression');
        assert.ok(p13.includes('Already read `read_file` spans: `symwal/store.py:520-780`'), 'Expected read_file span suppression');

        const p0 = buildThinkerPrompt(
            'ctx',
            'inflight',
            'goal',
            'CODE_AUDIT',
            '',
            'symwal',
            projPath,
            '0_ORIENTATION',
            0,
            11,
            'checklist',
            recent
        );
        assert.ok(!p0.includes('Already ran `search_symbols`'), '0_ORIENTATION must ignore prior-sweep recentCommands');
        assert.ok(!p0.includes('Already read `read_file` spans'), '0_ORIENTATION must ignore prior-sweep read_file spans');
    });
});

