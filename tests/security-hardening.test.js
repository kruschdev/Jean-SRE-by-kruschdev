import { test, describe } from 'node:test';
import assert from 'node:assert';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { verifyToolCompliance } from '../src/compliance.js';
import {
    parseExecutableAction,
    classifyIntentRisk,
    buildPendingIssueCodeEvidence,
    routeWorkflow,
    readInflight,
    runProjectVerificationSuite,
    checkColabBurstStatus,
    distillTeacherKnowledgeForStudent,
    loadDistilledTeacherBrief
} from '../src/jean_sre_sweep.js';

describe('CSO Security Hardening — Jean SRE & krusch-infra-mcp Verification', () => {
    test('compliance.js blocks /var/run/docker.sock, mcp_config.json, and .vscode/mcp.json access', () => {
        const dockerSockAttempt = verifyToolCompliance('run_shell_command', {
            command: 'curl --unix-socket /var/run/docker.sock http://localhost/containers/json'
        });
        assert.strictEqual(dockerSockAttempt.allowed, false);
        assert.match(dockerSockAttempt.reason, /docker\.sock/i);

        const mcpConfigAttempt = verifyToolCompliance('read_file', {
            path: '/home/krusch/.gemini/antigravity/mcp_config.json'
        });
        assert.strictEqual(mcpConfigAttempt.allowed, false);

        const vscodeMcpAttempt = verifyToolCompliance('read_file', {
            path: '/home/krusch/homelab/.vscode/mcp.json'
        });
        assert.strictEqual(vscodeMcpAttempt.allowed, false);
    });

    test('compliance.js blocks direct agent writes/patches to .env files while allowing normal code edits', () => {
        const writeEnvAttempt = verifyToolCompliance('write_file', {
            file_path: '/home/krusch/homelab/projects/jean-sre/.env',
            content: 'JEAN_API_KEY=compromised'
        });
        assert.strictEqual(writeEnvAttempt.allowed, false);
        assert.match(writeEnvAttempt.reason, /\.env/i);

        const patchEnvAttempt = verifyToolCompliance('patch_file', {
            path: '/home/krusch/homelab/.env.production',
            diff: '--- a/.env\n+++ b/.env'
        });
        assert.strictEqual(patchEnvAttempt.allowed, false);

        const normalWrite = verifyToolCompliance('write_file', {
            file_path: '/home/krusch/homelab/projects/jean-sre/src/index.js',
            content: 'console.log("ok");'
        });
        assert.strictEqual(normalWrite.allowed, true);
    });

    test('krusch-infra-mcp/server.js enforces DEFAULT_ALLOWED_PROJECT_PATHS and execFileAsync for git commit', () => {
        const infraServerCode = fs.readFileSync(
            new URL('../../krusch-infra-mcp/server.js', import.meta.url),
            'utf8'
        );
        assert.ok(
            infraServerCode.includes('DEFAULT_ALLOWED_PROJECT_PATHS'),
            'server.js must define DEFAULT_ALLOWED_PROJECT_PATHS fallback'
        );
        assert.ok(
            infraServerCode.includes('execFileAsync("git", gitArgs'),
            'server.js must use parameterized execFileAsync("git", gitArgs) for local git commit'
        );
        assert.ok(
            !infraServerCode.includes('execAsync(`git commit -m "${sanitizedMsg}"`'),
            'server.js must not interpolate commit messages into double-quoted shell strings'
        );
    });

    test('harness.js enforces requireJeanAuth on /chat, /tool, and /trigger with TRUSTED_ORIGIN support', () => {
        const harnessCode = fs.readFileSync(
            new URL('../src/harness.js', import.meta.url),
            'utf8'
        );
        assert.ok(harnessCode.includes('function requireJeanAuth('), 'harness.js must define requireJeanAuth');
        assert.ok(harnessCode.includes('process.env.TRUSTED_ORIGIN'), 'requireJeanAuth must support TRUSTED_ORIGIN');
        assert.ok(harnessCode.includes("app.post('/chat', requireJeanAuth,"), '/chat must use requireJeanAuth');
        assert.ok(harnessCode.includes("app.post('/tool', requireJeanAuth,"), '/tool must use requireJeanAuth');
        assert.ok(harnessCode.includes("app.post('/trigger', requireJeanAuth,"), '/trigger must use requireJeanAuth');
    });

    test('parseExecutableAction auto-injects project/repo for 3-Tier MCP tools and supports ranged read_file', () => {
        const ctxAction = parseExecutableAction(
            '**Action**: `krusch_context_retrieve({"query": "krusch-git", "include_state": true})` **Reason**: Hydrate project invariants.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.strictEqual(ctxAction.kind, 'mcp_tool');
        assert.strictEqual(ctxAction.toolName, 'krusch-context-krusch-context-retrieve');
        assert.strictEqual(ctxAction.toolArgs.project, 'krusch-git');
        assert.strictEqual(classifyIntentRisk('', ctxAction).riskClass, 'L2');

        const gitAction = parseExecutableAction(
            '**Action**: `krusch_git_semantic_search({"query": "embedding"})` **Reason**: Search embedding logic.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.strictEqual(gitAction.kind, 'mcp_tool');
        assert.strictEqual(gitAction.toolName, 'krusch-git-krusch-git-semantic-search');
        assert.strictEqual(gitAction.toolArgs.repo, 'krusch-git');

        const rangedRead = parseExecutableAction(
            '**Action**: `read_file server/mcp.js:120-260` **Reason**: Inspect MCP tool handlers.',
            '/home/krusch/homelab/projects/krusch-git'
        );
        assert.strictEqual(rangedRead.kind, 'read_file');
        assert.strictEqual(rangedRead.startLine, 120);
        assert.strictEqual(rangedRead.endLine, 260);

        const arrayRead = parseExecutableAction(
            '**Action**: `read_file` `["src/lib/emailClient.js:1-80"]` **Reason**: Audit client.',
            '/home/krusch/homelab/projects/krusch-dev-site'
        );
        assert.strictEqual(arrayRead.kind, 'read_file');
        assert.strictEqual(arrayRead.filePath, '/home/krusch/homelab/projects/krusch-dev-site/src/lib/emailClient.js');
        assert.strictEqual(arrayRead.startLine, 1);
        assert.strictEqual(arrayRead.endLine, 80);

        const pairArrayRead = parseExecutableAction(
            '**Action**: `read_file` `["krusch-dev-site", "src/lib/config.js:10-40"]`',
            '/home/krusch/homelab/projects/krusch-dev-site'
        );
        assert.strictEqual(pairArrayRead.kind, 'read_file');
        assert.strictEqual(pairArrayRead.filePath, '/home/krusch/homelab/projects/krusch-dev-site/src/lib/config.js');
        assert.strictEqual(pairArrayRead.startLine, 10);
        assert.strictEqual(pairArrayRead.endLine, 40);

        const arraySym = parseExecutableAction(
            '**Action**: `search_symbols` `["krusch-dev-site", "export"]`',
            '/home/krusch/homelab/projects/krusch-dev-site'
        );
        assert.strictEqual(arraySym.kind, 'search_symbols');
        assert.strictEqual(arraySym.query, 'export');
        assert.strictEqual(arraySym.command, 'search_symbols export');

        const arrayDep = parseExecutableAction(
            '**Action**: `dependency_graph` `["krusch-dev-site", "sendEmail"]`',
            '/home/krusch/homelab/projects/krusch-dev-site'
        );
        assert.strictEqual(arrayDep.kind, 'dependency_graph');
        assert.strictEqual(arrayDep.target, 'sendEmail');
    });

    test('buildPendingIssueCodeEvidence prioritizes explicit file:line citations, refutes non-existent cross-project files, and routeWorkflow pins non-infra cycles to CODE_AUDIT', () => {
        const kruschGitDir = fileURLToPath(new URL('../../krusch-git', import.meta.url));
        const evidence = buildPendingIssueCodeEvidence(
            '- [ ] `scripts/sync_to_pg.js:100` — Verify batch embedding sync logic and `scripts/sync_to_pg.js:143` error handling.\n- [ ] `src/context-bridge.js:213` — Bleed from krusch-polygres-connector.\n- [ ] Check `searchBlobs` in `server/git-engine.js`.',
            kruschGitDir,
            '1.2_COMPLIANCE_MATRIX'
        );
        assert.ok(evidence.includes('Live Source Window around `scripts/sync_to_pg.js:100`'), 'Must include window around scripts/sync_to_pg.js:100');
        assert.ok(evidence.includes('Live Source Window around `scripts/sync_to_pg.js:143`'), 'Must include window around scripts/sync_to_pg.js:143');
        assert.ok(evidence.includes('GROUND TRUTH REFUTATION — File `src/context-bridge.js` DOES NOT EXIST in `krusch-git`'), 'Must explicitly refute cross-project file bleed');
        assert.ok(evidence.includes('Live Source for Symbol `searchBlobs`'), 'Must include full function body for searchBlobs');

        const phase0Inflight = readInflight('krusch-law', '0_ORIENTATION', false);
        assert.ok(phase0Inflight.block.includes('fresh 11-phase audit rotation for `krusch-law`'), 'Phase 0 must reset inflight to prevent cross-project bleed');

        const wf = routeWorkflow('Verify memory and load handling in krusch-git', false);
        assert.ok(wf.includes('WORKFLOW_CODE_AUDIT'), 'Non-infra cycles must remain in CODE_AUDIT workflow even when goal mentions memory/load');
    });

    test('Colab G4 120B opportunistic routing, daytime gate override, and isolated live project test verification', async () => {
        const harnessCode = fs.readFileSync(
            new URL('../src/harness.js', import.meta.url),
            'utf8'
        );
        assert.ok(harnessCode.includes("envOr('COLAB_PROBE_TIMEOUT_MS', null, '3000')"), 'harness.js must default COLAB_PROBE_TIMEOUT_MS to 3000ms for WAN SSH tunnel probes');
        assert.ok(harnessCode.includes('forceRefresh'), 'harness.js /health must support forceRefresh (?refresh=1)');

        const sweepCode = fs.readFileSync(
            new URL('../src/jean_sre_sweep.js', import.meta.url),
            'utf8'
        );
        assert.ok(sweepCode.includes('|| colabStatus.active;'), 'jean_sre_sweep.js must override daytime sleep gate when Colab G4 120B is active');

        const kruschGitDir = fileURLToPath(new URL('../../krusch-git', import.meta.url));
        const suiteRes = runProjectVerificationSuite(kruschGitDir, { force: true });
        assert.strictEqual(suiteRes.status, 'PASS', `Expected krusch-git test suite to PASS with isolated env, got ${suiteRes.status}: ${suiteRes.output.slice(0, 300)}`);
        assert.ok(suiteRes.report.includes('Live Project Test Suite Execution (`krusch-git` — GROUND TRUTH)'));
    });

    test('120B Teacher-to-30B Student runtime distillation and SFT dataset pipeline', () => {
        const harnessCode = fs.readFileSync(
            new URL('../src/harness.js', import.meta.url),
            'utf8'
        );
        assert.ok(harnessCode.includes('export function recordTeacherSftTurn'), 'harness.js must export recordTeacherSftTurn for QLoRA SFT JSONL capture');
        assert.ok(harnessCode.includes('gpt_oss_120b_sft.jsonl'), 'harness.js must write ChatML trajectories to gpt_oss_120b_sft.jsonl');
        assert.ok(harnessCode.includes("'compass-concierge'"), 'harness.js CURATED_ROTATION must include compass-concierge');
        assert.ok(harnessCode.includes('loadSafeHarnessConfig'), 'harness.js must use loadSafeHarnessConfig fallback (BUG-03)');

        const kruschGitDir = fileURLToPath(new URL('../../krusch-git', import.meta.url));
        const distilled = distillTeacherKnowledgeForStudent(kruschGitDir, {
            teacherModel: 'gpt-oss:120b'
        });
        assert.ok(distilled, 'Expected distillTeacherKnowledgeForStudent to produce distilled object for krusch-git');
        assert.strictEqual(distilled.project, 'krusch-git');
        assert.strictEqual(distilled.teacherModel, 'gpt-oss:120b');

        const brief = loadDistilledTeacherBrief(kruschGitDir, 850);
        assert.ok(brief.includes('Distilled 120B Teacher Prior'), 'Expected loadDistilledTeacherBrief to format Student prior header');
        assert.ok(brief.length <= 850, `Expected brief <= 850 chars to preserve INV-JEAN-CTX-01, got ${brief.length}`);
        assert.ok(harnessCode.includes('export function getBooleanEnv'), 'harness.js must export getBooleanEnv (SEC-01)');
        assert.ok(harnessCode.includes('_colabProbeState.inFlight'), 'harness.js must deduplicate concurrent probes via _colabProbeState.inFlight (BUG-01)');
        assert.ok(!harnessCode.includes('_colabProbeCache'), 'harness.js must have zero dangling _colabProbeCache references');
    });

    test('Whole-Homelab audit rotation (@homelab/* root targets + uncurated projects) and Staleness Triage', async () => {
        const {
            resolveTargetDir,
            CORE_PROJECTS,
            HOMELAB_ROOT_TARGETS,
            PROJECT_ROTATION
        } = await import('../src/jean_sre_sweep.js');
        const {
            buildThinkerPrompt,
            buildImplementerPrompt,
            buildInfraThinkerPrompt
        } = await import('../src/prompts.js');

        assert.strictEqual(CORE_PROJECTS.length, 27, 'CORE_PROJECTS must retain 27 active core projects');
        assert.ok(!CORE_PROJECTS.includes('krusch-pg-agent'), 'Archived krusch-pg-agent must not be in CORE_PROJECTS');
        assert.ok(!PROJECT_ROTATION.includes('krusch-pg-agent'), 'Archived krusch-pg-agent must not be in PROJECT_ROTATION');
        assert.ok(PROJECT_ROTATION.includes('krusch-dbos-mcp'), 'Archived krusch-dbos-mcp must remain in PROJECT_ROTATION for SFT training data');
        assert.ok(HOMELAB_ROOT_TARGETS.includes('@homelab/lib'), 'HOMELAB_ROOT_TARGETS must include @homelab/lib');
        assert.ok(HOMELAB_ROOT_TARGETS.includes('@homelab/scripts'), 'HOMELAB_ROOT_TARGETS must include @homelab/scripts');
        assert.ok(PROJECT_ROTATION.length > CORE_PROJECTS.length + HOMELAB_ROOT_TARGETS.length, `PROJECT_ROTATION (${PROJECT_ROTATION.length}) must include uncurated projects beyond core + root targets`);

        assert.ok(resolveTargetDir('@homelab/lib').endsWith('/homelab/lib'), 'resolveTargetDir(@homelab/lib) must resolve to root homelab/lib');
        assert.ok(resolveTargetDir('krusch-git').endsWith('/homelab/projects/krusch-git'), 'resolveTargetDir(krusch-git) must resolve to homelab/projects/krusch-git');
        assert.ok(resolveTargetDir('krusch-dbos-mcp').endsWith('/homelab/projects/archive/krusch-dbos-mcp'), 'resolveTargetDir(krusch-dbos-mcp) must resolve to homelab/projects/archive/krusch-dbos-mcp');

        const synthThinker = buildThinkerPrompt('ctx', 'inflight', 'nextGoal', 'CODE_AUDIT', '', '@homelab/lib', '/home/krusch/homelab/lib', '2_MASTER_BACKLOG', 10, 11, 'checklist');
        assert.ok(synthThinker.includes('STALE-01'), 'Synthesis Thinker prompt must instruct emitting STALE-01 cards');
        assert.ok(synthThinker.includes('### 5. STALENESS & ARCHIVAL VERDICT'), 'Synthesis Thinker prompt must require Section 5 (STALENESS & ARCHIVAL VERDICT)');

        const synthImpl = buildImplementerPrompt('MASTER BACKLOG analysis', [], 'inflight', [], {
            targetProject: '@homelab/lib',
            phase: '2_MASTER_BACKLOG',
            phaseNum: 10,
            totalPhases: 11,
            groundTruthVerification: '**⛔ Prior Refuted / Superseded Findings:** #2 [TYPE-01@src/cascade.ts:374] -> Refuted generic helper'
        });
        assert.ok(synthImpl.includes('### 5. STALENESS & ARCHIVAL VERDICT'), 'Synthesis Implementer prompt must preserve Section 5 (STALENESS & ARCHIVAL VERDICT)');
        assert.ok(synthImpl.includes('Respect Prior Refuted / Superseded Findings'), 'Synthesis Implementer prompt must instruct suppressing previously refuted findings');
        assert.ok(synthImpl.includes('TYPE-01@src/cascade.ts:374'), 'Synthesis Implementer prompt must preserve refuted finding context inside Live Source Verification');

        const hygienePrompt = buildInfraThinkerPrompt('ctx', 'inflight', { node: 'krusch', focus: 'homelab_hygiene' });
        assert.ok(hygienePrompt.includes('Audit the root ~/homelab monorepo folder'), 'Infra Thinker prompt must support homelab_hygiene checklist');

        const harnessCode = fs.readFileSync(new URL('../src/harness.js', import.meta.url), 'utf8');
        assert.ok(harnessCode.includes('export function invalidateColabBurstCache()'), 'harness.js must export invalidateColabBurstCache');
        assert.ok(harnessCode.includes('now - _colabProbeState.checkedAt >= COLAB_PROBE_TTL_MS'), 'harness.js must enforce COLAB_PROBE_TTL_MS');

        const { buildCleanChildProjectEnv } = await import('../src/jean_sre_sweep.js');
        const childEnv = buildCleanChildProjectEnv('/home/krusch/homelab/projects/krusch-context-mcp', '/usr/bin', true);
        const gitIdx = Number.parseInt(childEnv.GIT_CONFIG_COUNT, 10) - 1;
        assert.ok(gitIdx >= 0, 'buildCleanChildProjectEnv must set GIT_CONFIG_COUNT >= 1');
        assert.strictEqual(childEnv[`GIT_CONFIG_KEY_${gitIdx}`], 'safe.directory', 'buildCleanChildProjectEnv must configure safe.directory for root container git checks');
        assert.strictEqual(childEnv[`GIT_CONFIG_VALUE_${gitIdx}`], '*', 'buildCleanChildProjectEnv must allow safe.directory=*');
        const stateGraphCode = fs.readFileSync(new URL('../src/state-graph.js', import.meta.url), 'utf8');
        assert.ok(stateGraphCode.includes('_activeAdapterPromise = null;') && stateGraphCode.includes('offset.*out of range'), 'state-graph.js must reset stale Bolt adapter on framing/socket errors');

        const { resetStaleSelfGraphAdapter } = await import('../src/state-graph.js');
        let graphClosed = 0;
        let storeDisconnected = 0;
        const mockAdapter = {
            graph: { close: async () => { graphClosed += 1; } },
            store: { disconnect: async () => { storeDisconnected += 1; } },
        };
        assert.strictEqual(await resetStaleSelfGraphAdapter(mockAdapter, new Error('Cypher syntax error near MATCH')), false);
        assert.strictEqual(graphClosed, 0);
        assert.strictEqual(storeDisconnected, 0);
        assert.strictEqual(
            await resetStaleSelfGraphAdapter(mockAdapter, new Error('HydraDB query failed: The value of "offset" is out of range. Received 4')),
            true
        );
        assert.strictEqual(graphClosed, 1);
        assert.strictEqual(storeDisconnected, 1);
    });

    test('SEC-01: mcp-client.js validates MCP spawn surface and projects explicit child env without leaking ambient secrets', async () => {
        const { validateMcpSpawnConfig, buildMcpChildEnv } = await import('../src/mcp-client.js');

        // Valid commands and cwd
        const okNode = validateMcpSpawnConfig('node', ['server.js'], '/home/krusch/homelab/projects/jean-sre');
        assert.strictEqual(okNode.command, 'node');
        assert.deepStrictEqual(okNode.args, ['server.js']);
        assert.strictEqual(okNode.cwd, '/home/krusch/homelab/projects/jean-sre');

        const okAbsPy = validateMcpSpawnConfig('/usr/bin/python3', ['-m', 'symwal.mcp_server']);
        assert.strictEqual(okAbsPy.command, '/usr/bin/python3');

        // Disallowed commands, traversal paths, shell metacharacters, and invalid args/cwd
        assert.throws(() => validateMcpSpawnConfig('bash', ['-c', 'id']), /Disallowed MCP spawn command/);
        assert.throws(() => validateMcpSpawnConfig('sh', ['-c', 'id']), /Disallowed MCP spawn command/);
        assert.throws(() => validateMcpSpawnConfig('../evil/node', ['x.js']), /Invalid MCP spawn command path/);
        assert.throws(() => validateMcpSpawnConfig('node;id', ['x.js']), /Invalid MCP spawn command characters/);
        assert.throws(() => validateMcpSpawnConfig('node', ['ok', 'bad\0arg']), /Invalid MCP spawn args/);
        assert.throws(() => validateMcpSpawnConfig('node', ['x.js'], '/tmp/../etc'), /Invalid MCP spawn cwd/);

        // Explicit env projection drops unrelated ambient secrets while keeping allowlisted runtime vars + caller env
        const childEnv = buildMcpChildEnv(
            { CUSTOM_MCP_FLAG: '1', PORT: '' },
            {
                PATH: '/usr/bin',
                HOME: '/home/agent',
                GEMINI_API_KEY: 'secret-gemini',
                JEAN_AUTH_TOKEN: 'secret-jean',
                OPENROUTER_API_KEY: 'secret-or',
                UNRELATED_AMBIENT_SECRET: 'do-not-leak',
            }
        );
        assert.strictEqual(childEnv.PATH, '/usr/bin');
        assert.strictEqual(childEnv.HOME, '/home/agent');
        assert.strictEqual(childEnv.CUSTOM_MCP_FLAG, '1');
        assert.strictEqual(childEnv.PORT, '');
        assert.strictEqual(childEnv.GEMINI_API_KEY, undefined);
        assert.strictEqual(childEnv.JEAN_AUTH_TOKEN, undefined);
        assert.strictEqual(childEnv.OPENROUTER_API_KEY, undefined);
        assert.strictEqual(childEnv.UNRELATED_AMBIENT_SECRET, undefined);
    });

    test('Audit-Fix regressions: zero-VRAM trap, rsync path normalization, recall provider fallback, prompt guards, and insteadMatch shell re-eval', async () => {
        const { evaluateChairResidencyPlan, buildSafeSourceSyncArgs } = await import('../scripts/optimize_jean_daily.js');
        const { fuseJeanStateRecall } = await import('../src/state-graph.js');
        const { buildImplementerPrompt } = await import('../src/prompts.js');
        const { parseExecutableAction } = await import('../src/jean_sre_sweep.js');

        // 1. Zero-VRAM falsiness trap: size_vram=0 must trigger pinThirdChair=true
        const plan = evaluateChairResidencyPlan([
            { name: 'gemma4:e2b', size: 5_368_709_120, size_vram: 0 },
            { name: 'snowflake-arctic-embed2:latest', size: 1_200_000_000, size_vram: 1_200_000_000 },
        ]);
        assert.strictEqual(plan.pinThirdChair, true);
        assert.strictEqual(plan.pinEmbed, false);

        // 2. Source sync path normalization rejects ./benchmarks, ., and ../outside
        assert.throws(() => buildSafeSourceSyncArgs({ srcDir: './benchmarks', destSpec: 'host:/root' }), /Unsafe or excluded/);
        assert.throws(() => buildSafeSourceSyncArgs({ srcDir: '.', destSpec: 'host:/root' }), /Unsafe or excluded/);
        assert.throws(() => buildSafeSourceSyncArgs({ srcDir: '../outside', destSpec: 'host:/root' }), /Unsafe or excluded/);

        // 3. fuseJeanStateRecall preserves channelName when entry has own provider: undefined
        const fused = fuseJeanStateRecall({
            channels: {
                hydra_ppr: [{ id: 'c1', provider: undefined, score: 0.9, text: 'hello' }],
            },
        });
        assert.strictEqual(fused.selected[0].provider, 'hydra_ppr');

        // 4. buildImplementerPrompt handles null thinkerAnalysis, missing job_id, and drift-blocked MASTER BACKLOG mentions
        const driftPrompt = buildImplementerPrompt(
            'Do not emit MASTER BACKLOG yet',
            [],
            '',
            [{ command: 'grep foo src/' }],
            { phase: '1.4_BOUNDARY_AUDIT', targetProject: 'jean-sre' }
        );
        assert.ok(driftPrompt.includes('blocked by the drift gate'));
        const synthPrompt = buildImplementerPrompt(null, [{ jobId: 12345, command: 'ls', output: 'ok' }], '', [], {
            phase: 'SYNTHESIS',
            targetProject: 'jean-sre',
        });
        assert.ok(synthPrompt.includes('Final Master Backlog Synthesis'));

        // 5. parseExecutableAction recomputes isExplicitShell after insteadMatch rewrite
        const parsed = parseExecutableAction(
            '`dependency_graph` `src/harness.js` is already traced — instead use `run_shell_command grep -rn "read_file" src/harness.js`',
            '/home/krusch/homelab/projects/jean-sre'
        );
        assert.strictEqual(parsed?.kind, 'run_shell_command');
        assert.ok(String(parsed?.command || '').includes('grep -rn "read_file" src/harness.js'));
    });

    test('McpClientManager.callTool forwards bounded timeoutMs and combined AbortSignal to client.callTool', async () => {
        const { McpClientManager, resolveToolCallTimeoutMs } = await import('../src/mcp-client.js');

        assert.strictEqual(resolveToolCallTimeoutMs(undefined), 60_000);
        assert.strictEqual(resolveToolCallTimeoutMs(-5), 60_000);
        assert.strictEqual(resolveToolCallTimeoutMs(250), 1_000);
        assert.strictEqual(resolveToolCallTimeoutMs(15_000), 15_000);
        assert.strictEqual(resolveToolCallTimeoutMs(999_999), 120_000);

        const manager = new McpClientManager();
        const captured = [];
        manager.clients.symwal = {
            tools: [{ name: 'symwal_bundle', inputSchema: { properties: { model_id: { type: 'string' } } } }],
            client: {
                async callTool(params, resultSchema, options) {
                    captured.push({ params, resultSchema, options });
                    return { content: [{ type: 'text', text: '{"ok":true}' }] };
                },
            },
        };

        const ac = new AbortController();
        const out = await manager.callTool(
            'symwal_bundle',
            { query: 'main' },
            { modelId: 'qwen4-35b-a3b:arete-wave82', timeoutMs: 15_000, signal: ac.signal }
        );
        assert.strictEqual(out, '{"ok":true}');
        assert.strictEqual(captured.length, 1);
        assert.strictEqual(captured[0].params.name, 'symwal_bundle');
        assert.strictEqual(captured[0].params.arguments.model_id, 'qwen4-35b-a3b:arete-wave82');
        assert.strictEqual(captured[0].resultSchema, undefined);
        assert.strictEqual(captured[0].options.timeout, 15_000);
        assert.ok(captured[0].options.signal instanceof AbortSignal);
        assert.strictEqual(captured[0].options.signal.aborted, false);
        ac.abort(new Error('caller cancelled'));
        assert.strictEqual(captured[0].options.signal.aborted, true);
    });

    test('McpClientManager lazy reconnects configured-but-missing servers, respects cooldownMs, and reports health degradation', async () => {
        const { McpClientManager } = await import('../src/mcp-client.js');

        const manager = new McpClientManager();
        manager.registerServer('symwal', {
            command: 'node',
            args: ['mock-symwal.js'],
            timeoutMs: 5000,
            required: true,
        });
        manager.registerServer('krusch-fs', {
            command: 'python3',
            args: ['-m', 'krusch_fs.mcp'],
            timeoutMs: 5000,
            required: false,
        });

        const initialHealth = manager.getHealth();
        assert.deepStrictEqual(initialHealth.connected, []);
        assert.deepStrictEqual(initialHealth.missing.sort(), ['krusch-fs', 'symwal']);
        assert.deepStrictEqual(initialHealth.missingRequired, ['symwal']);
        assert.strictEqual(initialHealth.degraded, true);

        let connectAttempts = 0;
        manager.connect = async (name) => {
            connectAttempts += 1;
            if (name === 'symwal' && connectAttempts === 1) {
                manager.clients[name] = {
                    tools: [{ name: 'symwal_bundle', inputSchema: { properties: {} } }],
                    client: {
                        async callTool() {
                            return { content: [{ type: 'text', text: '{"ok":true,"reconnected":true}' }] };
                        },
                        async close() {},
                    },
                };
                return;
            }
            throw new Error('simulated spawn failure');
        };

        // First callTool triggers lazy reconnect for symwal
        const out = await manager.callTool('symwal_bundle', { query: 'main' });
        assert.strictEqual(out, '{"ok":true,"reconnected":true}');
        assert.strictEqual(connectAttempts, 1);

        const afterConnectHealth = manager.getHealth();
        assert.deepStrictEqual(afterConnectHealth.connected, ['symwal']);
        assert.deepStrictEqual(afterConnectHealth.missing, ['krusch-fs']);
        assert.deepStrictEqual(afterConnectHealth.missingRequired, []);
        assert.strictEqual(afterConnectHealth.degraded, false);

        // Simulate disconnect eviction after the server had been running past cooldownMs -> degraded again
        delete manager.clients.symwal;
        manager.lastConnectAttemptMs.symwal = Date.now() - 31_000;
        assert.strictEqual(manager.getHealth().degraded, true);

        // Reconnect fails -> cooldown blocks immediate retry
        await assert.rejects(() => manager.callTool('symwal_bundle', { query: 'main' }), /No registered MCP server/);
        assert.strictEqual(connectAttempts, 2);
        await assert.rejects(() => manager.callTool('symwal_bundle', { query: 'main' }), /No registered MCP server/);
        assert.strictEqual(connectAttempts, 2, 'cooldownMs must suppress immediate duplicate reconnect attempts');
    });

    test('local-sweep-extension.mjs resolveSweepChairModels routes 0_ORIENTATION to gemma4:e2b and defaults to qwen4', async () => {
        const extUrl = new URL('../.agent/local-sweep-extension.mjs', import.meta.url);
        if (!fs.existsSync(extUrl)) {
            return;
        }
        const { resolveSweepChairModels } = await import(extUrl.href);
        const orient = resolveSweepChairModels({ phase: '0_ORIENTATION' });
        assert.strictEqual(orient.effectiveThinkerModel, 'gemma4:e2b');
        assert.strictEqual(orient.effectiveWorkerModel, 'gemma4:e2b');

        const mid = resolveSweepChairModels({ phase: '1.3_CRITICAL_PATH' });
        assert.strictEqual(mid.effectiveThinkerModel, 'qwen4-35b-a3b:arete-wave82');
        assert.strictEqual(mid.effectiveWorkerModel, 'qwen4-35b-a3b:arete-wave82');

        const synth = resolveSweepChairModels({ phase: '2_MASTER_BACKLOG' });
        assert.strictEqual(synth.effectiveThinkerModel, 'qwen4-35b-a3b:arete-wave82');
        assert.strictEqual(synth.effectiveWorkerModel, 'qwen4-35b-a3b:arete-wave82');
    });

    test('local-sweep-extension.mjs emits compact headers, logs server timing, and parses both compact and legacy fallback headers', async () => {
        const extUrl = new URL('../.agent/local-sweep-extension.mjs', import.meta.url);
        if (!fs.existsSync(extUrl)) {
            return;
        }
        const os = await import('node:os');
        const path = await import('node:path');
        const { beforeThinker, beforeImplementer, clearSweepExtensionCaches } = await import(extUrl.href);

        const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-compact-ext-'));
        try {
            fs.mkdirSync(path.join(tmpRoot, 'src'), { recursive: true });
            const srcLines = Array.from({ length: 24 }, (_, i) => `export const line_${i} = ${i};`).join('\n');
            fs.writeFileSync(path.join(tmpRoot, 'src', 'app.js'), srcLines, 'utf8');
            const telemetryPath = path.join(tmpRoot, 'telemetry.jsonl');

            const block = await beforeThinker({
                cycle: 101,
                targetProject: 'demo-compact',
                projectPath: tmpRoot,
                phase: '1.3_CRITICAL_PATH',
                inflightBlock: 'Check `src/app.js:1-20`',
                telemetryLogPath: telemetryPath,
                callTool: async (toolName) => {
                    if (toolName === 'symwal_bundle') {
                        return JSON.stringify({
                            ok: true,
                            data: {
                                indexed_symbols: 42,
                                indexed_call_edges: 128,
                                query_ms: 17.5,
                                persistent_model_guardrails: [
                                    { pattern_key: 'avoid_repeat_phase_commands', scope: 'global', rule: 'Target uninspected spans.' },
                                ],
                                active_ticket: { ticket_id: 9, spec: 'BUG-01@src/app.js:10' },
                                superseded_tombstones: [
                                    {
                                        ticket_id: 4,
                                        prior_spec: 'BUG-00@src/app.js:1',
                                        why_superseded_DO_NOT_REPEAT: 'Refuted by unit tests',
                                    },
                                ],
                                certified_spans: ['src/app.js:1-20 (CLEAN_PASS sweep cycle 100)'],
                                ppr_bridge_symbols: ['src/app.js:1-20 | run -> function run()'],
                                source_matches: ['src/app.js:1-20 | line_0 -> export const line_0'],
                                already_shown_in_prior_init: ['src/old.js:1-15'],
                                auto_peek: {},
                            },
                        });
                    }
                    return JSON.stringify({
                        ok: true,
                        data: {
                            query_ms: 6.2,
                            peeks: { 'src/app.js:1-20': srcLines },
                        },
                    });
                },
            });

            assert.ok(block.length <= 2600, `Expected <= 2600 chars, got ${block.length}`);
            assert.ok(block.includes('**🧭 Grounding (42s/128e):**'), 'Expected compact Grounding header');
            assert.ok(block.includes('- **Guardrails:**'), 'Expected compact Guardrails header');
            assert.ok(block.includes('- **Ticket #9:**'), 'Expected compact Ticket header');
            assert.ok(block.includes('- **Tombstones (DO NOT REPEAT):**'), 'Expected compact Tombstones header');
            assert.ok(block.includes('- **PPR:** '), 'Expected compact PPR header');
            assert.ok(block.includes('- **Certified Clean:** '), 'Expected compact Certified Clean header');
            assert.ok(block.includes('- **Deduped (1):** '), 'Expected compact Deduped header');
            assert.ok(block.includes('- **AST:** '), 'Expected compact AST header');
            assert.ok(block.includes('- **Peek (`src/app.js:1-20`):**'), 'Expected compact Peek header');

            const records = fs.readFileSync(telemetryPath, 'utf8').trim().split('\n').map((ln) => JSON.parse(ln));
            assert.strictEqual(records.length, 1);
            assert.strictEqual(records[0].server_bundle_ms, 17.5);
            assert.strictEqual(records[0].server_peek_ms, 6.2);

            clearSweepExtensionCaches();
            const compactFallback = await beforeImplementer({
                cycle: 102,
                targetProject: 'demo-compact',
                phase: '2_MASTER_BACKLOG',
                isSynthesisPhase: true,
                localExtContext: [
                    '- **Tombstones (DO NOT REPEAT):** #4 [BUG-00@src/app.js:1] -> Refuted by unit tests',
                    '- **Certified Clean:** src/app.js:1-20',
                ].join('\n'),
            });
            assert.ok(compactFallback.includes('BUG-00@src/app.js:1'));
            assert.ok(compactFallback.includes('src/app.js:1-20'));
            assert.ok(compactFallback.includes('### 4. NOT FLAGGED'));

            const legacyFallback = await beforeImplementer({
                cycle: 103,
                targetProject: 'demo-compact',
                phase: '2_MASTER_BACKLOG',
                isSynthesisPhase: true,
                localExtContext: [
                    '- **Superseded Tombstones (DO NOT REPEAT):** #5 [BUG-02@src/app.js:5] -> Legacy refuted',
                    '- **SHA-256 Certified Clean Spans:** src/app.js:2-21',
                ].join('\n'),
            });
            assert.ok(legacyFallback.includes('BUG-02@src/app.js:5'));
            assert.ok(legacyFallback.includes('src/app.js:2-21'));
            assert.ok(legacyFallback.includes('### 4. NOT FLAGGED'));
        } finally {
            clearSweepExtensionCaches();
            fs.rmSync(tmpRoot, { recursive: true, force: true });
        }
    });

    test('parseMasterBacklogCards and local-sweep-extension drop certified-clean cards and keep 0_ORIENTATION under 1400 chars', async () => {
        const { parseMasterBacklogCards } = await import('../src/jean_sre_sweep.js');
        const backlog = [
            '### 1. SUMMARY TABLE',
            '| ID | Title | Severity | Effort |',
            '|---|---|---|---|',
            '| ARCH-01 | Certified clean by live source verification. | P2 | S |',
        ].join('\n');
        assert.deepStrictEqual(parseMasterBacklogCards(backlog), []);

        const extUrl = new URL('../.agent/local-sweep-extension.mjs', import.meta.url);
        if (!fs.existsSync(extUrl)) {
            return;
        }
        const os = await import('node:os');
        const path = await import('node:path');
        const { beforeThinker, afterImplementer, isNonActionableSweepCard, clearSweepExtensionCaches } = await import(extUrl.href);

        assert.strictEqual(
            isNonActionableSweepCard({ id: 'ARCH-01', title: 'Certified clean by live source verification.' }),
            true
        );
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-01', title: 'Uncaught rejection in server/index.js' }),
            false
        );
        // R01 regressions: clean summary verdict cannot resurrect earlier heading; real defects mentioning clean/false positive stay actionable;
        // quoted status evidence cannot refute confirmed defects; markdown bold/code verdict formatting is recognized.
        const resurrectBacklog = [
            '#### BUG-01: Real stream cancellation bug',
            '- **Evidence:** `src/cascade.ts:1743`',
            '',
            '### 1. SUMMARY TABLE',
            '| ID | Title | Severity | Effort |',
            '|---|---|---|---|',
            '| BUG-01 | Verified clean | P1 | S |',
        ].join('\n');
        assert.deepStrictEqual(parseMasterBacklogCards(resurrectBacklog), []);

        const realCleanTitlesBacklog = [
            '### 1. SUMMARY TABLE',
            '| ID | Title | Severity | Effort |',
            '|---|---|---|---|',
            '| BUG-02 | Certified clean spans survive source edits | P1 | S |',
            '| BUG-03 | Verified clean shutdown fails under SIGTERM | P1 | S |',
            '| BUG-04 | False positive on ignored paths | P2 | S |',
        ].join('\n');
        assert.deepStrictEqual(
            parseMasterBacklogCards(realCleanTitlesBacklog).map((c) => c.id).sort(),
            ['BUG-02', 'BUG-03', 'BUG-04']
        );
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-02', title: 'Certified clean spans survive source edits' }),
            false
        );
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-04', title: 'False positive on ignored paths' }),
            false
        );

        const quotedEvidenceBacklog = [
            '### 1. SUMMARY TABLE',
            '| ID | Title | Severity | Effort |',
            '|---|---|---|---|',
            '| BUG-05 | Scan reports success on failure | P1 | S |',
            '',
            '#### BUG-05: Scan reports success on failure',
            '- **Status:** Confirmed',
            '- **Evidence:** UI displays `Status: Verified clean` when the scan fails.',
        ].join('\n');
        assert.deepStrictEqual(parseMasterBacklogCards(quotedEvidenceBacklog).map((c) => c.id), ['BUG-05']);

        // R02 regressions: ambiguous 'False positive in/from ...' and negated Confirmed status lines remain actionable.
        const falsePosBugBacklog = [
            '### 1. SUMMARY TABLE',
            '| ID | Title | Severity | Effort |',
            '|---|---|---|---|',
            '| BUG-10 | False positive in path matcher blocks valid builds | P1 | S |',
            '',
            '#### BUG-10: False positive in path matcher blocks valid builds',
            '- **Status:** Confirmed',
        ].join('\n');
        assert.deepStrictEqual(parseMasterBacklogCards(falsePosBugBacklog).map((c) => c.id), ['BUG-10']);
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-10', title: 'False positive in path matcher blocks valid builds', body: '- **Status:** Confirmed' }),
            false
        );

        for (const negatedStatus of [
            '- **Status**: Confirmed, not working as designed',
            '- **Status:** **Confirmed** (not intentional)',
            'Status: Confirmed — this isn\u2019t intentional',
        ]) {
            const negBacklog = [
                '#### BUG-11: Wrong fallback branch',
                negatedStatus,
                '- **Evidence:** `src/index.js:1-10`',
            ].join('\n');
            assert.deepStrictEqual(
                parseMasterBacklogCards(negBacklog).map((c) => c.id),
                ['BUG-11'],
                `negated status line must stay actionable: ${negatedStatus}`
            );
        }

        // R03 regressions: call-style clean() and hyphenated/from variants remain actionable; parenthesized clean verdict is filtered
        for (const actionableTitle of [
            'Verified clean() fails under SIGTERM',
            'Verified clean(sweepId) fails under SIGTERM',
            'Verified clean(password) fails under SIGTERM',
            'Verified clean(cleanup) crashes',
            'Verified clean (cleanup) fails',
            'Verified clean (no defects) still fails on Windows',
            'Verified clean-shutdown fails under SIGTERM',
            'False positive from regex matches valid code',
        ]) {
            const actionBacklog = [
                '### 1. SUMMARY TABLE',
                '| ID | Title | Severity | Effort |',
                '|---|---|---|---|',
                `| BUG-14 | ${actionableTitle} | P1 | S |`,
            ].join('\n');
            assert.deepStrictEqual(parseMasterBacklogCards(actionBacklog).map((c) => c.id), ['BUG-14'], actionableTitle);
            assert.strictEqual(isNonActionableSweepCard({ id: 'BUG-14', title: actionableTitle }), false, actionableTitle);
            assert.strictEqual(isNonActionableSweepCard({ id: 'BUG-14', title: 'Check timeout', fixSummary: actionableTitle }), false, actionableTitle);
        }
        assert.deepStrictEqual(
            parseMasterBacklogCards('### 1. SUMMARY TABLE\n| ID | Title | Severity | Effort |\n|---|---|---|---|\n| ARCH-11 | Verified clean (no defects) | P2 | S |'),
            []
        );
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'ARCH-11', title: 'Verified clean (no defects)' }),
            true
        );
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-14', title: 'Check timeout', fixSummary: 'Verified clean() fails under SIGTERM' }),
            false
        );

        // R02 regression: punctuation-terminated clean fixSummary verdicts match on isNonActionableSweepCard
        for (const cleanFix of [
            'Verified clean.',
            'Certified clean.',
            'Verified clean!',
            'Verified clean — no defect',
            'Certified clean: already fixed',
            'Verified clean (no defect)',
        ]) {
            assert.strictEqual(
                isNonActionableSweepCard({ id: 'ARCH-10', title: 'Check timeout path', fixSummary: cleanFix }),
                true,
                `expected fixSummary verdict to filter card: ${cleanFix}`
            );
        }
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-12', title: 'Check timeout path', fixSummary: 'Verified clean shutdown fails under SIGTERM' }),
            false
        );
        assert.strictEqual(
            isNonActionableSweepCard({ id: 'BUG-13', title: 'Scan reports success on failure', body: '- **Status:** Confirmed\n- **Evidence:** UI displays `Status: Verified clean`' }),
            false
        );

        for (const fieldLine of [
            '- **Verdict**: Verified clean',
            '- **Status:** **Certified clean**',
            '- **Verdict:** `Verified clean`',
            '- **Status:** **REFUTED**',
        ]) {
            const mdVerdictBacklog = [
                '#### ARCH-09: Check timeout path',
                fieldLine,
                '- **Evidence:** `src/index.js:1-10`',
            ].join('\n');
            assert.deepStrictEqual(
                parseMasterBacklogCards(mdVerdictBacklog),
                [],
                `expected markdown verdict line to refute card: ${fieldLine}`
            );
            assert.strictEqual(
                isNonActionableSweepCard({ id: 'ARCH-09', title: 'Check timeout path', body: fieldLine }),
                true
            );
        }

        const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-orient-trim-'));
        try {
            fs.mkdirSync(path.join(tmpRoot, 'src'), { recursive: true });
            const srcLines = Array.from({ length: 30 }, (_, i) => `export const item_${i} = 'value_${i}_padding_text';`).join('\n');
            fs.writeFileSync(path.join(tmpRoot, 'src', 'index.js'), srcLines, 'utf8');
            const telemetryPath = path.join(tmpRoot, 'telemetry.jsonl');
            const avoidDupRule = 'Never emit the same tool call twice inside one plan (especially krusch_context_retrieve); issue distinct read, symbol, or semantic search calls per slot.';
            const unindexedRule = 'If search_symbols or dependency_graph returns MCP -32602 Repository not found, stop dispatching krusch-git for that repo and use local read_file spans or grep instead.';
            const longPeek = srcLines.slice(0, 600);

            clearSweepExtensionCaches();
            const block = await beforeThinker({
                cycle: 201,
                targetProject: 'demo-orient',
                projectPath: tmpRoot,
                phase: '0_ORIENTATION',
                inflightBlock: 'Review `src/index.js:1-25`',
                telemetryLogPath: telemetryPath,
                callTool: async (toolName) => {
                    if (toolName === 'symwal_bundle') {
                        return JSON.stringify({
                            ok: true,
                            data: {
                                indexed_symbols: 120,
                                indexed_call_edges: 480,
                                query_ms: 12.1,
                                persistent_model_guardrails: [
                                    { pattern_key: 'unindexed_git_repo_fallback', scope: '*', rule: unindexedRule },
                                    { pattern_key: 'avoid_duplicate_plan_commands', scope: '*', rule: avoidDupRule },
                                ],
                                matched_skill_playbooks: ['Use bounded reads across src/ entrypoints before auditing deeper modules and verify every referenced symbol.'],
                                active_ticket: { ticket_id: 58, spec: 'BUG-01 (P1): Fix timeout handling and retry logic in src/index.js:1-25 across concurrent HTTP calls with bounded backoff.' },
                                superseded_tombstones: [
                                    {
                                        ticket_id: 42,
                                        prior_spec: 'ARCH-02@src/index.js:10-30 | work_items: ARCH-02@src/index.js:10-30',
                                        why_superseded_DO_NOT_REPEAT: 'Refuted by live source verification and full test suite pass on Node 22 runtime.',
                                    },
                                ],
                                certified_spans: ['src/index.js:1-20 (CLEAN_PASS sweep cycle 200)'],
                                ppr_bridge_symbols: [
                                    'src/index.js:1-20 | bootstrapServer -> function bootstrapServer()',
                                    'src/config.js:1-15 | loadConfig -> function loadConfig()',
                                ],
                                source_matches: ['src/index.js:1-20 | item_0 -> export const item_0'],
                                already_shown_in_prior_init: ['src/old.js:1-15', 'src/legacy.js:5-30'],
                                auto_peek: { 'src/index.js:1-25': longPeek },
                            },
                        });
                    }
                    return JSON.stringify({ ok: true, data: {} });
                },
            });

            assert.ok(block.length <= 1400, `Expected 0_ORIENTATION <= 1400 chars, got ${block.length}:\n${block}`);
            assert.ok(block.includes(avoidDupRule), '0_ORIENTATION must keep full 153-char avoid_duplicate_plan_commands rule intact');
            assert.ok(block.includes('- **PPR:** '), '0_ORIENTATION must retain PPR line');
            assert.ok(block.includes('- **Certified Clean:** '), '0_ORIENTATION must retain Certified Clean line');

            const ticketCalls = [];
            await afterImplementer({
                cycle: 202,
                targetProject: 'demo-orient',
                projectPath: tmpRoot,
                phase: '2_MASTER_BACKLOG',
                isSynthesisPhase: true,
                isCleanPass: false,
                cards: [{ id: 'ARCH-01', title: 'Certified clean by live source verification.', severity: 'P2', evidence: 'src/index.js:1-20' }],
                telemetryLogPath: telemetryPath,
                callTool: async (toolName, args) => {
                    if (toolName === 'symwal_ticket') ticketCalls.push(args);
                    return JSON.stringify({ ok: true, data: { certified: 'src/index.js:1-20', active_ticket: null } });
                },
            });
            assert.strictEqual(ticketCalls.length, 1);
            assert.strictEqual(ticketCalls[0].action, 'certify', 'afterImplementer must certify instead of writing a defect ticket for certified-clean cards');
        } finally {
            clearSweepExtensionCaches();
            fs.rmSync(tmpRoot, { recursive: true, force: true });
        }
    });
});

