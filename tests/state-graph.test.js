import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
    inferJeanTargetAndPhase,
    computeJeanTurnDifficulty,
    extractStructuredJeanConclusion,
    commitJeanStateTransition,
    hydrateJeanPersistentState,
    hydrateAnchoredProjectSubgraph,
    resetStaleSelfGraphAdapter,
    getJeanGraphStatus,
    isCompleteBoltHandshakeResponse,
    wrapSplitSafeBoltHandshake,
    patchNeo4jBoltSplitHandshake,
} from '../src/state-graph.js';
import {
    evaluateChairResidencyPlan,
    evaluateStagedOllamaEvictionPlan,
    stageThreeChairResidency,
    analyzeJeanSweepLogHealth,
    runJeanModularRsiPass,
    runDailyJeanOptimization,
    buildSafeSourceSyncArgs,
} from '../scripts/optimize_jean_daily.js';
import { scanTextForLeaks } from '../../../lib/scripts/verify-zero-leaks.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

test('computeJeanTurnDifficulty maps 11-phase sweep & interactive prompts across Easy/Medium/Hard 3-Chair bands', () => {
    const easy = computeJeanTurnDifficulty('PROJECT: **krusch-cascade-router**\nCURRENT OBJECTIVE: Phase 0_ORIENTATION');
    assert.equal(easy.difficultyBand, 'easy');
    assert.ok(easy.complexityScore <= 0.35);
    assert.equal(easy.targetProject, 'krusch-cascade-router');
    assert.equal(easy.phase, '0_ORIENTATION');

    const medium = computeJeanTurnDifficulty('PROJECT: **krusch-stack**\nCURRENT OBJECTIVE: Phase 1.3_LEGO_COMPLIANCE');
    assert.equal(medium.difficultyBand, 'medium');
    assert.ok(medium.complexityScore > 0.35 && medium.complexityScore <= 0.68);
    assert.equal(medium.targetProject, 'krusch-stack');
    assert.equal(medium.phase, '1.3_LEGO_COMPLIANCE');

    const hard = computeJeanTurnDifficulty('PROJECT: **jean-sre**\nCURRENT OBJECTIVE: Phase 2_MASTER_BACKLOG');
    assert.equal(hard.difficultyBand, 'hard');
    assert.ok(hard.complexityScore > 0.68);
    assert.equal(hard.targetProject, 'jean-sre');
    assert.equal(hard.phase, '2_MASTER_BACKLOG');

    const emergency = computeJeanTurnDifficulty('EMERGENCY DIRECTIVE: GPU thermal escalation');
    assert.equal(emergency.difficultyBand, 'hard');
    assert.ok(emergency.complexityScore >= 0.85);
});

test('extractStructuredJeanConclusion parses JEAN_INFLIGHT, LESSON, HYPOTHESIS VERDICT, and CLEAN_PASS', () => {
    const reply = [
        '### LESSON',
        'Use THREE_CHAIR_BANDIT_TIERS for zero-cost local routing across all 5 GPUs.',
        '### HYPOTHESIS VERDICT',
        'CONFIRMED: OpenCypher state transitions persist across turns.',
        'CLEAN_PASS verified.',
        '### JEAN_INFLIGHT',
        '- **Current Focus:** Auditing state-graph persistence',
        '- **Next Cycle Goal:** Rotate to deadbolt-public-board',
        '- **Pending Issues:** None',
    ].join('\n');

    const parsed = extractStructuredJeanConclusion(reply, {
        targetProject: 'jean-sre',
        phase: '2_MASTER_BACKLOG',
    });
    assert.equal(parsed.verdict, 'CLEAN_PASS');
    assert.equal(parsed.focus, 'Auditing state-graph persistence');
    assert.equal(parsed.nextGoal, 'Rotate to deadbolt-public-board');
    assert.equal(parsed.pendingIssues, 'None');
    assert.ok(parsed.lesson.includes('THREE_CHAIR_BANDIT_TIERS'));
    assert.ok(parsed.hypothesisVerdict.includes('CONFIRMED'));
});

test('commitJeanStateTransition and hydrateJeanPersistentState persist and re-hydrate state across chairs in test mode', async () => {
    process.env.NODE_ENV = 'test';

    const c1 = await commitJeanStateTransition({
        targetProject: 'demo-repo',
        phase: '0_ORIENTATION',
        routedTierId: 'L1_THIRD_CHAIR_FAST',
        routedModel: 'gemma4:e2b',
        complexityScore: 0.24,
        difficultyBand: 'easy',
        reply: '### JEAN_INFLIGHT\n- **Current Focus:** Initial repo scan\n- **Next Cycle Goal:** Run Phase 1.1\n- **Pending Issues:** None',
    });
    assert.equal(c1.ok, true);
    assert.equal(c1.data.routedModel, 'gemma4:e2b');
    assert.equal(c1.data.difficultyBand, 'easy');

    const c2 = await commitJeanStateTransition({
        targetProject: 'demo-repo',
        phase: '2_MASTER_BACKLOG',
        routedTierId: 'L2_FIRST_CHAIR_INKLING',
        routedModel: 'inkling-2-mini:ud-iq4_xs-dspark',
        complexityScore: 0.86,
        difficultyBand: 'hard',
        reply: 'CLEAN_PASS\n### JEAN_INFLIGHT\n- **Current Focus:** Final synthesis complete\n- **Next Cycle Goal:** Rotate repo\n- **Pending Issues:** None',
    });
    assert.equal(c2.ok, true);
    assert.equal(c2.data.verdict, 'CLEAN_PASS');

    const hydrated = await hydrateJeanPersistentState({ targetProject: 'demo-repo' });
    assert.equal(hydrated.ok, true);
    assert.equal(hydrated.latestState.phase, '2_MASTER_BACKLOG');
    assert.equal(hydrated.latestState.routedModel, 'inkling-2-mini:ud-iq4_xs-dspark');
    assert.ok(hydrated.promptBlock.includes('JEAN PERSISTENT GRAPH STATE'));
    assert.ok(hydrated.promptBlock.includes('inkling-2-mini:ud-iq4_xs-dspark'));

    const status = await getJeanGraphStatus({ targetProject: 'demo-repo' });
    assert.equal(status.ok, true);
    assert.ok(status.data.recentTransitions.length >= 2);
});

test('inferJeanTargetAndPhase accurately resolves Implementer, Infra, Companion, and Session Open headers without grep pollution', () => {
    const impl = inferJeanTargetAndPhase(
        '## JEAN SRE: IMPLEMENTER PHASE — @workspace/.agent [1.7_VERIFICATION_AUDIT (8/11)]\nExecuted grep output mentioning projects/krusch-coding-harness/bin/krusch.js'
    );
    assert.equal(impl.targetProject, '@workspace/.agent');
    assert.equal(impl.phase, '1.7_VERIFICATION_AUDIT');

    const implDiff = computeJeanTurnDifficulty(
        '## JEAN SRE: IMPLEMENTER PHASE — @workspace/.agent [1.7_VERIFICATION_AUDIT (8/11)]\nExecuted grep output mentioning projects/krusch-coding-harness/bin/krusch.js'
    );
    assert.equal(implDiff.targetProject, '@workspace/.agent');
    assert.equal(implDiff.phase, '1.7_VERIFICATION_AUDIT');
    assert.equal(implDiff.difficultyBand, 'hard');

    const finalBacklog = inferJeanTargetAndPhase(
        '## JEAN SRE: IMPLEMENTER PHASE (Final Master Backlog Synthesis — NO tool calls)\nThe THINKER analyzed the accumulated phase findings for **@workspace/lib** and produced the MASTER BACKLOG.\nReferences projects/pocket-lawyer'
    );
    assert.equal(finalBacklog.targetProject, '@workspace/lib');
    assert.equal(finalBacklog.phase, '2_MASTER_BACKLOG');

    const infraThinker = computeJeanTurnDifficulty('## JEAN: INFRASTRUCTURE AUDIT — PRIMARY_NODE / LEGO_SCOUT');
    assert.equal(infraThinker.targetProject, 'primary_node');
    assert.equal(infraThinker.phase, 'INFRA_LEGO_SCOUT');
    assert.equal(infraThinker.difficultyBand, 'hard');

    const infraSynth = computeJeanTurnDifficulty('## JEAN SRE: INFRA REPORT SYNTHESIS (secondary-node/docker)');
    assert.equal(infraSynth.targetProject, 'secondary-node');
    assert.equal(infraSynth.phase, 'INFRA_DOCKER');
    assert.equal(infraSynth.difficultyBand, 'medium');

    const comp = computeJeanTurnDifficulty('## JEAN SRE: COMPANION AUDITOR SYNTHESIS (deadbolt-public-board)');
    assert.equal(comp.targetProject, 'deadbolt-public-board');
    assert.equal(comp.phase, 'COMPANION_AUDIT');
    assert.equal(comp.difficultyBand, 'medium');

    const openSweep = inferJeanTargetAndPhase(
        '## JEAN SRE: SESSION OPEN\nContainer list: projects/pocket-lawyer/docker-compose.yml'
    );
    assert.equal(openSweep.targetProject, 'fleet');
    assert.equal(openSweep.phase, 'SESSION_OPEN');

    const isolated = inferJeanTargetAndPhase('[Project Isolation Context: g-krusch] Check OAuth refresh handler');
    assert.equal(isolated.targetProject, 'g-krusch');
});

test('Daily Jean SRE Optimizer evaluates 3rd-Chair VRAM residency, ModularRSI SIM attribution, and signed receipts', async () => {
    // 1. Residency planner evicts legacy 7B VRAM thief and upgrades 4K -> 8K embed context
    const driftedPlan = evaluateChairResidencyPlan([
        { name: 'qwen2.5-coder:7b', size: 5_500_000_000, size_vram: 5_500_000_000, context_length: 16384 },
        { name: 'snowflake-arctic-embed2:latest', size: 664_000_000, size_vram: 664_000_000, context_length: 4096 },
    ]);
    assert.deepEqual(driftedPlan.evictModels, ['qwen2.5-coder:7b']);
    assert.equal(driftedPlan.pinThirdChair, true);
    assert.equal(driftedPlan.pinEmbed, true);

    const optimalPlan = evaluateChairResidencyPlan([
        { name: 'gemma4:e2b', size: 4_600_000_000, size_vram: 4_600_000_000, context_length: 16384 },
        { name: 'snowflake-arctic-embed2:latest', size: 1_200_000_000, size_vram: 1_200_000_000, context_length: 8192 },
    ]);
    assert.deepEqual(optimalPlan.evictModels, []);
    assert.equal(optimalPlan.pinThirdChair, false);
    assert.equal(optimalPlan.pinEmbed, false);

    // 2. Sweep log parser + ModularRSI SIM attribution
    const logHealth = analyzeJeanSweepLogHealth(
        [
            '[Sweep] Cycle 1 complete. Next phase: 1.2_COMPLIANCE_MATRIX',
            '[Drift] BLOCKED: grep -rn "foo" ...',
            '[Compliance Gate] 🛑 Tool call run_shell_command blocked: schema violation',
            '[Persona] Pruning input message from 56000 chars to 32000 chars to stay within 16K context budget',
        ].join('\n')
    );
    assert.equal(logHealth.cyclesCompleted, 1);
    assert.equal(logHealth.driftBlockedCount, 1);
    assert.equal(logHealth.complianceBlockedCount, 1);
    assert.equal(logHealth.syntheticTrajectories.length, 2);

    const rsi = runJeanModularRsiPass({
        trajectories: [
            { taskId: 'ok-1', success: true },
            ...logHealth.syntheticTrajectories,
        ],
        round: 1,
    });
    assert.equal(rsi.failedTrajectories, 2);
    assert.equal(rsi.appliedPatches.length, 2);
    assert.equal(rsi.simSummary.problemCount, 2);

    // 3. Full mocked daily pipeline emits signed envelope & SHA-256 receipt
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-daily-opt-'));
    try {
        const receiptPath = path.join(tmpDir, 'receipt.json');
        const historyPath = path.join(tmpDir, 'history.jsonl');
        const simPath = path.join(tmpDir, 'sim.json');
        const rsiSpecsPath = path.join(tmpDir, 'specs.json');

        const envRes = await runDailyJeanOptimization({
            dryRun: false,
            enableSkillOpt: false,
            skipRemoteSync: true,
            receiptPath,
            historyPath,
            simPath,
            rsiSpecsPath,
            mockStages: {
                residency: async () => ({ ok: true, harnessReady: true }),
                quantcheck: async () => ({ ok: true, endpointCount: 4, totalLiveProbed: 4 }),
                contextCompaction: async () => ({ ok: true, sizeBeforeMb: 231.16, sizeAfterMb: 39.4, reclaimedMb: 191.76 }),
                persistentMind: async () => ({ ok: true, selfGraphConnected: true }),
                trajectories: async () => ({
                    dbTrajectories: [{ taskId: 'job-1', success: true }],
                    sweepLogHealth: logHealth,
                }),
            },
        });

        assert.equal(envRes.ok, true);
        assert.equal(envRes.tool, 'jean.daily-optimize');
        assert.equal(envRes.data.receiptSha256.length, 64);
        assert.ok(fs.existsSync(receiptPath));
        assert.ok(fs.existsSync(historyPath));
        assert.ok(fs.existsSync(simPath));
    } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
    }

    // 4. Safe source-sync builder enforces mandatory DB/secret exclusions and rejects unsafe paths
    const rsyncArgs = buildSafeSourceSyncArgs({
        srcDir: 'projects/krusch-companion',
        destSpec: 'remote-node:/opt/workspace',
        dryRun: true,
    });
    assert.equal(rsyncArgs.includes('--delete'), false);
    assert.ok(rsyncArgs.includes('--exclude=postgres/'));
    assert.ok(rsyncArgs.includes('--exclude=redis/'));
    assert.ok(rsyncArgs.includes('--exclude=data/'));
    assert.ok(rsyncArgs.includes('--exclude=.agent/'));
    assert.ok(rsyncArgs.includes('--exclude=.env*'));
    assert.throws(() => buildSafeSourceSyncArgs({ srcDir: '../etc', destSpec: 'x:/y' }), /Unsafe/);
    assert.throws(() => buildSafeSourceSyncArgs({ srcDir: 'benchmarks/locomo', destSpec: 'x:/y' }), /Unsafe/);
});

test('evaluateStagedOllamaEvictionPlan and stageThreeChairResidency evict staged 1st-Chair Ollama models, heal all configured containers, and pass zero-leak scan', async () => {
    assert.deepEqual(evaluateStagedOllamaEvictionPlan([]), { evictModels: [] });
    assert.deepEqual(
        evaluateStagedOllamaEvictionPlan([
            { name: 'qwen3-coder-30b-moe:latest' },
            { model: 'gemma4:e4b' },
            { name: 'qwen3-coder-30b-moe:latest' },
            { name: '' },
        ]),
        { evictModels: ['qwen3-coder-30b-moe:latest', 'gemma4:e4b'] }
    );

    const fetchCalls = [];
    const hostCalls = [];
    const mockFetch = async (url, opts = {}) => {
        const bodyObj = opts.body ? JSON.parse(opts.body) : null;
        fetchCalls.push({ url, method: opts.method || 'GET', body: bodyObj });
        if (url === 'http://127.0.0.1:11434/api/ps') {
            return {
                ok: true,
                status: 200,
                text: async () =>
                    JSON.stringify({
                        models: [
                            { name: 'gemma4:e2b', size: 4_600_000_000, size_vram: 4_600_000_000, context_length: 16384 },
                            { name: 'snowflake-arctic-embed2:latest', size: 1_200_000_000, size_vram: 1_200_000_000, context_length: 8192 },
                        ],
                    }),
            };
        }
        if (url === 'http://staged-first-chair.example.test:11434/api/ps') {
            return {
                ok: true,
                status: 200,
                text: async () =>
                    JSON.stringify({
                        models: [
                            { name: 'qwen3-coder-30b-moe:latest' },
                            { model: 'gemma4:e4b' },
                        ],
                    }),
            };
        }
        if (url === 'http://staged-first-chair.example.test:11434/api/generate') {
            return { ok: true, status: 200, text: async () => JSON.stringify({ done: true }) };
        }
        if (url === 'http://127.0.0.1:3005/health') {
            return {
                ok: true,
                status: 200,
                text: async () => JSON.stringify({ ready: true, mcp_servers: ['context', 'git'] }),
            };
        }
        throw new Error(`Unexpected URL in mockFetch: ${url}`);
    };

    const mockExecHost = async (host, cmd) => {
        hostCalls.push({ host, cmd });
        if (cmd.startsWith('nvidia-smi')) {
            return { stdout: '48\n51', stderr: '' };
        }
        if (host === 'primary.example.test' && cmd.startsWith('docker inspect')) {
            return {
                stdout: [
                    '/jean-sre-jean-harness-1=running:healthy',
                    '/jean-sre-jean-sweep-1=running:none',
                    '/first-chair-inkling=exited:none',
                    '/hydrascope-hydradb=running:unhealthy',
                ].join('\n'),
                stderr: '',
            };
        }
        if (host === 'secondary.example.test' && cmd.startsWith('docker inspect')) {
            return {
                stdout: [
                    '/second-chair-coder=exited:none',
                    '/pgvector-db=running:healthy',
                ].join('\n'),
                stderr: '',
            };
        }
        if (cmd.startsWith('docker restart')) {
            return { stdout: 'restarted', stderr: '' };
        }
        return { stdout: '', stderr: '' };
    };

    const res = await stageThreeChairResidency({
        dryRun: false,
        skipLocalGpuProbe: true,
        fetchImpl: mockFetch,
        execHostImpl: mockExecHost,
        env: {
            OLLAMA_THIRD_CHAIR_URL: 'http://127.0.0.1:11434',
            FIRST_CHAIR_STAGED_OLLAMA_URL: 'http://staged-first-chair.example.test:11434/',
            JEAN_AGENT_URL: 'http://127.0.0.1:3005',
            JEAN_PRIMARY_HOST: 'primary.example.test',
            JEAN_PRIMARY_CONTAINERS: 'jean-sre-jean-harness-1 jean-sre-jean-sweep-1 first-chair-inkling hydrascope-hydradb',
            JEAN_SECONDARY_HOST: 'secondary.example.test',
            JEAN_SECONDARY_CONTAINERS: 'second-chair-coder pgvector-db',
        },
    });

    assert.equal(res.ok, true);
    assert.deepEqual(res.firstChairStagedEvictedModels, ['qwen3-coder-30b-moe:latest', 'gemma4:e4b']);
    assert.ok(res.actions.includes('evicted:qwen3-coder-30b-moe:latest@first-chair-staged-ollama'));
    assert.ok(res.actions.includes('evicted:gemma4:e4b@first-chair-staged-ollama'));
    assert.ok(res.actions.includes('restarted:first-chair-inkling'));
    assert.ok(res.actions.includes('restarted:hydrascope-hydradb'));
    assert.ok(res.actions.includes('restarted:second-chair-coder'));
    assert.equal(res.actions.includes('restarted:jean-sre-jean-harness-1'), false);
    assert.equal(res.actions.includes('restarted:pgvector-db'), false);

    const restartCmds = hostCalls.filter((c) => c.cmd.startsWith('docker restart'));
    assert.deepEqual(restartCmds, [
        { host: 'primary.example.test', cmd: 'docker restart first-chair-inkling' },
        { host: 'primary.example.test', cmd: 'docker restart hydrascope-hydradb' },
        { host: 'secondary.example.test', cmd: 'docker restart second-chair-coder' },
    ]);

    const evictionPosts = fetchCalls.filter(
        (c) => c.url === 'http://staged-first-chair.example.test:11434/api/generate'
    );
    assert.equal(evictionPosts.length, 2);
    assert.equal(evictionPosts[0].body.keep_alive, 0);
    assert.equal(evictionPosts[1].body.keep_alive, 0);

    const optSrc = fs.readFileSync(path.resolve(__dirname, '../scripts/optimize_jean_daily.js'), 'utf8');
    const testSrc = fs.readFileSync(__filename, 'utf8');
    assert.deepEqual(scanTextForLeaks(optSrc, 'scripts/optimize_jean_daily.js'), []);
    assert.deepEqual(scanTextForLeaks(testSrc, 'tests/state-graph.test.js'), []);
});

test('runJeanModularRsiPass enforces GUARD Soft-HURT gating, paired regret ranking, and deduplicated rejection ledger', () => {
    const trajectories = [
        { taskId: 'sweep-ok-1', success: true },
        { taskId: 'sweep-fail-tool', success: false, malformedToolCalls: 2, errorMessage: 'schema mismatch' },
        { taskId: 'sweep-fail-obs', success: false, observationBytesPeak: 12000, errorMessage: 'observation blowup' },
    ];

    const round1 = runJeanModularRsiPass({
        trajectories,
        round: 1,
        prevCriterionVerdicts: {
            'sweep-ok-1': true,
            'sweep-fail-tool': true, // newly regressed (1 -> 0)
            'sweep-fail-obs': false, // persistent gap (0 -> 0)
        },
        incumbentTaskScores: { t1: 50, t2: 80, t3: 80, t4: 80 },
        candidateTaskScoresByModule: {
            // ToolUse patch lifts t1 cleanly -> PROMOTE
            ToolUse: { t1: 95, t2: 80, t3: 80, t4: 80 },
            // ObservationManagement patch hurts 2 tasks with only 1 helped -> REPAIR_IFF (blocked!)
            ObservationManagement: { t1: 80, t2: 50, t3: 50, t4: 80 },
        },
    });

    assert.equal(round1.regretAnalysis.summary.regressedCount, 1);
    assert.equal(round1.regretAnalysis.regressed[0].criterionId, 'sweep-fail-tool');
    assert.equal(round1.regretAnalysis.regressed[0].priority, 2);
    assert.equal(round1.regretAnalysis.summary.masteredCount, 1);

    assert.equal(round1.appliedPatches.length, 1);
    assert.equal(round1.appliedPatches[0].moduleName, 'ToolUse');
    assert.equal(round1.appliedPatches[0].gateDecision, 'PROMOTE');

    assert.equal(round1.rejectedPatches.length, 1);
    assert.equal(round1.rejectedPatches[0].moduleName, 'ObservationManagement');
    assert.equal(round1.rejectedPatches[0].decision, 'REPAIR_IFF');
    assert.equal(round1.rejectedPatches[0].needsIffRepair, true);
    assert.equal(round1.updatedSpecs.ObservationManagement.version, 1); // spec NOT mutated!
    assert.equal(round1.updatedSpecs.ToolUse.version, 2);
    assert.equal(round1.rejectionLedgerSummary.activeCount, 1);

    // Round 2: repeating identical ObservationManagement patch is immediately blocked by ledger
    const round2 = runJeanModularRsiPass({
        trajectories: [
            { taskId: 'sweep-fail-obs', success: false, observationBytesPeak: 12000, errorMessage: 'observation blowup' },
        ],
        initialSimState: round1.updatedSim,
        initialRsiSpecs: round1.updatedSpecs,
        initialRejectionLedger: round1.updatedRejectionLedger,
        round: 2,
    });
    assert.equal(round2.appliedPatches.length, 0);
    assert.equal(round2.rejectedPatches.length, 1);
    assert.equal(round2.rejectedPatches[0].reason, 'PREVIOUSLY_REJECTED_IN_LEDGER');
    assert.equal(round2.updatedSpecs.ObservationManagement.version, 1);
});

test('isCompleteBoltHandshakeResponse handles Bolt V1, HTTP, and split-TCP Bolt Handshake V2 frames', () => {
    // Too short (<4B)
    assert.equal(isCompleteBoltHandshakeResponse(Buffer.from([0x00, 0x00, 0x01])), false);
    // Standard Bolt V1 4-byte response (e.g. 5.8)
    assert.equal(isCompleteBoltHandshakeResponse(Buffer.from([0x00, 0x00, 0x08, 0x05])), true);
    // HTTP response ("HTTP")
    assert.equal(isCompleteBoltHandshakeResponse(Buffer.from('HTTP')), true);
    // Bolt V2 header only (missing numVersions)
    assert.equal(isCompleteBoltHandshakeResponse(Buffer.from([0x00, 0x00, 0x01, 0xff])), false);
    // Bolt V2 header + numVersions=2 (missing version ranges & capability bitmask)
    assert.equal(isCompleteBoltHandshakeResponse(Buffer.from([0x00, 0x00, 0x01, 0xff, 0x02])), false);
    // Bolt V2 split mid-version-range
    assert.equal(
        isCompleteBoltHandshakeResponse(Buffer.from([0x00, 0x00, 0x01, 0xff, 0x02, 0x00, 0x00, 0x08, 0x05, 0x00])),
        false
    );
    // Bolt V2 with all version entries but missing capability VarInt
    assert.equal(
        isCompleteBoltHandshakeResponse(
            Buffer.from([0x00, 0x00, 0x01, 0xff, 0x02, 0x00, 0x00, 0x08, 0x05, 0x00, 0x00, 0x04, 0x04])
        ),
        false
    );
    // Bolt V2 split mid-multi-byte capability VarInt
    assert.equal(
        isCompleteBoltHandshakeResponse(
            Buffer.from([0x00, 0x00, 0x01, 0xff, 0x01, 0x00, 0x00, 0x08, 0x05, 0x80])
        ),
        false
    );
    // Complete Bolt V2 (numVersions=2 + 2x4B + 1B capability)
    assert.equal(
        isCompleteBoltHandshakeResponse(
            Buffer.from([0x00, 0x00, 0x01, 0xff, 0x02, 0x00, 0x00, 0x08, 0x05, 0x00, 0x00, 0x04, 0x04, 0x00])
        ),
        true
    );
    // Complete Bolt V2 with trailing bytes
    assert.equal(
        isCompleteBoltHandshakeResponse(
            Buffer.from([0x00, 0x00, 0x01, 0xff, 0x01, 0x00, 0x00, 0x08, 0x05, 0x01, 0xaa, 0xbb])
        ),
        true
    );
});

test('wrapSplitSafeBoltHandshake buffers split TCP chunks and restores original onmessage handler', () => {
    const full = Buffer.from([
        0x00, 0x00, 0x01, 0xff, // V2 marker
        0x02,                   // numVersions = 2
        0x00, 0x00, 0x08, 0x05, // 5.8
        0x00, 0x00, 0x04, 0x04, // 4.4
        0x00,                   // capabilityBitMask
        0xaa, 0xbb,             // trailing bytes
    ]);
    const chunks = [full.subarray(0, 4), full.subarray(4, 5), full.subarray(5, 9), full.subarray(9, 16)];
    const received = [];
    const targetChannel = {
        onmessage: null,
        written: [],
        write(data) {
            this.written.push(data);
        },
    };

    class FakeChannelBuffer {
        constructor(buf) {
            this._buffer = buf;
            this.position = 0;
            this.length = buf.length;
        }
    }

    let innerOnMessage = null;
    const origHandshake = (chan) => {
        innerOnMessage = (buf) => {
            received.push(buf);
        };
        chan.onmessage = innerOnMessage;
        chan.write('HELLO');
        return 'ok';
    };

    const wrapped = wrapSplitSafeBoltHandshake(origHandshake, FakeChannelBuffer);
    assert.equal(wrapped._jeanSplitSafeHandshake, true);
    assert.equal(wrapped(targetChannel, {}), 'ok');
    assert.deepEqual(targetChannel.written, ['HELLO']);

    // Feed split chunks wrapping pooled mutable buffers
    for (let i = 0; i < chunks.length; i++) {
        const scratch = Buffer.from(chunks[i]);
        targetChannel.onmessage(new FakeChannelBuffer(scratch));
        scratch.fill(0x00); // mutate scratch to prove accumulator copied bytes
        if (i < chunks.length - 1) {
            assert.equal(received.length, 0, `must not flush before final chunk (i=${i})`);
        }
    }
    assert.equal(received.length, 1);
    assert.ok(received[0] instanceof FakeChannelBuffer);
    assert.deepEqual(received[0]._buffer, full);
    assert.equal(targetChannel.onmessage, innerOnMessage, 'must restore original onmessage after handshake');
});

test('patchNeo4jBoltSplitHandshake is idempotent and returns boolean without throwing', () => {
    const first = patchNeo4jBoltSplitHandshake();
    assert.equal(typeof first, 'boolean');
    const second = patchNeo4jBoltSplitHandshake();
    assert.equal(second, first);
    const hasHydrascopeDriver = fs.existsSync(
        path.resolve(__dirname, '..', '..', 'hydrascope', 'node_modules', 'neo4j-driver-bolt-connection', 'lib', 'bolt', 'handshake.js')
    );
    if (hasHydrascopeDriver) {
        assert.equal(first, true);
    }
});

test('hydrateAnchoredProjectSubgraph uses bounded point lookups without expanding jeanmind:core hub edges', async () => {
    const entityCalls = [];
    const relationCalls = [];
    const entities = {
        'jeanmind:core': { id: 'jeanmind:core', type: 'JeanMind', name: 'Jean Core', properties: { active_project: 'jean-sre' } },
        'projecttarget:jean-sre': { id: 'projecttarget:jean-sre', type: 'ProjectTarget', name: 'jean-sre', properties: { last_phase: '1.6_STRUCTURAL_STRESS_TEST' } },
        'stateconclusion:jean-sre-abc': { id: 'stateconclusion:jean-sre-abc', type: 'StateConclusion', name: 'jean-sre [1.6]: ok', properties: { summary: 'All clear' } },
        'goldenbrick:ledger-audit-sealer': { id: 'goldenbrick:ledger-audit-sealer', type: 'GoldenBrick', name: 'ledger-audit-sealer' },
    };
    const mockAdapter = {
        toJsonable: (v) => v,
        graph: {
            entities: {
                get: async (id) => {
                    entityCalls.push(id);
                    return entities[id] || null;
                },
            },
            relations: {
                list: async (opts) => {
                    relationCalls.push(opts);
                    if (opts.from_entity === 'jeanmind:core') {
                        throw new Error('Must never expand mega-hub jeanmind:core edges');
                    }
                    if (opts.from_entity === 'projecttarget:jean-sre' && opts.type === 'ACTIVE_CONCLUSION_FOR') {
                        return { items: [{ id: 'rel-1', from_entity: 'projecttarget:jean-sre', type: 'ACTIVE_CONCLUSION_FOR', to_entity: 'stateconclusion:jean-sre-abc' }] };
                    }
                    if (opts.from_entity === 'stateconclusion:jean-sre-abc' && opts.type === 'USES_GOLDEN_BRICK') {
                        return { items: [{ id: 'rel-2', from_entity: 'stateconclusion:jean-sre-abc', type: 'USES_GOLDEN_BRICK', to_entity: 'goldenbrick:ledger-audit-sealer' }] };
                    }
                    return { items: [] };
                },
            },
        },
    };

    const res = await hydrateAnchoredProjectSubgraph(mockAdapter, { targetProject: 'jean-sre', projSlug: 'jean-sre' });
    assert.deepEqual(
        res.entities.map((e) => e.id).sort(),
        ['goldenbrick:ledger-audit-sealer', 'jeanmind:core', 'projecttarget:jean-sre', 'stateconclusion:jean-sre-abc']
    );
    assert.equal(res.relations.length, 2);
    assert.equal(relationCalls.some((c) => c.from_entity === 'jeanmind:core'), false);
    assert.ok(entityCalls.includes('projecttarget:jean-sre'));
    assert.ok(entityCalls.includes('stateconclusion:jean-sre-abc'));
    assert.ok(entityCalls.includes('goldenbrick:ledger-audit-sealer'));

    // targetProject: 'fleet' resolves active_project from jeanmind:core
    relationCalls.length = 0;
    const fleetRes = await hydrateAnchoredProjectSubgraph(mockAdapter, { targetProject: 'fleet', projSlug: 'fleet' });
    assert.equal(fleetRes.entities.length, 4);
    assert.equal(fleetRes.resolvedProjectSlug, 'jean-sre');
    assert.equal(relationCalls.some((c) => c.from_entity === 'jeanmind:core'), false);

    // R01 regression: fleet active conclusion is hydrated when fleet itself is active
    const fleetOnlyAdapter = {
        toJsonable: (v) => v,
        graph: {
            entities: {
                get: async (id) => ({
                    'jeanmind:core': { id: 'jeanmind:core', type: 'JeanMind', name: 'Jean Core', properties: {} },
                    'projecttarget:fleet': { id: 'projecttarget:fleet', type: 'ProjectTarget', name: 'fleet' },
                    'stateconclusion:fleet-1': { id: 'stateconclusion:fleet-1', type: 'StateConclusion', name: 'fleet [OPEN]' },
                }[id] || null),
            },
            relations: {
                list: async (opts) => {
                    if (opts.from_entity === 'projecttarget:fleet' && opts.type === 'ACTIVE_CONCLUSION_FOR') {
                        return { items: [{ id: 'rel-f1', from_entity: 'projecttarget:fleet', type: 'ACTIVE_CONCLUSION_FOR', to_entity: 'stateconclusion:fleet-1' }] };
                    }
                    return { items: [] };
                },
            },
        },
    };
    const fleetOnlyRes = await hydrateAnchoredProjectSubgraph(fleetOnlyAdapter, { targetProject: 'fleet', projSlug: 'fleet' });
    assert.equal(fleetOnlyRes.resolvedProjectSlug, 'fleet');
    assert.deepEqual(
        fleetOnlyRes.entities.map((e) => e.id).sort(),
        ['jeanmind:core', 'projecttarget:fleet', 'stateconclusion:fleet-1']
    );
    assert.equal(fleetOnlyRes.relations.length, 1);

    // R01 regression: timeout and transient Bolt errors propagate instead of being swallowed
    const timeoutAdapter = {
        toJsonable: (v) => v,
        graph: {
            entities: {
                get: async () => {
                    throw new Error('HydraDB server exceeded query timeout');
                },
            },
            relations: { list: async () => ({ items: [] }) },
        },
    };
    await assert.rejects(
        () => hydrateAnchoredProjectSubgraph(timeoutAdapter, { targetProject: 'fleet', projSlug: 'fleet' }),
        /exceeded query timeout/i
    );

    // R01 regression: aborted signal halts sequential lookups immediately
    const ac = new AbortController();
    let abortedCalls = 0;
    const abortAdapter = {
        toJsonable: (v) => v,
        graph: {
            entities: {
                get: async () => {
                    abortedCalls += 1;
                    ac.abort();
                    return { id: 'jeanmind:core', properties: { active_project: 'jean-sre' } };
                },
            },
            relations: {
                list: async () => {
                    abortedCalls += 1;
                    return { items: [] };
                },
            },
        },
    };
    const abortedRes = await hydrateAnchoredProjectSubgraph(abortAdapter, { targetProject: 'fleet', projSlug: 'fleet', signal: ac.signal });
    assert.equal(abortedCalls, 1, 'aborted signal must stop further graph lookups immediately');
    assert.equal(abortedRes.relations.length, 0);

    // R01 regression: resetStaleSelfGraphAdapter resets on withSelfGraphTimeout message and ETIMEDOUT
    for (const errMsg of ['SelfGraph query timed out after 8000 ms', 'connect ETIMEDOUT 127.0.0.1:17688', 'HydraDB server exceeded query timeout']) {
        let closed = 0;
        const staleMock = {
            graph: { close: async () => { closed += 1; } },
            store: { disconnect: async () => { closed += 1; } },
        };
        assert.equal(await resetStaleSelfGraphAdapter(staleMock, new Error(errMsg)), true, `must reset adapter for: ${errMsg}`);
        assert.equal(closed, 2);
    }

    // Pool configuration and zero-leak guard on added helper slice
    const stateGraphSrc = fs.readFileSync(path.resolve(__dirname, '../src/state-graph.js'), 'utf8');
    assert.ok(stateGraphSrc.includes('maxConnectionPoolSize: 4'), 'must use maxConnectionPoolSize: 4');
    assert.ok(stateGraphSrc.includes('connectionAcquisitionTimeout: 8_000'), 'must use connectionAcquisitionTimeout: 8_000');
    const sliceStart = stateGraphSrc.indexOf('function swallowNonTransportError');
    const sliceEnd = stateGraphSrc.indexOf("/**\n * Hydrate Jean's persistent memory state");
    assert.ok(sliceStart > 0 && sliceEnd > sliceStart, 'must locate added hydration slice');
    assert.deepEqual(scanTextForLeaks(stateGraphSrc.slice(sliceStart, sliceEnd), 'src/state-graph.js#hydration'), []);
});
