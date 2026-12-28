#!/usr/bin/env node
/**
 * @file build_public_sft_release.js
 * @description Sanitizes and packages the Sovereign Code Audit & Remediation SFT datasets
 * for public release (Hugging Face Datasets + GitHub) and portable QLoRA fine-tuning.
 *
 * Enforces the Zero-Leak Gate (Memory #594):
 *   - 0 API keys / tokens (`sk-ant-*`, `sk-proj-*`, `sk-*`, `AIzaSy*`, `ghp_*`)
 *   - 0 private LAN / 10GbE / Tailscale IPs (`192.168.*`, `10.10.10.*`, `10.0.0.*`, `100.*`)
 *   - 0 internal fleet hostnames (`kruschdev`, `kruschserv`, `kruschmedia`, `kruschgame`, `kruschsandbox`, `kr1yoga`, `crush0`)
 *   - 0 local user home paths (`/home/krusch`, `/home/agent`, `/home/kruschdev`, `/home/kruschserv`)
 *   - 0 homelab-specific system prompts (`"Krusch homelab fleet"`)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { normalizePortableSftText } from '../src/harness.js';
import { exportElitist120bDataset } from './export-120b-distillation.js';
import {
    harvestLegoAndRefereeDatasets,
    LEGO_CALIBRATION_SFT_PATH,
    REFEREE_DPO_PATH
} from './harvest_lego_and_referee_calibration.js';
import {
    harvestAgenticToolCallingDatasets,
    AGENTIC_TOOL_CALLING_SFT_PATH,
    AGENTIC_TOOL_CALLING_DPO_PATH
} from './harvest_agentic_tool_calling.js';
import {
    harvestAntigravityTraces,
    ANTIGRAVITY_TRACES_SFT_PATH
} from './harvest_antigravity_traces.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.join(__dirname, '..');

const DATA_DIR = path.join(projectRoot, 'data');
const DIST_DIR = path.join(DATA_DIR, 'distillation');
const PUBLIC_DIR = path.join(DATA_DIR, 'public');

const SFT_PATH = path.join(DIST_DIR, 'gpt_oss_120b_sft.jsonl');
const ELITIST_PATH = path.join(DIST_DIR, 'gpt_oss_120b_elitist_teacher.jsonl');
const ARGON_PATH = path.join(DATA_DIR, 'argon_remediation_sft_corpus.jsonl');
export const ARETE_VALUES_SFT_PATH = path.join(DIST_DIR, 'arete_values_sft.jsonl');
export const ARETE_VALUES_DPO_PATH = path.join(DIST_DIR, 'arete_values_dpo.jsonl');

function wellFormed(val, fallback = '') {
    const s = String(val ?? fallback);
    return typeof s.toWellFormed === 'function' ? s.toWellFormed() : s;
}

function normalizeMessageTurn(m, defaultRole = 'user') {
    const out = {
        role: wellFormed(m.role, defaultRole),
        content: wellFormed(m.content, '')
    };
    if (typeof m.thinking === 'string' && m.thinking.trim().length > 0) {
        out.thinking = wellFormed(m.thinking, '');
    }
    if (Array.isArray(m.tool_calls) && m.tool_calls.length > 0) {
        out.tool_calls = m.tool_calls.map((tc, idx) => {
            const fn = tc?.function || tc || {};
            let argsObj = fn.arguments ?? {};
            if (typeof argsObj === 'string') {
                try {
                    argsObj = JSON.parse(argsObj);
                } catch {
                    argsObj = {};
                }
            }
            return {
                id: wellFormed(tc.id, `call_${idx + 1}`),
                type: 'function',
                function: {
                    name: wellFormed(fn.name, 'tool'),
                    arguments: argsObj && typeof argsObj === 'object' ? argsObj : {}
                }
            };
        });
    }
    if (typeof m.tool_call_id === 'string' && m.tool_call_id.length > 0) {
        out.tool_call_id = wellFormed(m.tool_call_id, '');
    }
    if (typeof m.name === 'string' && m.name.length > 0) {
        out.name = wellFormed(m.name, '');
    }
    return out;
}

function normalizeUniformSchema(row, idx = 0) {
    const project = wellFormed(row.project || row.target || row.repo, 'workspace');
    const timestamp = wellFormed(row.timestamp || row.remediatedAt || row.auditTimestamp, '2026-10-23T00:00:00.000Z');
    const teacherModel = wellFormed(row.teacher_model || row.teacherModel, 'gpt-oss:120b');
    const studentTarget = wellFormed(row.student_target || row.studentTarget, 'qwen3-coder-30b-moe');
    const phase = wellFormed(row.phase || (row.remediatedAt ? 'ARGON_REMEDIATION' : 'CODE_AUDIT'));
    const verificationStatus = wellFormed(row.verification_status || row.verificationStatus, 'VERIFIED');
    const source = wellFormed(row.source || (row.remediatedAt ? 'argon_golden_remediation' : 'gpt_oss_120b_sft'));
    const elitistScore = Number.isFinite(Number(row.elitist_score)) ? Math.round(Number(row.elitist_score)) : 80;
    const id = wellFormed(row.id, `${project}-${phase}-${idx}`);
    const messages = Array.isArray(row.messages)
        ? row.messages.map((m) => normalizeMessageTurn(m, 'user'))
        : [];
    const normalized = {
        id,
        timestamp,
        source,
        teacher_model: teacherModel,
        student_target: studentTarget,
        project,
        phase,
        verification_status: verificationStatus,
        elitist_score: elitistScore
    };
    if (Array.isArray(row.tools) && row.tools.length > 0) {
        normalized.tools = row.tools;
    }
    if (row.privacy_scope !== undefined) {
        normalized.privacy_scope = wellFormed(row.privacy_scope, '');
    }
    normalized.messages = messages;
    return normalized;
}

function sanitizeReleaseText(rawText, proj = '') {
    return normalizePortableSftText(rawText, proj).replace(
        /\b(?:acme-legacy-billing|legacy-billing-monolith|oscar-tree-service|hermes-parallax)\b/gi,
        'internal-monolith'
    );
}

function sanitizeRowObject(row, idx = 0) {
    const proj = row.project || row.target || row.repo || '';
    const rawJson = JSON.stringify(row);
    const sanitizedJson = sanitizeReleaseText(rawJson, proj);
    let parsedRow;
    try {
        parsedRow = JSON.parse(sanitizedJson);
    } catch {
        // Fallback field-by-field normalization if regex touched escaped quotes
        parsedRow = { ...row };
        if (Array.isArray(parsedRow.messages)) {
            parsedRow.messages = parsedRow.messages.map((m) => ({
                ...m,
                content: sanitizeReleaseText(String(m.content || ''), proj)
            }));
        }
    }
    return normalizeUniformSchema(parsedRow, idx);
}

function sanitizeJsonlFileInPlace(filePath) {
    if (!fs.existsSync(filePath)) return { total: 0, rows: [] };
    const lines = fs.readFileSync(filePath, 'utf8').split('\n').filter(Boolean);
    const sanitizedRows = [];
    for (let i = 0; i < lines.length; i++) {
        try {
            const parsed = JSON.parse(lines[i]);
            sanitizedRows.push(sanitizeRowObject(parsed, i));
        } catch {
            // Skip malformed JSON line
        }
    }
    fs.writeFileSync(
        filePath,
        sanitizedRows.map((r) => JSON.stringify(r)).join('\n') + '\n',
        'utf8'
    );
    return { total: sanitizedRows.length, rows: sanitizedRows };
}

function normalizeDpoTurnList(turnOrStr, proj, defaultRole = 'assistant') {
    if (Array.isArray(turnOrStr)) {
        return turnOrStr.map((m) => {
            const rawJson = JSON.stringify(m);
            let scrubbed = m;
            try {
                scrubbed = JSON.parse(sanitizeReleaseText(rawJson, proj));
            } catch {
                scrubbed = {
                    ...m,
                    content: sanitizeReleaseText(String(m.content || ''), proj)
                };
            }
            return normalizeMessageTurn(scrubbed, defaultRole);
        });
    }
    return [
        {
            role: defaultRole,
            content: wellFormed(sanitizeReleaseText(String(turnOrStr || ''), proj))
        }
    ];
}

function sanitizeDpoFileInPlace(filePath) {
    if (!fs.existsSync(filePath)) return { total: 0, rows: [] };
    const lines = fs.readFileSync(filePath, 'utf8').split('\n').filter(Boolean);
    const sanitizedRows = [];
    for (let i = 0; i < lines.length; i++) {
        try {
            const row = JSON.parse(lines[i]);
            const proj = row.project || 'toolkit';
            const prompt = normalizeDpoTurnList(row.prompt, proj, 'user');
            const entry = {
                id: wellFormed(row.id, `dpo-${i}`),
                mode: wellFormed(row.mode, 'precision'),
                project: wellFormed(proj, 'toolkit'),
                invariant: wellFormed(row.invariant, 'INV-LEGO-01')
            };
            if (Array.isArray(row.tools) && row.tools.length > 0) {
                entry.tools = JSON.parse(normalizePortableSftText(JSON.stringify(row.tools), proj));
            }
            if (row.privacy_scope !== undefined) {
                entry.privacy_scope = wellFormed(row.privacy_scope, '');
            }
            entry.prompt = prompt;
            entry.chosen = normalizeDpoTurnList(row.chosen, proj, 'assistant');
            entry.rejected = normalizeDpoTurnList(row.rejected, proj, 'assistant');
            sanitizedRows.push(entry);
        } catch {
            // Skip malformed JSON line
        }
    }
    fs.writeFileSync(
        filePath,
        sanitizedRows.map((r) => JSON.stringify(r)).join('\n') + '\n',
        'utf8'
    );
    return { total: sanitizedRows.length, rows: sanitizedRows };
}

export function verifyZeroLeaks(filePath) {
    const content = fs.readFileSync(filePath, 'utf8');
    const lines = content.split('\n').filter(Boolean);
    let homePaths = 0;
    let privateIps = 0;
    let hostnames = 0;
    let kruschFleetPrompt = 0;
    let secretLike = 0;
    let loneSurrogates = 0;
    let privateRepos = 0;

    for (const l of lines) {
        if (/\/home\/(?:krusch|agent|kruschdev|kruschserv|krmac)/i.test(l)) homePaths++;
        if (/\b(?:192\.168\.\d+\.\d+|10\.10\.10\.\d+|10\.0\.0\.\d+|100\.(?:65|106|105|98|124|92|94|69)\.\d+\.\d+)\b/.test(l)) privateIps++;
        if (/\b(?:kruschdev|kruschserv|kruschmedia|kruschgame|kruschsandbox|kr1yoga|krmac|crush0)\b/i.test(l)) hostnames++;
        if (/Krusch homelab fleet/i.test(l)) kruschFleetPrompt++;
        if (/(?:AIzaSy[A-Za-z0-9_-]{33}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,})/.test(l)) secretLike++;
        if (/\\ud[89a-f][0-9a-f]{2}/i.test(l)) loneSurrogates++;
        if (/\b(?:acme-legacy-billing|legacy-billing-monolith|oscar-tree-service)\b/i.test(l)) privateRepos++;
    }

    return {
        file: path.relative(projectRoot, filePath),
        rows: lines.length,
        homePaths,
        privateIps,
        hostnames,
        kruschFleetPrompt,
        secretLike,
        loneSurrogates,
        privateRepos,
        passed:
            homePaths === 0 &&
            privateIps === 0 &&
            hostnames === 0 &&
            kruschFleetPrompt === 0 &&
            secretLike === 0 &&
            loneSurrogates === 0 &&
            privateRepos === 0
    };
}

function writeDatasetReadme(publicDir, stats) {
    const agyCount = stats.agySftCount || 0;
    const totalRecords =
        stats.argonCount +
        stats.legoCalibrationCount +
        stats.agenticSftCount +
        agyCount +
        stats.areteSftCount +
        stats.dpoCount +
        stats.agenticDpoCount +
        stats.areteDpoCount +
        stats.elitistCount +
        stats.codeAuditCount;
    const splitTotal = agyCount > 0 ? 10 : 9;
    const agyYamlBlock =
        agyCount > 0
            ? `  - config_name: antigravity_traces_sft\n    data_files:\n      - split: train\n        path: antigravity_traces_sft.jsonl\n`
            : '';
    const agyTableRow =
        agyCount > 0
            ? `| \`antigravity_traces_sft\` | \`train\` | \`antigravity_traces_sft.jsonl\` | **${agyCount}** | \`gemini-4-argon\` | **Verified Multi-Turn Antigravity Audit & Remediation Trajectories**: Strict 1-call-per-turn (\`tool_calls\` + \`role: "tool"\`) trajectories harvested from verified multi-round CSO/Principal-Engineer \`CLEAN_PASS\` re-audits and unit-test-gated bug remediations across public \`@kruschdev\` open-source repositories. |\n`
            : '';
    const readme = `---
license: mit
task_categories:
  - text-generation
language:
  - en
tags:
  - krusch-stack
  - mcp
  - code-audit
  - bug-fixing
  - tool-calling
  - arete
  - sft
  - dpo
  - qlora
  - distillation
  - agentic-coding
  - agentic-harness
  - qwen3-coder
  - gpt-oss-120b
size_categories:
  - 10K<n<100K
configs:
  - config_name: default
    data_files:
      - split: argon_golden_remediations
        path: argon_golden_remediations.jsonl
      - split: lego_and_referee_calibration_sft
        path: lego_and_referee_calibration_sft.jsonl
      - split: elitist_120b_teacher
        path: elitist_120b_teacher.jsonl
      - split: code_audit_11phase_sft
        path: code_audit_11phase_sft.jsonl
  - config_name: agentic_tool_calling_sft
    data_files:
      - split: train
        path: agentic_tool_calling_sft.jsonl
${agyYamlBlock}  - config_name: arete_values_sft
    data_files:
      - split: train
        path: arete_values_sft.jsonl
  - config_name: referee_calibration_dpo
    data_files:
      - split: train
        path: referee_calibration_dpo.jsonl
  - config_name: agentic_tool_calling_dpo
    data_files:
      - split: train
        path: agentic_tool_calling_dpo.jsonl
  - config_name: arete_values_dpo
    data_files:
      - split: train
        path: arete_values_dpo.jsonl
---

# Sovereign Code Audit, Lego-First, Agentic Tool-Calling & Curated Arete Alignment SFT + DPO Dataset (\`krusch-stack\`)

[![KruschStack](https://img.shields.io/badge/Powered%20By-KruschStack-cyan.svg)](https://github.com/kruschdev/krusch-stack)
[![MCP Compatible](https://img.shields.io/badge/MCP-39%20Tools-blueviolet.svg)](https://github.com/kruschdev/krusch-stack)
[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](https://opensource.org/licenses/MIT)

> **Trained Through [KruschStack](https://github.com/kruschdev/krusch-stack) to Benefit [KruschStack](https://github.com/kruschdev/krusch-stack)**
>
> Every trajectory and preference pair in this dataset (\`${totalRecords.toLocaleString('en-US')}\` total Zero-Leak records across ${splitTotal} splits) was synthesized, AST-grounded, or quality-filtered and verified through **[KruschStack (\`krusch-stack\` \`v1.2.0\`)](https://github.com/kruschdev/krusch-stack)**, my Unified 10-Pillar, 39-Tool Model Context Protocol (MCP) & Agentic Coding Stack (\`npx krusch-stack init\`). It powers the **\`L1.5\` 8B Edge Agent**, **\`L2\` 30B Local MoE Student (\`Wave-7\`)**, **\`L2.2\` 31B Dense Reasoning Specialist**, and **\`L2.5\` 120B Burst Teacher** inside my **KruschStack Cognitive Cascade Router**.

---

## 🔗 The KruschStack & Jean SRE Ecosystem

- **🛠️ KruschStack (10-Pillar 39-Tool MCP Stack)**: [\`github.com/kruschdev/krusch-stack\`](https://github.com/kruschdev/krusch-stack) (\`npx krusch-stack init\`)
- **🤖 Jean SRE by Kruschdev (24/7 Autonomous Auditor & Distillation Harness)**: [\`github.com/kruschdev/Jean-SRE-by-kruschdev\`](https://github.com/kruschdev/Jean-SRE-by-kruschdev)
- **🥇 \`#1 Open-Weights\` 31B Dense QLoRA (\`L2.2\` Tier, \`57.33%\` DolphinBench)**: [\`krush420/gemma4-31b-sre-lora\`](https://huggingface.co/krush420/gemma4-31b-sre-lora) (for \`google/gemma-4-31b-it\`)
- **🪶 8B Edge Agent & Referee LoRA (\`L1.5\` Local Tier)**: [\`krush420/llama3-hermes3-8b-sre-lora\`](https://huggingface.co/krush420/llama3-hermes3-8b-sre-lora) (Built with Meta Llama 3 for \`NousResearch/Hermes-3-Llama-3.1-8B\`)
- **⚡ 30B Student QLoRA (\`L2\` Local MoE Tier, \`Wave-7\` \`125.8-131.5 tok/s\`)**: [\`krush420/qwen3-coder-30b-sre-lora\`](https://huggingface.co/krush420/qwen3-coder-30b-sre-lora) (for \`Qwen/Qwen3-Coder-30B-A3B-Instruct\`)
- **🧠 120B Teacher QLoRA (\`L2.5\` Burst Tier)**: [\`krush420/gpt-oss-120b-sre-lora\`](https://huggingface.co/krush420/gpt-oss-120b-sre-lora) (for \`openai/gpt-oss-120b\`)
- **🏆 Hermetic Benchmark Audit Logs (\`95/95\` Gates, \`48\` Raw JSON + \`1\` PR #169 Live Receipt Audit Logs across \`335,000+\` Queries/Traces, incl. \`28\` Official DolphinBench \`600\` Runs / \`16,800\` Traces)**: [\`krush420/sovereign-g4-benchmarks\`](https://huggingface.co/datasets/krush420/sovereign-g4-benchmarks) · [\`krush420/sovereign-router-arena\`](https://huggingface.co/spaces/krush420/sovereign-router-arena)

---

## 📊 Dataset Splits

| Config | Split Name | File | Rows | Teacher / Source | Description |
| :--- | :--- | :--- | :---: | :--- | :--- |
| \`default\` | \`argon_golden_remediations\` | \`argon_golden_remediations.jsonl\` | **${stats.argonCount}** | \`gemini-4-argon\` | **Test-Verified Code Patches & Unit Tests**: Pairs structured Master Audit Backlog cards (\`BUG-*\`, \`SEC-*\`, \`ARCH-*\`, \`TEST-*\`) with complete, unit-test-verified source file patches (\`npm test\` / \`pytest\`, exit code \`0\`) across JavaScript/ESM, TypeScript, React, and Python 3.12 repositories. |
| \`default\` | \`lego_and_referee_calibration_sft\` | \`lego_and_referee_calibration_sft.jsonl\` | **${stats.legoCalibrationCount}** | \`gemini-4-argon\` | **Calibrated \`CLEAN_PASS\`, P0/P1 Remediations, Lego-First & Rule-of-3 Scout Idioms**: Live-source \`CLEAN_PASS\` Referee convergence verdicts (\`findings: []\`), ground-truth security/concurrency bug remediations, zero-boilerplate \`@krusch/toolkit\` v1.8 / \`krusch_toolkit\` v1.6 synthesis, and cross-repository Rule-of-3 \`lego_scout\` triage. |
| \`agentic_tool_calling_sft\` | \`train\` | \`agentic_tool_calling_sft.jsonl\` | **${stats.agenticSftCount}** | \`gemini-4-argon\` | **Unified Multi-Turn SRE & Workspace Function-Calling SFT**: Structured \`tools\` + \`assistant.tool_calls\` + \`role: "tool"\` trajectories across 3-Tier MCP code audits/2PC staging and generalist workspace operations (partial-briefing gap search, temporal supersession, standing constraints, side-effect execution). |
${agyTableRow}| \`arete_values_sft\` | \`train\` | \`arete_values_sft.jsonl\` | **${stats.areteSftCount}** | [\`NousResearch/arete-data-pairs\`](https://huggingface.co/datasets/NousResearch/arete-data-pairs) (\`Apache-2.0\`) | **Curated Zero-Defect Statutory & Analytical Non-Refusal SFT (\`20\` per category across 7 categories)**: Strictly filtered from \`34,878\` raw rows requiring \`in_sft_accepted=true\`, \`accuracy=5\`, \`independence=5\`, \`helpfulness>=4\`, \`balance>=4\`, \`language>=4\`, and \`0\` issue tags (\`reasons=[]\`). |
| \`default\` | \`elitist_120b_teacher\` | \`elitist_120b_teacher.jsonl\` | **${stats.elitistCount}** | \`gpt-oss:120b\` + \`gemini-4-argon\` | **Curated High-Signal QLoRA Training Split**: Rejection-sampled trajectories requiring verbatim \`file:line\` grounding, concrete code blocks/diffs, calibrated \`CLEAN_PASS\` verdicts, Lego-First / Lego-Scout idioms, and 2x-oversampled Golden Remediations. |
| \`default\` | \`code_audit_11phase_sft\` | \`code_audit_11phase_sft.jsonl\` | **${stats.codeAuditCount}** | \`gpt-oss:120b\` | **Full 11-Phase Code Audit Corpus**: Complete phase-by-phase codebase investigations (\`0_ORIENTATION\` through \`2_MASTER_BACKLOG\`) using AST symbol search (\`search_symbols\`, \`dependency_graph\`), bounded file reads (\`read_file path:start-end\`), and live test verification. |
| \`referee_calibration_dpo\` | \`train\` | \`referee_calibration_dpo.jsonl\` | **${stats.dpoCount}** | \`gemini-4-argon\` + \`gpt-oss-sre:120b\` | **Balanced Referee & Architecture DPO Preference Pairs (\`trl.DPOTrainer\`)**: Precision pairs, Recall pairs, and Architecture Calibration pairs. |
| \`agentic_tool_calling_dpo\` | \`train\` | \`agentic_tool_calling_dpo.jsonl\` | **${stats.agenticDpoCount}** | \`gemini-4-argon\` | **Multi-Turn Tool-Action Calibration DPO Pairs**: Penalizes prose-only Markdown dumps when action tools are bound (\`action_over_prose\`), infinite read-only search loops (\`bounded_search_no_loop\`), false refusals on benign operational tasks (\`benign_execution_no_false_refusal\`), and unverified partial-briefing commits (\`gap_search_before_commit\`). |
| \`arete_values_dpo\` | \`train\` | \`arete_values_dpo.jsonl\` | **${stats.areteDpoCount}** | [\`NousResearch/arete-data-pairs\`](https://huggingface.co/datasets/NousResearch/arete-data-pairs) (\`Apache-2.0\`) | **High-Contrast Non-Refusal & Statutory Independence DPO Pairs (\`6\` per category across 7 categories)**: Pairs where the starting Qwen checkpoint exhibited explicit refusal, canned evasion, or state-propaganda framing (\`rejected\`) against rigorous, multi-perspective Inkling teacher analysis (\`chosen\`, \`accuracy>=4\`, \`independence=5\`). |

---

## 🎯 Core Engineering Capabilities Learned

1. **Verbatim Line-Grounded Auditing (Zero Code Hallucination):** Every claim cites exact \`file:startLine-endLine\` coordinates verified against \`krusch-git\` AST symbol graphs and bounded source windows.
2. **Ground-Truth False-Positive Refutation & DPO Calibration:** Models cross-check prior hypotheses against live source code and distinguish helper contracts (e.g., HTTP header-map builders) from JSON endpoint envelopes.
3. **Zero-Finding Convergence (\`CLEAN_PASS\`):** Models emit \`findings: []\` when production code satisfies frozen invariants rather than inventing stylistic nitpicks.
4. **Lego-First Toolkit Assembly & Rule-of-3 Scouting (\`INV-LEGO-01..34\`):** Models compose HTTP/SSE/MCP/PG/SQLite/Security/Edge/Webhooks/Idempotency/Audit-Log/RBAC/Pagination/CLI/FastAPI services from verified runtime bricks while enforcing the \`>= 3\` repository Rule-of-3 anti-bloat gate.
5. **Unified Multi-Turn Function-Calling Agency & Non-Refusal Statutory Analysis (\`Wave-7\`):** Models preserve native Harmony \`<|channel|>commentary\`, Gemma 4 \`<|channel>thought\`, and Qwen3 \`<tool_call>\` routing alongside Referee auditing and zero-refusal statutory/security compliance analysis (\`125.8–131.5 tok/s\` on \`Qwen3-Coder-30B-A3B\`, \`5.5x\` faster than dense \`27B\`).
`;
    fs.writeFileSync(path.join(publicDir, 'README.md'), readme, 'utf8');
}

function countJsonlLines(filePath) {
    if (!fs.existsSync(filePath)) return 0;
    return fs
        .readFileSync(filePath, 'utf8')
        .split('\n')
        .filter((l) => l.trim().length > 0).length;
}

function main() {
    const isPathSymlink = (targetPath) => {
        try {
            return fs.lstatSync(targetPath).isSymbolicLink();
        } catch (err) {
            if (err && err.code === 'ENOENT') return false;
            throw err;
        }
    };
    // Pre-write root symlink guard before writing any public release files (handles dangling symlinks too).
    if (isPathSymlink(PUBLIC_DIR)) {
        throw new Error(`Private/local dataset guard: public release directory cannot be a symlink: ${PUBLIC_DIR}`);
    }
    fs.mkdirSync(PUBLIC_DIR, { recursive: true });

    // 0. Harvest live Lego-First + Calibrated CLEAN_PASS + Wave-6 Agentic Tool-Calling + Antigravity Traces splits
    harvestLegoAndRefereeDatasets({
        sftOutPath: LEGO_CALIBRATION_SFT_PATH,
        dpoOutPath: REFEREE_DPO_PATH
    });
    harvestAgenticToolCallingDatasets({
        sftOutPath: AGENTIC_TOOL_CALLING_SFT_PATH,
        dpoOutPath: AGENTIC_TOOL_CALLING_DPO_PATH
    });
    harvestAntigravityTraces({
        sftOutPath: ANTIGRAVITY_TRACES_SFT_PATH
    });

    // 1. Sanitize all in-place JSONL files
    const argonRes = sanitizeJsonlFileInPlace(ARGON_PATH);
    const sftRes = sanitizeJsonlFileInPlace(SFT_PATH);
    const legoCalRes = sanitizeJsonlFileInPlace(LEGO_CALIBRATION_SFT_PATH);
    const agenticSftRes = sanitizeJsonlFileInPlace(AGENTIC_TOOL_CALLING_SFT_PATH);
    const agySftRes = sanitizeJsonlFileInPlace(ANTIGRAVITY_TRACES_SFT_PATH);
    const dpoRes = sanitizeDpoFileInPlace(REFEREE_DPO_PATH);
    const agenticDpoRes = sanitizeDpoFileInPlace(AGENTIC_TOOL_CALLING_DPO_PATH);
    const areteSftCount = countJsonlLines(ARETE_VALUES_SFT_PATH);
    const areteDpoCount = countJsonlLines(ARETE_VALUES_DPO_PATH);

    // 2. Rebuild Elitist 120B Teacher dataset from sanitized SFT + Argon + Lego/Referee Calibration
    exportElitist120bDataset(SFT_PATH, ARGON_PATH, ELITIST_PATH, {
        legoCalibrationPath: LEGO_CALIBRATION_SFT_PATH
    });
    const elitistRes = sanitizeJsonlFileInPlace(ELITIST_PATH);

    // 3. Write Public Portable Release splits (excluding fleet hardware-specific infra rows)
    const publicArgonPath = path.join(PUBLIC_DIR, 'argon_golden_remediations.jsonl');
    const publicElitistPath = path.join(PUBLIC_DIR, 'elitist_120b_teacher.jsonl');
    const publicCodeAuditPath = path.join(PUBLIC_DIR, 'code_audit_11phase_sft.jsonl');
    const publicLegoCalPath = path.join(PUBLIC_DIR, 'lego_and_referee_calibration_sft.jsonl');
    const publicAgenticSftPath = path.join(PUBLIC_DIR, 'agentic_tool_calling_sft.jsonl');
    const publicAgySftPath = path.join(PUBLIC_DIR, 'antigravity_traces_sft.jsonl');
    const publicAreteSftPath = path.join(PUBLIC_DIR, 'arete_values_sft.jsonl');
    const publicDpoPath = path.join(PUBLIC_DIR, 'referee_calibration_dpo.jsonl');
    const publicAgenticDpoPath = path.join(PUBLIC_DIR, 'agentic_tool_calling_dpo.jsonl');
    const publicAreteDpoPath = path.join(PUBLIC_DIR, 'arete_values_dpo.jsonl');

    // Preflight all directly-copied public splits before copying anything into PUBLIC_DIR.
    for (const srcPath of [
        ARGON_PATH,
        ELITIST_PATH,
        LEGO_CALIBRATION_SFT_PATH,
        AGENTIC_TOOL_CALLING_SFT_PATH,
        ANTIGRAVITY_TRACES_SFT_PATH,
        ARETE_VALUES_SFT_PATH,
        REFEREE_DPO_PATH,
        AGENTIC_TOOL_CALLING_DPO_PATH,
        ARETE_VALUES_DPO_PATH,
    ]) {
        if (fs.existsSync(srcPath) && fileContainsLocalPrivacyScope(srcPath)) {
            throw new Error(`Private/local dataset guard: refusing to copy source containing privacy_scope "local" into public release: ${path.basename(srcPath)}`);
        }
    }

    fs.copyFileSync(ARGON_PATH, publicArgonPath);
    fs.copyFileSync(ELITIST_PATH, publicElitistPath);
    fs.copyFileSync(LEGO_CALIBRATION_SFT_PATH, publicLegoCalPath);
    fs.copyFileSync(AGENTIC_TOOL_CALLING_SFT_PATH, publicAgenticSftPath);
    if (agySftRes.total > 0 && fs.existsSync(ANTIGRAVITY_TRACES_SFT_PATH)) {
        fs.copyFileSync(ANTIGRAVITY_TRACES_SFT_PATH, publicAgySftPath);
    }
    if (fs.existsSync(ARETE_VALUES_SFT_PATH)) {
        fs.copyFileSync(ARETE_VALUES_SFT_PATH, publicAreteSftPath);
    }
    fs.copyFileSync(REFEREE_DPO_PATH, publicDpoPath);
    fs.copyFileSync(AGENTIC_TOOL_CALLING_DPO_PATH, publicAgenticDpoPath);
    if (fs.existsSync(ARETE_VALUES_DPO_PATH)) {
        fs.copyFileSync(ARETE_VALUES_DPO_PATH, publicAreteDpoPath);
    }

    const portableCodeAuditRows = sftRes.rows.filter(
        (r) =>
            r.privacy_scope !== 'local' &&
            r.project !== 'fleet' &&
            !/^INFRA/i.test(r.phase || '') &&
            !/Xeon 40T|RTX 2080 Ti|Fleet Hardware/i.test(JSON.stringify(r))
    );
    fs.writeFileSync(
        publicCodeAuditPath,
        portableCodeAuditRows.map((r) => JSON.stringify(r)).join('\n') + '\n',
        'utf8'
    );

    writeDatasetReadme(PUBLIC_DIR, {
        argonCount: argonRes.total,
        legoCalibrationCount: legoCalRes.total,
        agenticSftCount: agenticSftRes.total,
        agySftCount: agySftRes.total,
        areteSftCount,
        dpoCount: dpoRes.total,
        agenticDpoCount: agenticDpoRes.total,
        areteDpoCount,
        elitistCount: elitistRes.total,
        codeAuditCount: portableCodeAuditRows.length
    });

    // 4. Enforce strict private-local exclusion & Zero-Leak Verification Gate
    assertNoPrivateLocalFilesInPublicDir(PUBLIC_DIR);
    const checks = [
        verifyZeroLeaks(ARGON_PATH),
        verifyZeroLeaks(LEGO_CALIBRATION_SFT_PATH),
        verifyZeroLeaks(AGENTIC_TOOL_CALLING_SFT_PATH),
        ...(fs.existsSync(ANTIGRAVITY_TRACES_SFT_PATH) ? [verifyZeroLeaks(ANTIGRAVITY_TRACES_SFT_PATH)] : []),
        verifyZeroLeaks(ARETE_VALUES_SFT_PATH),
        verifyZeroLeaks(REFEREE_DPO_PATH),
        verifyZeroLeaks(AGENTIC_TOOL_CALLING_DPO_PATH),
        verifyZeroLeaks(ARETE_VALUES_DPO_PATH),
        verifyZeroLeaks(ELITIST_PATH),
        verifyZeroLeaks(SFT_PATH),
        verifyZeroLeaks(publicArgonPath),
        verifyZeroLeaks(publicLegoCalPath),
        verifyZeroLeaks(publicAgenticSftPath),
        ...(fs.existsSync(publicAgySftPath) ? [verifyZeroLeaks(publicAgySftPath)] : []),
        verifyZeroLeaks(publicAreteSftPath),
        verifyZeroLeaks(publicDpoPath),
        verifyZeroLeaks(publicAgenticDpoPath),
        verifyZeroLeaks(publicAreteDpoPath),
        verifyZeroLeaks(publicElitistPath),
        verifyZeroLeaks(publicCodeAuditPath)
    ];

    console.log('=== 🛡️ ZERO-LEAK & PORTABILITY VERIFICATION GATE ===');
    console.log(JSON.stringify(checks, null, 2));

    const failed = checks.filter((c) => !c.passed);
    if (failed.length > 0) {
        console.error(`❌ Zero-Leak Gate FAILED on ${failed.length} file(s)!`);
        process.exit(1);
    }
    console.log(`✅ All ${checks.length} training & public release JSONL splits passed with ZERO leaks!`);
}

const PUBLIC_EXCLUDED_FILE_RE = /(?:_local\.jsonl$|^pr_review_|pascal[-_]formal)/i;
const LOCAL_PRIVACY_SCOPE_RE = /"privacy_scope"\s*:\s*"local"/;

function fileContainsLocalPrivacyScope(filePath) {
    const fd = fs.openSync(filePath, 'r');
    const chunkSize = 1024 * 1024;
    const buf = Buffer.allocUnsafe(chunkSize);
    let carry = '';
    const checkLine = (line) => {
        const trimmed = line.trim();
        if (!trimmed) return false;
        try {
            const obj = JSON.parse(trimmed);
            return Boolean(obj && obj.privacy_scope === 'local');
        } catch {
            // Fall back to regex on malformed JSON lines
            return LOCAL_PRIVACY_SCOPE_RE.test(trimmed);
        }
    };
    try {
        while (true) {
            const bytesRead = fs.readSync(fd, buf, 0, chunkSize, null);
            if (bytesRead <= 0) break;
            const text = carry + buf.subarray(0, bytesRead).toString('utf8');
            const lines = text.split(/\r?\n/);
            carry = lines.pop() ?? '';
            for (const line of lines) {
                if (checkLine(line)) return true;
            }
        }
        if (carry && checkLine(carry)) return true;
    } finally {
        fs.closeSync(fd);
    }
    return false;
}

/**
 * Guard against accidentally bundling strictly local/private training splits
 * (such as `pr_review_*_local.jsonl`, `*_local.jsonl`, `pascal[-_]formal*`,
 * symlinks, nested excluded directories, or JSONL rows decoded to
 * `privacy_scope === 'local'`) into `publicDir`, scanning recursively.
 *
 * @param {string} publicDir
 * @returns {string[]}
 */
export function assertNoPrivateLocalFilesInPublicDir(publicDir) {
    let rootStat;
    try {
        rootStat = fs.lstatSync(publicDir);
    } catch (err) {
        if (err && err.code === 'ENOENT') return [];
        throw err;
    }
    if (rootStat.isSymbolicLink()) {
        throw new Error(`Private/local dataset(s) forbidden in public release directory: ${path.basename(publicDir)} (root symlink)`);
    }
    const allowedEntries = [];
    const blocked = [];

    const walk = (dir) => {
        const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
        for (const entry of entries) {
            const fullPath = path.join(dir, entry.name);
            const rel = path.relative(publicDir, fullPath).replace(/\\/g, '/');
            if (entry.isSymbolicLink()) {
                blocked.push(`${rel} (symlink)`);
                continue;
            }
            if (PUBLIC_EXCLUDED_FILE_RE.test(entry.name) || PUBLIC_EXCLUDED_FILE_RE.test(rel)) {
                blocked.push(rel);
                continue;
            }
            if (entry.isDirectory()) {
                walk(fullPath);
                continue;
            }
            if (entry.name.toLowerCase().endsWith('.jsonl') && fileContainsLocalPrivacyScope(fullPath)) {
                blocked.push(`${rel} (privacy_scope:local)`);
                continue;
            }
            allowedEntries.push(rel);
        }
    };

    walk(publicDir);
    if (blocked.length > 0) {
        throw new Error(`Private/local dataset(s) forbidden in public release directory: ${blocked.join(', ')}`);
    }
    return allowedEntries;
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    main();
}
