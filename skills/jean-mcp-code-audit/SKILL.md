---
name: jean-mcp-code-audit
description: Explicit 3-Tier MCP tool playbook and verification protocol for Jean SRE across all 11 Code Audit phases and Companion Mode
---

# 🧭 Jean SRE 3-Tier MCP Code Audit Skill (`/jean-mcp-code-audit`)

> Last updated: 2026-11-30

Authoritative MCP tool execution and context-grounding playbook for **Jean SRE** (`jean_sre_sweep.js` and `harness.js`). Every determination made by Jean MUST be grounded in full symbol implementations, multi-hop caller/ontology graphs, and project invariants retrieved via the 3-Tier MCP ecosystem.

---

## 🛠️ Explicit MCP Tool Catalog & Exact Call Signatures

### Tier 1: Invariants & Memory (`krusch-context-mcp`)
- `krusch_context_retrieve({"query":"<topic>","include_state":true,"limit_tokens":2000})` & `krusch_context_nudge({"trigger":"pre_commit","code":"<code>","file_path":"<path>"})`.

### Tier 2A: AST Symbols & Callers (`krusch-git`)
- `krusch_git_file_symbols({"repo":"<proj>","file_path":"<path>"})`, `search_symbols <sym>`, `dependency_graph <sym>`, `krusch_git_semantic_search({"repo":"<proj>","query":"<q>"})`, `read_file <path>:<start>-<end>`.

### Tier 2B: OS Files & Page Memory (`krusch-fs`)
- `krusch_fs_locate({"pattern":"<glob>","node":"kruschdev"})`, `krusch_fs_page_tree({"path":"<p>","node":"kruschdev"})`, `krusch_fs_read_page({"path":"<p>","page_number":1,"node":"kruschdev"})`, `krusch_fs_search({"query":"<q>","node":"kruschdev"})`.

### Tier 2C & 2D: Multi-Hop Graph & 2-Hop Blast Radius (`hydrascope` & `krusch-brick-exchange`)
- `hydrascope_ingest_directory({"targetDir":"<project_path>"})` FIRST -> `hydrascope_traverse_context({"query":"<task>","maxHops":3,"includeBrickOntology":true})` (AST/`READS_ENV`/`SUPERSEDES`/`:GOVERNS`).
- `brick_blast_radius({"repoDir":"<project_path>","changedFiles":["<rel_path>"]})` (2-hop AST cones & Policy Floor).

### Tier 2E: Frontend & Visual (`krusch-frontend-mcp` & Argon)
- `query_design_rules`, `analyze_layout_structure`, `get_canonical_template`, `auditPageWithArgon(url,{thinkingLevel:'high'})`, `vision_capture`.

---

## 📋 Phase-by-Phase Mandatory MCP Tool Matrix

| Audit Phase | Required Primary MCP Tools | Mandatory Context Verification Rule |
| :--- | :--- | :--- |
| **`0_ORIENTATION`** | `krusch_context_retrieve`, `hydrascope_ingest_directory` -> `hydrascope_traverse_context`, `krusch_fs_page_tree`, `krusch_git_file_symbols` | Ingest target directory into HydraDB FIRST, traverse 3-hop architecture + brick ontology, and read `AGENTS.md`, `spec.md`, `package.json`/`pyproject.toml`, and top entrypoint symbols. |
| **`1.1_STANDARD_MAPPING`** | `krusch_fs_locate`, `krusch_git_search_symbols`, `read_file <path>:<start>-<end>` | Compare explicit config/linter rules against actual AST symbol & import conventions in `src/` or `server/`. |
| **`1.2_COMPLIANCE_MATRIX`** | `krusch_context_retrieve`, `krusch_context_nudge`, `krusch_git_search_symbols`, `read_file <path>:<start>-<end>` | Verify Letter (Pass A), Spirit (Pass B), and Project Purpose (Pass C) with verbatim `file:line` quotes. |
| **`1.3_CRITICAL_PATH`** | `hydrascope_traverse_context`, `brick_blast_radius`, `dependency_graph <entry_symbol>`, `krusch_git_file_symbols`, `read_file <path>:<start>-<end>` | Trace the primary transaction across multi-hop AST/env edges and 2-hop blast-radius cones, reading the full `[startLine-endLine]` of each hop. |
| **`1.4_BOUNDARY_AUDIT`** | `hydrascope_traverse_context`, `brick_blast_radius`, `dependency_graph <module_path>`, `krusch_git_file_symbols` | Inspect inbound/outbound imports, `READS_ENV` edges, `:GOVERNS` brick bindings, and 2-hop caller cones across module boundaries; verify shared utilities never leak app state. |
| **`1.5_ANTI_PATTERN`** | `krusch_git_semantic_search`, `search_symbols`, `read_file <path>:<start>-<end>` | If a search hit or grep snippet looks suspicious, ALWAYS read the full function `startLine-endLine` before flagging. |
| **`1.6_STRUCTURAL_STRESS_TEST`** | `krusch_git_file_symbols`, `dependency_graph <file_path>`, `krusch_fs_page_tree` | Use AST symbol count, inbound/outbound coupling, and section structure to identify files with $>3$ distinct responsibilities. |
| **`1.7_VERIFICATION_AUDIT`** | `krusch_fs_locate({"pattern": "*test*"})`, `krusch_git_file_symbols`, `run_shell_command` | Inspect actual test files and run read-only test discovery/execution (`npm test` / `pytest`) to verify critical path coverage. |
| **`1.8_RISK_MAP`** | `hydrascope_traverse_context`, `brick_blast_radius`, `krusch_git_semantic_search`, `dependency_graph`, `read_file <path>:<start>-<end>` | Trace concurrency, transaction handling, timeouts, `READS_ENV`/`SUPERSEDES` lineage, 2-hop blast radius, and trust boundaries across full function bodies. |
| **`1.9_ADVERSARIAL_REVIEW`** | `read_file <path>:<start>-<end>`, `dependency_graph <symbol>`, `hydrascope_traverse_context`, `brick_blast_radius` | Re-read exact `file:startLine-endLine` of top 3 findings and verify all multi-hop callers/2-hop blast-radius cones via `dependency_graph`, `hydrascope_traverse_context`, and `brick_blast_radius` to steel-man the status quo and eliminate false positives. |
| **`2_MASTER_BACKLOG`** | *(Synthesis from verified Phase 0–1.9 checkpoints)* | Include ONLY findings verified by complete function bodies and exact `file:line` citations. Drop any refuted or unverified claims. |

---

## 🛡️ Zero-False-Positive Determination Rules

1. **Never Diagnose From a Truncated Preview**: If an output states `[showing lines X-Y of N]` or `[symbol body continues to line Z]`, you MUST call `read_file <path>:<startLine>-<endLine>` or `krusch_git_file_symbols` before claiming code is missing, unused, or a stub.
2. **Verify Multi-Hop Call Sites & 2-Hop Cones Before Claiming Dead Code or Missing Validation**: Always run `dependency_graph <symbol>`, `hydrascope_traverse_context`, and `brick_blast_radius` to inspect how callers invoke a function and whether validation/sanitization happens at an upstream boundary.
3. **Ground Truth Overrides Prior `JEAN_INFLIGHT`**: Live source code shown in `Executed Investigation Outputs` or `Live Source Verification for Mentioned Symbols/Files` always overrides any hypothesis carried over from an earlier `JEAN_INFLIGHT` block.
