# Verify a pull request locally

Run `npm run pr-review -- --repo OWNER/REPO --pr NUMBER --dry-run --force` to review the current revision without posting a GitHub review or commit status. The command uses the GitHub account configured for Jean and the configured local reviewers. Use `--force` to recheck an already recorded revision. Omit it to respect the review cache.

Jean scans the entire supplied diff for static policy violations before asking a model to review code. When GitHub rejects the raw `.diff` request with `HTTP 406` (`>20,000` lines), Jean falls back to paginated `/pulls/{n}/files` patches, runs protected-path and private-manifest checks across every listed file (including patchless entries), and withholds automatic approval (`COMMENT`) whenever GitHub omits file patches. Closed or merged pull requests encountered mid-sweep are skipped without posting commit statuses unless `--force` is set. The model receives up to eight windows of 28,000 characters each. Set `JEAN_PR_MAX_WINDOWS` between 1 and 32 to adjust that budget. Each additional window can add a model call. The planner prioritizes build scripts, manifests and CI workflows. The report distinguishes files seen in part from files reviewed in full. For unusually large PRs, raise the limit for a single dry run and check the list of skipped sections.

Jean retries a timed-out, empty or length-limited model response once. The retry doubles the output budget from 6,144 to 12,288 tokens and uses the same model and evidence. It repeats only the affected call. After two such failures the review stays incomplete unless another finding independently requires changes.

The full diff also supplies candidate findings for simple added curl-to-shell pipelines in shell scripts and GitHub workflows. These go through the same source and referee checks even if they fall outside the primary review budget. A pattern match alone cannot block the PR.

For up to six potential blockers per run, Jean checks that the cited addition matches the PR head and asks a second reviewer to look for guards, callers, and counterexamples. It follows relative imports with explicit file extensions where possible. A model finding must have a concrete trigger, an exact quote and a confirmed failure path to block a PR. This check cannot prove runtime behavior.

- **Changes requested** means a static policy failed or a reviewer confirmed a defect with matching evidence.
- **Comment** means no blocker was verified, but coverage was partial or advice remains unverified. Jean withholds automatic approval.
- **Incomplete** means source retrieval or verification could not finish. Jean reports an error and withholds approval. Use the retry option in the review summary.

## Resume an incomplete review

When the primary review finishes but verification runs out of time or checks, Jean saves progress in its local SQLite cache. Run `npm run pr-review -- --repo OWNER/REPO --pr NUMBER --resume --dry-run` to preview the next batch. Omit `--dry-run` to publish the result and save progress. The default is six outstanding checks. For a single resumed PR, use `--resume-checks 11` to attempt up to eleven checks in one review. The range is 1 to 24. This option leaves the initial review budget and evidence requirements unchanged. System-1 allows up to 270 seconds per finding for four sequential questions. A dry run leaves the saved checkpoint unchanged.

Jean checks the PR head, base, diff, title, description, repository rules and model settings before posting. It repeats static checks, reuses the primary findings and completed decisions, and fetches source for outstanding checks. Earlier advisories remain visible. An incomplete review still withholds approval. The daemon skips recorded revisions, so only an explicit resume continues them.

Use `--force` for a fresh review if the checkpoint is missing or stale, if a primary window failed, or if the review predates checkpoint support. A fresh review can replace a checkpoint. The cache keeps one checkpoint per PR and clears it when the review finishes. Treat the database as private because findings may include excerpts from the repository.

## Before enabling the reviewer

Run `node --test tests/pr-reviewer.test.js` from the repository root. The tests use simulated GitHub responses and model verdicts. They check that caller validation can refute a warning, a missing coordinate can still block, and a push during review invalidates the old result.

Use a dry run on a known pull request to check the actual model pair. Compare the reported coverage, advisory findings, and confirmed blockers against the code at the reviewed commit. The checks depend on model output and the available source context. A partial review cannot rule out bugs elsewhere in the diff.

## Persistent PR memory and fix dossier

Set `JEAN_PR_MEMORY=1` to persist confirmed blockers, enclosing symbols, 2-hop related files, and generated fix hints in the local `pr_findings` and `pr_lessons` SQLite tables.

- Set `JEAN_PR_PROJECT_MAP="owner/repo=project-name"` to mirror active blockers into that repository's `krusch-context-mcp` store on `CHANGES_REQUESTED`, automatically invalidating them when a subsequent commit resolves the finding or when the PR closes.
- Recurring confirmed patterns and repeated referee-verified guards across at least `JEAN_PR_LESSON_THRESHOLD` (default `2`) distinct PRs are promoted to durable `lesson` entries in `krusch-context-mcp`.
- Run `npm run pr-review -- --dossier --repo OWNER/REPO --pr NUMBER` (add `--all` to include resolved/superseded items) to inspect the stored fix dossier offline with zero network calls.

## Inline GitHub suggested changes

Set `JEAN_PR_SUGGESTIONS=1` (with optional `JEAN_PR_MAX_SUGGESTIONS=3`, clamped `1..6`) to generate minimal single-hunk fix suggestions for confirmed `CRITICAL` or `WARNING` blockers.

- Suggestions are strictly bounded to at most 15 lines within a single diff hunk, exclude static-only guards and `JEAN_PR_PROTECTED_PATHS`, and reject any secret or private-network text before posting.
- Verified suggestions attach as native GitHub ```` ```suggestion ```` inline review comments in `POST /pulls/{n}/reviews`. If GitHub returns `HTTP 422` on inline comment placement, the reviewer drops inline comments and retries the review body so the verdict and commit status still publish.

## On-demand sandboxed local fixer (`npm run pr-fix`)

Run `npm run pr-fix -- --repo OWNER/REPO --pr NUMBER --workdir /abs/path/to/checkout` (or configure `JEAN_PR_REPO_PATHS="owner/repo=/abs/path"`) to generate verified local fixes for open findings stored in the PR dossier.

- Jean creates an isolated detached `git worktree` at the reviewed PR head SHA so your main working tree stays untouched, and runs builds/tests in a credential-stripped subprocess environment.
- Edits are restricted to the finding's file, its 2-hop `relatedFiles`, or a test file in the same scope, excluding `.git/`, `.env*`, `.github/workflows/`, and `JEAN_PR_PROTECTED_PATHS`.
- Verification commands are discovered deterministically from `node --check`, package-level `check`/`typecheck`/`test` scripts, or `--verify-script <scriptName>`. Failed checks roll back automatically before retrying.
- Verified changes are written strictly locally to `data/staged-fixes/<repo>-pr<N>-<sha7>.patch` (and `.json` receipt) and recorded in `pr_findings`; inspect the patch and apply it locally with `git apply <patch>` when ready.

## Calibration, false-positive feedback, and local training export

Set `JEAN_PR_TELEMETRY=1` (and optionally `JEAN_SYMWAL_STORE_DIR=/path/to/symwal`) to capture review trajectories, System-1 confidence probabilities, human feedback, and verified fixer retries:

- **Explicit feedback**: Trusted repo collaborators (`OWNER`, `MEMBER`, `COLLABORATOR`) can comment `@jean fp: <reason>` or `@jean tp` on a PR, or react with `👎` / `👍` on an inline finding. Marked false positives invalidate active `krusch-context-mcp` blockers and record `human_fp_guard` lessons + SymWAL `pr_false_positive` guardrails injected into future reviews.
- **System-1 blocking cutoffs**: By default, `vllm-d3` only blocks (`CHANGES_REQUESTED`) when `confirmed >= 0.85`, `failure >= 0.75`, and `guards < 0.45` (configurable via `JEAN_PR_SYSTEMONE_MIN_CONFIRMED`, `JEAN_PR_SYSTEMONE_MIN_FAILURE`, and `JEAN_PR_SYSTEMONE_MAX_GUARDS`). Borderline candidates (such as `0.65–0.84` confirmed) downgrade cleanly to non-blocking `ADVISORY` notes and log as `primary_uncertain` for threshold tuning.
- **Merge ground truth**: When a reviewed PR merges, Jean checks whether flagged lines merged unchanged (`false_positive`) or were modified/removed (`true_positive`).
- **Offline commands & daily export**:
  - `npm run pr-review -- --calibration [--repo OWNER/REPO]` prints precision by `vllm-d3` confidence bucket, borderline System-1 `primary_uncertain` boundary telemetry (`outcome: 'uncertain'`, excluded from SFT/DPO export unless labeled), and exportable counts.
  - `npm run pr-review -- --export-training [--repo OWNER/REPO]` writes scrubbed, strictly local ChatML SFT (`data/distillation/pr_review_sft_local.jsonl`) and DPO (`data/distillation/pr_review_dpo_local.jsonl`) datasets (also invoked daily via `runDailyPrTrainingExport` in `scripts/optimize_jean_daily.js`).
  - `npm run pr-review -- --harvest-feedback --repo OWNER/REPO --pr NUMBER` polls comments, reactions, and merge status on demand for a single PR.
- **QLoRA/DPO training loop**: `scripts/train_qwen3_30b_qlora_g4.py` and `scripts/train_gemma4_31b_qlora_g4.py` automatically pin/include non-empty local PR splits when present via `--pr-review-dataset` / `--pr-review-dpo-dataset` (and `--pr-review-oversample` / `--pr-review-dpo-oversample`, default `2x`). Colab runner bundles (`run_qwen3_30b_qlora_g4.sh`, `run_gemma4_31b_qlora_g4.sh`) keep `INCLUDE_LOCAL_PR_DATASETS=0` by default and require explicit `INCLUDE_LOCAL_PR_DATASETS=1` to include them, while `scripts/build_public_sft_release.js` strictly blocks `pr_review_*` and `*_local.jsonl` files from public artifacts.
