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
