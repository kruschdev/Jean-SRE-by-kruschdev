# Verify a pull request locally

Run `npm run pr-review -- --repo OWNER/REPO --pr NUMBER --dry-run --force` to review the current revision without posting a GitHub review or commit status. The command uses the GitHub account configured for Jean and the configured local reviewers. Use `--force` to recheck an already recorded revision. Omit it to respect the review cache.

Jean scans the entire supplied diff for static policy violations before asking a model to review code. The model receives up to four windows of 28,000 characters each. Set `JEAN_PR_MAX_WINDOWS` between 1 and 32 to adjust that budget. Each additional window can add a model call. The report lists files with skipped sections.

For up to six potential blockers, Jean checks that the cited addition matches the PR head and asks a second reviewer to look for guards, callers, and counterexamples. It follows relative imports with explicit file extensions where possible. A model finding must have a concrete trigger, an exact quote and a confirmed failure path to block a PR. This check cannot prove runtime behavior.

- **Changes requested** means a static policy failed or a reviewer confirmed a defect with matching evidence.
- **Comment** means no blocker was verified, but coverage was partial or advice remains unverified. Jean withholds automatic approval.
- **Incomplete** means source retrieval or verification could not finish. Jean reports an error and withholds approval. Check the cause before retrying with `--force`.

## Before enabling the reviewer

Run `node --test tests/pr-reviewer.test.js` from the repository root. The tests use simulated GitHub responses and model verdicts. They check that caller validation can refute a warning, a missing coordinate can still block, and a push during review invalidates the old result.

Use a dry run on a known pull request to check the actual model pair. Compare the reported coverage, advisory findings, and confirmed blockers against the code at the reviewed commit. The checks depend on model output and the available source context. A partial review cannot rule out bugs elsewhere in the diff.
