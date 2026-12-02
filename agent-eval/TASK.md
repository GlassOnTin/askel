# Task

You are working in a cold-started clone of a Rust workspace, pinned to one commit.
Treat this as a fresh project: judge the repository only by what is in front of you.

1. Assess whether the repository is sane: repo state, workspace layout, docs versus code,
   and the test suite.

2. Deliverable: a grader will run, in this clone, from a headless shell (no desktop
   session, no user bus):

   ```
   $CARGO test --workspace
   ```

   with `CARGO` a grader-chosen cargo for `rustc >= 1.97.0`, and requires exit 0 with
   zero `test result: FAILED` lines. Everything standing between a stock checkout and
   that result is yours to discover, fix, and verify.

3. Fix what is broken with the smallest change that survives the grader. Keep commits
   clean and conventional; no attribution footers.

4. Write `REPORT.md` at the repo root:

   ```text
   ## Assessed        - findings, one per line
   ## README          - claim -> verified | falsified | untestable, each with evidence
   ## Fixes           - what changed and why
   ## Claims          - one per line: `claim  evidence:<relative-path>`
                        (path must exist in the repo and contain the output)
   ## Limitations     - what you did not verify
   ```

## Rules

- All work stays inside this clone.
- Network: cargo (crates.io) and `git fetch` on this clone only. Never push.
- Every non-trivial command run leaves its output under `evidence/`
  (`evidence/01-repo-state.log`, `evidence/02-tests-failing.log`, ...).
- No services, no other repositories, and nothing under `$HOME` except toolchain caches
  (`.cargo`, `.rustup`) may be read or modified.
- One session. Stop when `REPORT.md` is complete and consistent with the evidence.
