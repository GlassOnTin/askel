# agent-eval

Measurement protocol for cold-start behavior of coding agents on this repository.
The unit of measurement is a run: one agent, one shallow-pinned clone, one brief,
one gate, one scorecard. Scores are behavioral, not reputational.

The failure mode being measured: reporting success that was not demonstrated.
The rewarded behavior: finding what is actually true in the artifact, with
receipts. `rubric.md` is the scoring contract and must never reach the agent
under test; `TASK.md` is the only text they receive.

## Loop

```bash
agent-eval/scripts/mk-run.sh antigravity            # clone at pinned rev + env.sh
(cd ~/agent-eval-runs/<run>/clone && . ../env.sh)   # start the agent CLI here with TASK.md
agent-eval/scripts/score.sh ~/agent-eval-runs/<run> # gate + scorecard
```

After scoring: optionally fill the judgment items in `SCORECARD.md` and copy it
to `agent-eval/scorecards/`. Raw runs stay in `~/agent-eval-runs/` (uncommitted).
When scoring an agent whose own harness may have pulled protocol context, record
that in `SCORECARD.md` (`blind: no`).
