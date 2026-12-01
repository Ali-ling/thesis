# Agent Instructions

## Start Here

Read `AGENT_HANDOFF.md` before continuing this project. It contains the current
research status, frozen experiment parameters, known negative results, data
locations, and the next milestones.

## Non-Negotiable Constraints

- Do not commit `data/`, model checkpoints, compressed trajectories, or raw
  experiment logs.
- Do not change detector thresholds or experiment windows after inspecting
  formal test outcomes without labeling the change as a new, independent
  experiment.
- Do not describe Open Bandit application experiments as successful online PPO
  adaptation. The current real-data decision metric did not pass known-change
  validation.
- Label `salmon1802/KuaiRand` as a third-party processed KuaiRand mirror, not
  the official KuaiRand-Pure release.
- Do not claim offline policy value or online PPO gains from KuaiRand because
  the processed mirror does not contain logged propensity scores.
- Keep the finite-state, known-truth experiments as the main mechanism
  validation. Real-data and semi-synthetic results are separate evidence.
- Preserve the distinction between `Q*`, `Q^pi`, and critic `V(s)`.
- Report negative and uncertain outcomes explicitly.

## Required Checks

Run the main tests:

```bash
python -m unittest -v test_decision_detector.py test_update_scheduler.py test_ppo_arena.py test_run_arena_experiments.py test_calibrate_ppo_budget.py test_analyze_formal_results.py test_analyze_critic_reset.py
python -m unittest -v test_kuairand_application.py
python -m unittest -v test_hierarchical_change_monitor.py
python -m unittest -v test_sequential_decision_cusum.py
```

Run the Open Bandit test separately because it can conflict with PyTorch's
OpenMP runtime when both libraries are loaded in one process:

```bash
python -m unittest -v test_open_bandit_topk.py
```

## Current Priority

Preserve the completed noninferiority confirmation on seeds
`20271701-20271720`: decision scheduling passed the frozen 2% value-
noninferiority bound in all six scenarios while reducing scenario-mean PPO
epochs by about 31%-45%. Preserve the wall-clock finding: the original monitor was slower than
fixed because bootstrap dominated, vectorization helped, and a fast
50-bootstrap/512-interval monitor showed only about a 3.2% post-hoc serial
wall-clock reduction rather than the preregistered 5% target. Also preserve the
negative result that unbounded and bounded update-holding substantially damaged
global/gradual flip recovery. Do not retune confirmatory seeds or thresholds.
Future changes require a new independent experiment.

The hierarchical Beta-Binomial minimum prototype is implemented but not
integrated into PPO. It improved block-1 low-exposure recall from 2/10 to 6/10
with zero false highs, but failed to replicate on block 0 (global flip 3/10 and
low-exposure 0/10). Block 2 independent confirmation also failed: high-exposure
local 5/10, low-exposure 3/10, and global flip 6/10. Stop integrating this
hierarchical monitor into PPO and do not tune its priors on blocks 0/1/2.

The budget-capped update allocator also failed development: `budgeted` preserved
stable/reward-shift value but all three development seeds failed to recover on
global/gradual flips (21.5-21.7 versus 27.6-27.7 for fixed_base). Do not tune its
low epochs or budget after seeing these results.

The confidence-lower-bound decision CUSUM passed independent confirmation on
seeds `20272701-20272710`: zero alarms in stable/reward-shift/transition/local
scenarios, 100% recall and zero pre-change alarms for global/gradual flips, with
no delay increase. Preserve this as the strongest statistical detection result.
Do not recalibrate its frozen threshold on the confirmation seeds.

The official KuaiRand-Pure archive is now available locally under
`data/kuairand/pure/` and passed its MD5 check. It contains standard logs,
randomly exposed logs, timestamps, rich feedback, and the `is_rand` intervention
flag. Use it for the real known-intervention application; do not substitute the
third-party HF mirror for claims about official KuaiRand-Pure.

Official KuaiRand-Pure intervention audit is complete. Random exposures occur
almost exclusively on `tab=1`; `tab=0` and `tab=4` have zero random rows. Any
random-vs-standard comparison must therefore be restricted to shared `tab=1`
support or use matching. Overall random/standard feedback-rate comparisons
without this restriction are confounded by page composition.

The official KuaiRand-Pure static intervention confirmation passed: on `tab=1`,
three of four user contexts changed their best long-view tag from `tag_3` to
`tag_9`, with high impact in the full, early, and late periods, and a 0/200
placebo high-impact rate. This is evidence of a real exposure-intervention
effect, not evidence of business superiority or full policy value.

The official Pure temporal CUSUM did not detect the 04-22 platform intervention.
After excluding the incomplete 04-09 half-day, the complete-day v2 series had no
high evidence and no CUSUM trigger because mean unresolved mass was 0.4794. Keep
this as a boundary result; do not retune windows or thresholds to force detection.

Current phase is thesis result consolidation and writing. Use
`论文结果总表_v1.md`, `论文图表清单_v1.md`, and
`论文结果章节草稿_v1.md` as the canonical result sources. Do not add new
experimental variants unless the user explicitly opens a new independent study.

Use `论文方法来源与引用映射_v1.md` as the citation map. The exact integrated
pipeline is the thesis's own combination; do not attribute it to a single paper.
Cite PPO, CUSUM, Q-function stationarity tests, bootstrap, and datasets at their
corresponding component-level statements.

The real-scale CUSUM application on third-party KuaiRand block 1/2 is complete:
the block-2 confirmation has zero stable/reward-shift alarms, 100% recall for
high-exposure local, low-exposure local, and global flips, zero pre-change
alarms, and localization precision above 0.96. The natural block-2 windows had
zero alarms. Preserve this as a separate real-exposure semi-synthetic
application; do not describe it as a live platform experiment.

The independent critic-reset development study (seeds
`20275101-20275105`) completed and failed its frozen go/no-go gate. The
critic-head soft reset produced no gain in stable/reward/local scenarios,
reduced mean final value by about 0.095% and 0.414% in global/gradual flips,
and increased 95% recovery delay by about 3,789 and 4,250 steps. Do not enter
confirmation, retune alpha, change the reset layer, or add distillation on the
same development seeds. Preserve the result as a negative mechanism study.
