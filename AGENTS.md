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
python -m unittest -v test_decision_detector.py test_update_scheduler.py test_ppo_arena.py test_run_arena_experiments.py test_calibrate_ppo_budget.py test_analyze_formal_results.py test_analyze_critic_reset.py test_analyze_local_adaptation.py test_analyze_local_adaptation_v2.py test_analyze_state_trust.py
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

Two independent decision-localized adaptation studies are also complete.
`decision_local_weight` used a global-high trigger (seeds
`20276101-20276105`) and never updated `local_flip`. The independent v2 study
used state-level confirmed flips with the existing low-impact threshold
(seeds `20277101-20277105`) and did execute local updates, but did not
outperform a budget-matched random-state control. Preserve both as negative
development results; do not retune beta, KL weight, or target masks on these
seeds.

The evidence-driven state-wise trust-region experiment is complete on seeds
`20278101-20278105`. Bootstrap stress-level flip confidence now drives
state-wise KL budgets and a primal-dual PPO penalty. It improves local/global
final value relative to a random-confidence control by only about 0.32%/0.64%
and does not pass the frozen gate; trust-violation control also fails. Do not
retune KL spans, dual learning rate, or penalty coefficient. Keep this as a
compressed appendix boundary result rather than a main thesis contribution.

The independent Flappy Bird evidence-routing study is complete on base seeds
`20278801-20278803` and adaptation seeds `20278901-20278903`. A frozen original
action head plus a zero-initialized residual adapter preserved each base policy
exactly (baseline retention 1.000 for decision/random, versus 0.551 for fixed),
but decision residual adaptation did not outperform random (`-0.067` physics
score) and failed the frozen gate. The run also had unequal realized local
gradient budgets and the decision target calibration never changed action
accuracy from zero. Therefore preserve the retention result, but do not use
this run as clean evidence for or against decision targeting. Do not retune
the residual width, learning rate, local steps, anchor, or target threshold on
these seeds. See `FlappyBird证据路由开发报告_v3.md`.

Flappy v4 corrected the budget defect on fresh seeds
`20279201-20279203` / `20279301-20279303`. Decision residual exceeded random
residual by `+0.133` mean physics score with 2/3 positive seed directions and
exact equal budgets; local teacher agreement rose from about 0.807 to 0.901.
However the effect missed the frozen `+0.25` gate, one seed missed the final
teacher-accuracy threshold, and decision remained `0.653` below fixed. Preserve
this as directional mechanism evidence only, not a confirmed algorithm gain.
Do not retune v4 parameters or seeds.

Larger-environment probes also failed to provide a usable comparison:
BipedalWalker did not learn within 100k steps, LunarLander did not learn within
100k/200k, and a new 32-state known-truth arena either recovered too quickly or
had transition headroom without decision localization. Do not continue
parameter tuning on those pilots. The next algorithm study, if any, must use a
new mechanism and a fresh protocol rather than more environment or epoch
tuning. See `复杂环境可行性探测报告_v1.md`.

Flappy v5 tested an isolated full-capacity task-policy copy on fresh seeds
`20279601-20279603` / `20279701-20279703`. Baseline retention was exactly 1.0,
but 200-step local calibration of the full actor reduced task scores to 0.080
for decision and 0.153 for random, versus 1.140 for fixed. Teacher agreement
rose while long-horizon game performance collapsed. Preserve this as evidence
that high capacity and strong local fitting cannot be combined naively. Do not
tune v5 parameters on these seeds. See
`FlappyBird隔离任务策略开发报告_v5.md`.

Flappy v6 separated safe policy routing from low-rank local calibration on
fresh seeds `20279801-20279803` / `20279901-20279903`. Isolated and fixed used
the same task checkpoint, so their mean task score was exactly 0.667; isolated
retained baseline score at 1.000 versus 0.750 for fixed. A rank-4 residual
adapter avoided v5's catastrophic actor corruption, but decision-selected
targets scored below random (`-0.200`) and below fixed (`-0.180`), with only
1/3 positive seed directions. Preserve two findings: isolated task policy
provides zero-forgetting noninferior adaptation, while decision-target
priority is not confirmed. Do not retune rank, learning rate, steps, anchor,
or target count on v6 seeds. See `FlappyBird低秩证据适配开发报告_v6.md`.

Flappy v7 tested evidence-controlled policy routing on fresh seeds
`20280401-20280403` / `20280501-20280503` over a
baseline -> `strong_a` -> baseline stream. Oracle isolation scored 0.893 on
the final changed environment versus 0.400 for fixed, while retaining baseline
at 1.000. Evidence routing had zero pre-change task routes and at most one-block
entry/reversion delay, but scored only 0.407 and suffered routing churn in one
seed. Preserve the cross-version ability-retention result and the routing-delay
result. The frozen gate failed. Do not change the v7 threshold, block length,
or learning rate on the same seeds. Any next routing study must predefine
separate entry/exit thresholds and a minimum dwell time. See
`FlappyBird证据路由切换开发报告_v7.md`.

Flappy v8 added the preregistered hysteresis state machine on fresh seeds
`20280601-20280603` / `20280701-20280703`, with entry 0.025, exit 0.015 and
minimum dwell 2. All three seeds switched exactly at `[5, 9]`, with no
pre-change task route and one-block entry/reversion delay. Hysteresis achieved
mean target score 0.680 versus 0.447 for fixed and 0.380 for base-only, while
retaining baseline at 1.000. All frozen development checks passed. This is a
development result only. The immediate next step is a fresh 10-seed
confirmation with the same thresholds, dwell, PPO budget, evaluation protocol,
and all four method arms. Do not reuse v8 seeds for tuning.

The fresh 10-seed Flappy v8 confirmation is complete on
`20280801-20280810` / `20280901-20280910`. Hysteresis achieved mean target
score 0.958 versus 0.304 for fixed and 0.324 for base-only, with baseline
retention 1.000. The paired gain was +0.654 over fixed (95% CI
`[0.312, 0.996]`) and +0.634 over base-only. All 10 seeds switched exactly at
`[5, 9]`, with zero pre-change task routes, zero routing churn, and 10/10
positive directions versus base-only and fixed. All preregistered confirmation
checks passed. This is a supplementary game result: evidence uses controlled
current-version teacher rules, not unknown-change online detection or business
value. Stop tuning this mechanism and use the confirmation in thesis
integration while preserving that boundary. See
`FlappyBird滞回路由确认报告_v1.md`.
