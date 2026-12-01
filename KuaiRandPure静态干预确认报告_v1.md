# 官方 KuaiRand-Pure 随机曝光静态干预确认报告 v1

> 日期：2026-11-27  
> 数据：官方 KuaiRand-Pure  
> 干预：`is_rand=1` 随机曝光 vs `is_rand=0` 标准推荐  
> 结论：全期、早期、晚期均为高影响，placebo 误报为 0

## 1. 共同支持约束

随机曝光几乎只出现在 `tab=1`，因此只使用：

```text
tab=1
高活跃、全活跃、中活跃、UNKNOWN 四个用户上下文
```

时间范围：

```text
2022-04-22 至 2022-05-08
```

动作空间来自干预前日志的 10 个主要视频 tag。

## 2. 冻结模型

```text
context_prior_strength = 50
window_prior_strength = 50
posterior_samples = 1000
ranking_margin = 0.005
min_switch_effect = 0.01
delta0 = 0.03
delta1 = 0.15
max_unresolved_mass = 0.20
```

主奖励为 `long_view`。

## 3. 全干预期结果

```text
impact = 0.9305
95% interval = [0.9305, 0.9305]
evidence = high
changed contexts = 3 / 4
unresolved mass = 0
```

| 上下文 | 标准曝光 | 随机曝光 | 标准 Top-1 | 随机 Top-1 | 标准长播率 | 随机长播率 |
|---|---:|---:|---|---|---:|---:|
| high_active | 45,987 | 233,649 | tag_3 | tag_9 | 38.53% | 9.40% |
| full_active | 146,300 | 828,337 | tag_3 | tag_9 | 32.90% | 8.16% |
| middle_active | 22,607 | 81,830 | tag_9 | tag_9 | 41.30% | 9.32% |
| UNKNOWN | 8,619 | 34,209 | tag_3 | tag_9 | 39.53% | 9.80% |

三个发生变化的高、全、UNKNOWN 活跃度上下文均从 `tag_3` 切换到 `tag_9`。

## 4. 时间重复

| 期间 | impact | 95% interval | evidence | 变化上下文 |
|---|---:|---:|---|---:|
| 04-22 至 04-30 | 0.9769 | [0.9769, 0.9769] | high | 3 / 4 |
| 05-01 至 05-08 | 0.9213 | [0.9213, 0.9213] | high | 3 / 4 |

早期和晚期均判为高影响，且发生变化的上下文方向一致：

```text
tag_3 → tag_9
```

具体哪一个上下文未变化会在 early/late 间切换，说明中等活跃度上下文的排序
边际较不稳定，但总体方向可重复。

## 5. Placebo 校验

把同期标准与随机曝光合并，对每个上下文动作做 200 次 binomial 对半拆分：

```text
placebo high-impact rate = 0 / 200 = 0
```

因此当前高影响不是由简单的样本随机波动造成。

## 6. 成功标准

| 标准 | 结果 |
|---|---:|
| 全干预期高影响 | 通过 |
| placebo 高影响率 ≤5% | 0%，通过 |
| 至少 3 个上下文变化 | 3/4，通过 |
| early 与 late 均高影响 | 通过 |
| 主要变化方向一致 | tag_3→tag_9，通过 |

## 7. 正确解释

可以写：

> 官方 KuaiRand-Pure 中，真实随机曝光干预在 tab=1 的共同用户上下文中导致
> 三个上下文的最优长播视频 tag 从 tag_3 转向 tag_9；该决策变化在全期、早期
> 和晚期均得到高影响证据，安慰剂误报为 0。

不能写：

- 随机曝光的条件是用户偏好；
- tag_9 在业务上优于 tag_3；
- 该结果证明标准推荐策略获得了更高收益；
- 该数据提供了每条标准推荐的完整 propensity。

这里的结论是：随机曝光机制改变了被曝光内容与可观测长播率的联合结构，监测器
能识别并定位这种干预效应。

## 8. 产物

- `实验协议_KuaiRandPure静态干预确认_v1.md`
- `analyze_kuairand_pure_intervention_effect.py`
- `results/kuairand_pure_intervention_effect/summary.json`
- `results/kuairand_pure_intervention_effect/full_contexts.csv`
- `results/kuairand_pure_intervention_effect/early_contexts.csv`
- `results/kuairand_pure_intervention_effect/late_contexts.csv`
