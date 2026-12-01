# 官方 KuaiRand-Pure 静态干预确认协议 v1

> 冻结日期：2026-11-27  
> 数据：官方 KuaiRand-Pure  
> 目标：检验随机曝光 vs 标准推荐是否改变 tab=1 下的最优长播动作

## 1. 主比较

只使用共同支持页面：

```text
tab = 1
四个 user_active_degree 上下文
```

比较：

```text
reference = is_rand 0 standard recommendation
recent    = is_rand 1 random exposure
```

时间范围：

```text
2022-04-22 至 2022-05-08
```

主奖励：

```text
long_view
```

动作：开发阶段从干预前标准日志选择的 10 个视频 tag + other。

## 2. 冻结模型

使用现有分层 Beta-Binomial 监测器：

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

## 3. Placebo 误报

把同期标准与随机曝光计数合并后，对每个上下文动作做 binomial 随机对半拆分：

```text
pseudo_reference ~ Binomial(total, 0.5)
pseudo_recent = total - pseudo_reference
```

成功数也按相同方式拆分。重复 200 次，高影响比例作为 placebo 误报率。

要求：

```text
placebo high-impact rate <= 5%
```

## 4. 时间重复

把干预后数据分成：

```text
early: 04-22 至 04-30
late:  05-01 至 05-08
```

两段分别重复主比较。只有两段都得到高影响，且主要变化上下文/动作方向一致，
才认为真实干预效应具有时间稳定性。

## 5. 主要指标

- occupancy-weighted decision impact；
- 95% posterior credible interval；
- high/uncertain/low；
- 发生变化的具体上下文；
- 每个上下文的参考和随机曝光 Top-1 tag；
- 长播和点击条件率差异；
- placebo 高影响率；
- 早/晚干预期一致性。

## 6. 成功标准

1. 全干预期高影响；
2. placebo 高影响率不高于 5%；
3. 至少三个 tab=1 上下文的 Top-1 动作发生变化；
4. early 与 late 都判为高影响；
5. 主要变化 tag 方向一致；
6. 不将结果解释为标准策略收益。

如果失败，报告随机曝光只改变页面/动作分布而未稳定改变上下文最优动作。
