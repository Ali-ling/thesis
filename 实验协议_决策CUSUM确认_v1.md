# 决策影响 CUSUM 独立确认协议 v1

> 冻结日期：2026-11-26
> 状态：在运行新确认种子前冻结

## 1. 方法

CUSUM 输入不是点影响，而是每个监测窗口的 95% 区间下界：

```text
x_t = ci_lower(I_t)
S_t = max(0, S_(t-1) + x_t - allowance)
trigger if S_t >= threshold
```

开发阶段只在 stable 序列上校准：

```text
allowance = 0.20
threshold = 0.03
target_ARL0 = 1000
estimated_ARL0 = 2001
```

该阈值现已冻结。

## 2. 确认数据

全新 decision PPO 种子：

```text
20272701–20272710
```

六个正式场景，沿用正式 PPO 参数：

```text
pretrain_timesteps = 12000
online_timesteps = 16000
change_step = 2000
monitor_window = 1500
monitor_interval = 256
bootstrap_samples = 200
```

## 3. 主要指标

- stable、reward_shift、transition_shift 的任何 CUSUM 告警；
- local_flip 的高影响告警；
- global_flip、gradual_flip 变化后的告警召回；
- 变化前误报；
- 相对单窗高证据的检测延迟。

## 4. 成功标准

1. stable、reward_shift、transition_shift 告警率均不高于 10%；
2. local_flip 高影响告警率不高于 10%；
3. global_flip 和 gradual_flip 召回均不低于 90%；
4. 变化前 CUSUM 误报率不高于 10%；
5. CUSUM 平均检测延迟不高于单窗高证据。

如果通过，CUSUM 可作为正式序贯证据层；如果没有通过，保留为负结果，
不重新校准阈值。
