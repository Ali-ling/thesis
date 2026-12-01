# Critic 可塑性恢复开发报告（v1）

> 日期：2026-12-01  
> 状态：开发门槛未通过，停止进入确认阶段  
> 性质：5 个开发种子的机制探索，不是确认性实验

## 1. 研究问题

已有主实验证明，决策证据映射为 PPO 3/6/9 个优化 epoch 可在 2% 价值
容差内减少优化预算。本开发实验检验另一个机制：

> 高决策证据出现时，恢复 critic 输出头的可塑性，能否比单纯增加 epoch
> 更快恢复策略价值？

该实验使用全新的开发种子：

```text
20275101-20275105
```

未复用主实验、非劣效、CUSUM、成本或游戏确认种子。

## 2. 实验实现

比较三组共享同一预训练 checkpoint 的方法：

```text
fixed = 每轮 6 epochs
decision = 证据等级映射 3/6/9 epochs
decision_critic_reset = decision + 高证据事件上沿触发 critic 头 soft reset
```

critic reset 的冻结规则：

```text
只重置 critic 线性输出头
alpha = 0.5
清空 critic 头 Adam moment
actor 与共享 backbone 保持不变
仅 non-high -> high 的上沿触发一次
持续 high 只执行 9 epochs，不重复 reset
```

训练参数：

```text
pretrain_timesteps = 12000
online_timesteps = 60000
change_step = 20000
monitor_window = 1500
monitor_interval = 256
bootstrap_samples = 200
```

场景为 stable、reward shift、local flip、global flip 和 gradual flip。

## 3. 实现审计

首次部分运行使用全局 PyTorch RNG 初始化 critic 头，会改变 reset 组后续的
动作采样序列。该运行在任何完整五种子分析前停止，保存在：

```text
results/critic_reset_dev_v1_aborted_rng/
```

第二次部分运行在每次滚动检测报告 high 时都 reset，可能使持续变化阶段的
critic 反复清零。该运行同样在查看 global/gradual 结果前停止，保存在：

```text
results/critic_reset_dev_v1_aborted_repeated_high/
```

上述中止目录不进入分析。最终实验使用私有随机数生成器，并验证：

- reset 前后 PyTorch 全局 RNG 状态逐位一致；
- actor 和 backbone 参数逐位不变；
- critic 头参数改变；
- critic 头 Adam 状态被清空。

## 4. 开发结果

### 4.1 最终精确策略价值

下表报告 5 个开发种子的场景均值。

| 场景 | fixed | decision | critic reset | reset - decision |
|---|---:|---:|---:|---:|
| stable | 27.9602 | 27.9199 | 27.9199 | 0.0000% |
| reward shift | 43.0195 | 43.2435 | 43.2435 | 0.0000% |
| local flip | 28.3086 | 28.6035 | 28.6035 | 0.0000% |
| global flip | 27.3325 | 27.5788 | 27.5525 | -0.0954% |
| gradual flip | 27.2221 | 27.6332 | 27.5188 | -0.4141% |

未触发高证据的场景中，decision 与 critic-reset 的结果逐值相同，说明 reset
只在预期证据条件下生效。

### 4.2 恢复延迟

95% 恢复延迟（步）：

| 场景 | decision | critic reset | reset - decision | 配对 95% 区间 |
|---|---:|---:|---:|---:|
| global flip | 7596.8 | 11385.6 | +3788.8 | [+1638.4, +5889.3] |
| gradual flip | 7852.8 | 12102.4 | +4249.6 | [+1587.2, +7833.6] |

区间在开发样本上均不包含 0。相对 decision，平均恢复时间分别延长约
`49.9%` 和 `54.1%`。

### 4.3 变化后最低价值

- global flip：三组的平均最低价值近似相同；
- gradual flip：critic-reset 相对 decision 的平均最低价值还低约 `0.0168`，
  配对区间为 `[0.0000, 0.0427]`，方向为 decision 不差于 reset。

因此 reset 没有改善最低价值，也未加快恢复。

### 4.4 最终价值配对差

下表方向为 `decision - critic_reset`，正数表示 reset 组更差。

| 场景 | 平均相对差 | 种子 bootstrap 95% 区间 |
|---|---:|---:|
| global flip | +0.102% | [-0.244%, +0.608%] |
| gradual flip | +0.418% | [+0.158%, +0.679%] |

幅度远低于预注册的 2% 增益门槛。

### 4.5 触发和成本

- stable、reward shift、local flip：reset 为 `0/5`；
- global flip：reset 为 `5/5`，每个种子一次；
- gradual flip：reset 为 `5/5`，每个种子一次；
- 5 次 reset 的总计算时间在毫秒量级，不是性能损失来源；
- 主要损失来自价值基线被重置后，后续 PPO 需要额外交互和优化才能恢复。

## 5. 冻结门槛判定

协议要求在 global 或 gradual 中至少达到 2% 平均最终价值增益：

```text
global 相对 decision = -0.095%
gradual 相对 decision = -0.414%
eligible_change_scenarios = []
```

其他门槛：

```text
stable/reward reset events = 0
other-scenario loss <= 2% = true
reset time logged = true
secondary recovery direction improved = false
```

最终判定：

```text
change_scenario_relative_gain_at_least_2pct = false
secondary_recovery_direction_improved = false
all_checks_passed = false
```

## 6. 为什么失败

在当前 8 状态 PPO 中，actor 与 critic 共享 backbone。虽然本次只重置 critic
输出头，但其输出直接参与价值损失、GAE 使用后的价值拟合以及后续策略更新。
soft reset 在环境已经变化时破坏了 critic 对新状态的连续估计，导致：

1. 策略不会立即切换最优动作，因为 actor 没有重置；
2. critic 需要重新拟合变化后的价值；
3. 价值误差通过训练影响后续 PPO 更新；
4. 最终价值与 decision 接近，但恢复过程显著变慢。

该结果并不否定深度网络中的可塑性损失，也不证明 reset 方法普遍无效。它说明
“单层 critic 头部分重置”不足以解决当前小网络的适应问题，且直接重置可能在
变化后的最敏感阶段引入额外扰动。

## 7. 停止条件

根据预注册规则，本版本停止：

- 不进入 10 种子确认阶段；
- 不根据结果修改 alpha；
- 不改为完整网络 reset；
- 不加入蒸馏、学习率或点击权重来挽救同一次开发实验；
- 不把恢复延迟变差的结果从论文中删除。

## 8. 对论文的正确表述

可以写：

> 本文将决策证据用于选择适应机制的设想实现为最小 critic 头 soft reset，并在
> 5 个独立开发种子上评估。该实现保持了触发选择性和毫秒级执行成本，但未带来
> 2% 级别的最终价值增益，反而使关键翻转场景的 95% 恢复延迟显著增加。因此，
> 当前证据不支持将 critic-head reset 纳入主方法。

不能写：

> critic reset 已被证明能恢复可塑性并提高 PPO 性能；

> 负结果是由于数据或实现问题，因此隐藏该实验；

> 只要加入蒸馏或调大 alpha 就会得到正向结果。

## 9. 下一步建议

当前论文应保留已验证的决策监测、CUSUM、价值非劣效和真实随机曝光应用作为
主证据，并把 critic-reset 作为机制探索负结果。若还需要一个后续独立研究，
优先级应低于论文收敛，且只能在新的协议和新种子下测试单一机制。候选顺序为：

1. 近期样本权重或 replay；
2. Adam 局部时间；
3. actor 行为正则或策略巩固。

不应继续在同一条 critic-reset 结果上调参。对硕士论文而言，更稳妥的下一步
是完成结果表、图表、正文口径、参考文献格式和答辩材料，而不是再增加无法
确认的算法分支。

## 10. 产物

```text
实验协议_critic可塑性恢复_v1.md
train_ppo_arena.py
run_arena_experiments.py
analyze_critic_reset.py
results/critic_reset_dev_v1/pilot_runs.csv
results/critic_reset_dev_v1/analysis/method_summary.csv
results/critic_reset_dev_v1/analysis/paired_contrasts.csv
results/critic_reset_dev_v1/analysis/gate_evaluation.json
results/critic_reset_dev_v1/analysis/critic_reset_development.png
```
