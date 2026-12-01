# Flappy Bird 开源游戏补充准实验报告 v2

> 日期：2026-11-27  
> 性质：独立确认的补充准实验  
> 游戏环境：`flappy-bird-gymnasium==0.4.0`  
> 开发种子：`20273311–20273313`  
> 确认种子：`20273401–20273410`  
> 结论：检测模块得到较强的游戏内正向验证；联合调度器降低约 22.5%
> 的名义 PPO optimizer epoch pass，但未确认策略收益差异

## 1. 对 v1 五个问题的处理

| v1 问题 | v2 处理 | 是否解决 |
|---|---|---|
| 训练和统计功效不足 | 基线训练从 50k 提升到 200k；确认种子从 3 个增加到 10 个；设置能力门槛 | 是 |
| 版本变化不够决策相关 | 增加 gap92、physics、severe，并从实际游戏快照计算 12 步动作价值 | 是 |
| 调度器只改变 epoch | low 只减少 epoch；high 同时调整学习率、熵和 clip range | 是 |
| 检测器未接入游戏 | 加入快照动作价值、bootstrap、三级证据和 CUSUM | 是 |
| 游戏太简单 | 提高策略能力并按不同规则机制构造版本；不把游戏复杂性本身作为主要改进方向 | 部分解决 |

第五项没有通过换更复杂游戏解决。开发结果说明，直接增加游戏复杂度会降低
PPO 可学习性和统计功效。因此 v2 改为“先把简单游戏训练到有能力的基线，再增加
规则变化机制”，这比单纯换成更难的游戏更适合检验方法。

## 2. 固定环境与版本

```text
flappy-bird-gymnasium==0.4.0
gymnasium==0.29.1
pygame==2.5.2
stable-baselines3==2.7.0
```

状态为 12 维结构化信息，动作为“不扇翅/扇翅”。

| 版本 | 管缝 | 重力倍率 | 扇翅倍率 | 用途 |
|---|---:|---:|---:|---|
| baseline | 100 | 1.00 | 1.00 | 参考环境 |
| cosmetic | 100 | 1.00 | 1.00 | 纯外观变化 |
| gap92 | 92 | 1.00 | 1.00 | 弱局部分布变化 |
| physics | 90 | 1.10 | 0.95 | 可恢复的中等物理变化 |
| severe | 70 | 1.25 | 0.80 | 检测压力测试，不用于调度适应 |

## 3. 基线能力

确认种子每种训练 PPO 200,000 步，评价 30 episodes。

```text
mean score = 1.710
minimum seed mean score = 1.533
mean P(score >= 1) = 0.977
minimum P(score >= 1) = 0.900
```

能力门槛为 mean score ≥ 1、P(score ≥ 1) ≥ 0.60。10 个确认种子全部通过。
因此 v1 中“策略尚未学会游戏”的问题已明显改善。

## 4. 游戏引擎动作价值影响

从实际游戏快照出发，对两个动作分别模拟 12 步，后续采用固定启发式控制。
该量记为 $\widehat Q_h(s,a)$，不是无限期 $Q^*$。

在同一批 baseline 快照上比较当前版本与 baseline 的动作排序，得到状态占用
加权的短程动作价值翻转影响。

| 版本 | 平均影响 | 95% t 区间 | baseline 策略平均得分 |
|---|---:|---:|---:|
| baseline | 0.0000 | [0.0000, 0.0000] | 1.770 |
| cosmetic | 0.0000 | [0.0000, 0.0000] | 1.770 |
| gap92 | 0.0370 | [0.0273, 0.0467] | 1.557 |
| physics | 0.0411 | [0.0350, 0.0472] | 0.517 |
| severe | 0.0793 | [0.0632, 0.0954] | 0.000 |

结果支持：

1. 纯外观版本没有动作价值变化；
2. 弱局部管缝变化的平均影响约 3.7%；
3. 可恢复物理变化约 4.1%；
4. 严重规则变化约 7.9%；
5. 游戏内动作价值变化方向与 baseline 策略得分下降方向一致。

## 5. CUSUM 检测确认

冻结参数：

```text
delta0 = 0.01
delta1 = 0.04
allowance = 0.005
threshold = 0.02
snapshots per block <= 128
```

每次 PPO block 结束后，仅使用已经出现的游戏快照计算影响，再更新 CUSUM。

### 5.1 误报和检测

| 指标 | 结果 |
|---|---:|
| 变化前出现告警的种子比例 | 0/10 = 0% |
| gap92 检出率 | 4/10 = 40% |
| physics 检出率 | 10/10 = 100% |
| cosmetic 高影响告警 | 0 |
| physics 平均首次告警延迟 | 0.8 个 block |

物理规则变化得到完全检出，变化前没有告警。弱管缝变化只检出 40%，说明该变化
虽产生约 3.7% 的动作价值影响，但经常低于冻结的高影响阈值。该结果不能通过
事后降低阈值改善，否则会破坏确认性。

## 6. 固定与证据驱动联合调度

baseline checkpoint 后执行 18 个 2,048 步 block：

```text
4 blocks baseline
2 blocks cosmetic
2 blocks baseline
3 blocks gap92
2 blocks baseline
5 blocks physics
```

- fixed：每 block 6 epochs，学习率 `3e-4`，熵 `0.01`，clip `0.20`。
- adaptive：low 为 3 epochs；uncertain 为 6 epochs；high 为 9 epochs，
  同时学习率 `4e-4`、熵 `0.015`、clip `0.22`。

### 6.1 最终得分

```text
fixed mean score = 1.2167
adaptive mean score = 1.1833
paired difference = -0.0333
95% t interval = [-0.4587, 0.3920]
```

区间跨过 0，不能认为 adaptive 更好或更差。单个 seed 的方向存在波动，其中
adaptive 在 7/10 个种子上不低于 fixed，但少数种子下降较大。

### 6.2 名义 PPO 优化预算

这里的“预算”定义为每个 2,048 步 rollout block 的 PPO epoch 数之和：

$$
B=\sum_{b=1}^{18}K_b,
$$

其中 $K_b\in\{3,6,9\}$ 是该 block 实际使用的 epoch 数。整个适配序列共有
18 个 block。每轮 batch size 为 256，因此每个 epoch 包含
$2048/256=8$ 个 minibatch 更新。

```text
fixed epoch passes = 108
adaptive epoch passes = 83.7
mean reduction = 22.5%
```

计算为：

$$
\frac{83.7-108}{108}=-22.5\%.
$$

各确认种子的 adaptive 值为 81、84 或 87 个 epoch pass，而 fixed 恒为 108，
因此逐种子下降范围为 19.4%–25.0%。

证据驱动调度在确认阶段减少约 22.5% 的 rollout optimizer epoch pass，但未
观察到最终得分的显著差异。由于未预先规定得分的非劣效界，不能把置信区间跨 0
解释为正式“非劣效”通过，只能写为“未发现显著差异”。

该数字不是 wall-clock、环境交互次数或总训练计算量。适配阶段的环境步数固定
为 $18\times2048=36,864$；监测快照、动作价值模拟、bootstrap 和 PPO 前向传播
仍会产生成本。本实验没有把监测开销计入这 22.5%，因此不得表述为总运行时间
或生产训练成本下降 22.5%。

## 7. 五个原因的处理结论

### 7.1 策略太简单

训练预算提高到 200k 后，所有确认种子达到能力门槛。MLP 对 12 维状态已经足够，
问题不在网络深度，而在 v1 训练不足。

### 7.2 游戏太简单

没有更换更复杂游戏，而是保留可控游戏并增加局部、组合物理和严重规则变化。
策略在 severe 版本上通常完全失效，说明规则变化足以改变游戏决策结构。
但外部有效性仍受 12 维状态和 2 个动作限制。

### 7.3 调度动作太单一

调度器已从只控制 epoch 扩展为 epoch、学习率、熵和裁剪范围联合调整。
确认结果显示计算下降，但没有显著策略收益。因此调度器仍有价值边界。

### 7.4 检测器没有接入

检测器已直接使用游戏快照和动作价值代理，并接入 bootstrap、三级证据和 CUSUM。
物理变化检出 10/10，变化前误报 0/10。弱局部变化仅检出 4/10。

### 7.5 统计功效不足

从 3 个开发种子扩展到 10 个独立确认种子，并完成 paired fixed/adaptive 分析。
动作价值影响现在具有较窄区间，且呈现版本顺序方向。

## 8. 当前可以写的正向结论

1. 200k PPO 基线在 10 个确认种子上全部达到能力门槛。
2. 纯外观版本的动作价值影响为 0，且没有高影响告警。
3. 从局部到严重规则变化，动作价值影响平均为 3.7%、4.1% 和 7.9%。
4. 变化前 CUSUM 误报为 0；物理规则变化检出率为 100%。
5. 联合证据调度减少约 22.5% 的优化 epoch pass，且没有确认到显著得分差异。

## 9. 仍不能写的结论

- 动作价值代理等于无限期 $Q^*$；
- 弱局部变化已可靠检出；
- 调度器显著提高游戏得分；
- 调度器通过正式非劣效检验；
- 游戏实验替代有限状态主实验；
- 结果可直接外推到连续控制或真实平台。

## 10. 产物

```text
flappy_game_v2.py
实验协议_FlappyBird补充准实验_v2.md
results/flappy_game_v2_confirm/version_impacts.csv
results/flappy_game_v2_confirm/adaptation_pairs.csv
results/flappy_game_v2_confirm/confirm_summary.json
results/flappy_game_v2_confirm/confirm_summary.png
```

模型和 checkpoint：

```text
.external/flappy_v2_confirm_models/
.external/flappy_v2_confirm_adapt/
```
