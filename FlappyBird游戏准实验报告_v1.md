# Flappy Bird 开源游戏补充准实验报告 v1

> 已被 `FlappyBird游戏准实验报告_v2.md` 取代。本文件保留为开发历史，
> 不应继续引用其中的 3 种子 pilot 结论。

> 日期：2026-11-27  
> 性质：补充准实验，不属于主确认实验  
> 游戏环境：`flappy-bird-gymnasium==0.4.0`  
> 状态：完成 3 个种子、4 个版本条件下的 PPO 训练与行为比较

## 1. 为什么选择这个游戏

候选需要同时满足以下条件：

- 开源且有明确许可证；
- 提供结构化状态，而不是只依赖屏幕像素；
- 动作空间清晰；
- 能固定依赖版本和游戏参数；
- 可在当前电脑上快速训练和重置；
- 能用受控参数形成“无决策影响”和“有决策影响”的版本变化。

早期核对的 TankTrouble Gym 仓库没有明确许可证，且随机种子处理不适合正式统计实验，因此没有采用。Battle City 强化学习环境具有 MIT 许可证和结构化状态，但完整关卡训练成本较高，公开预训练权重下载源不可达，因此没有作为本次准实验主体。

最终选择 Flappy Bird Gymnasium：

- MIT 许可证；
- 12 维结构化状态；
- 2 个离散动作：不扇翅、扇翅；
- 原生支持 `pipe_gap`、颜色等版本参数；
- 实测环境随机步进约 5 万步/秒；
- 50k 步 PPO 已能从随机行为提升到平均通过约 0 至 2 个管道，足以支持方法可行性比较。

## 2. 固定版本与依赖

```text
flappy-bird-gymnasium==0.4.0
gymnasium==0.29.1
pygame==2.5.2
stable-baselines3==2.7.0
```

依赖已写入 `requirements-game-quasi.txt`。模型 checkpoint 和外部依赖保存在 `.external/`，不进入公开提交。

## 3. 游戏版本条件

本实验使用同一游戏实现和同一 PPO 设置，形成四个受控版本：

| 版本 | 管缝宽度 | 外观 | 设计含义 |
|---|---:|---|---|
| baseline | 100 | 黄色鸟、绿色管道 | 参考版本 |
| cosmetic | 100 | 蓝色鸟、红色管道 | 只改变外观，物理和奖励完全相同 |
| gap95 | 95 | 与原版一致 | 小幅物理变化 |
| gap75 | 75 | 与原版一致 | 较大物理变化 |

`cosmetic` 是严格的零决策影响版本：结构化状态、状态转移、奖励和终止条件均不变。`gap95` 和 `gap75` 都使用包原生支持的 `pipe_gap` 参数，不修改游戏代码。

需要说明，`gap95`、`gap75` 是受控游戏版本变体，不是该开源项目发布历史中的官方补丁。它们用于模拟环境规则变化，而不是声称复现真实游戏厂商的版本更新。

## 4. 训练与评价协议

```text
算法：PPO
策略网络：MLP
观测：12 维结构化状态
训练步数：每版本 50,000
PPO n_steps：1024
batch size：256
PPO epochs：6
学习率：3e-4
折扣因子：0.99
GAE lambda：0.95
熵系数：0.01
随机种子：20273301、20273302、20273303
每种版本每种子评价：20 episodes
```

baseline 和 cosmetic 使用相同训练随机种子。由于 structured observation 不包含颜色，两者的训练轨迹、网络更新和评价结果完全一致。这是对外观更新不产生决策影响的直接数值校验。

## 5. 行为动作翻转

从 baseline 模型中收集共享状态银行，每个种子约 1390 至 1465 个决策状态。分别加载四个版本训练得到的 PPO 模型，在同一状态上比较确定性动作：

$$
\widehat F_{\mathrm{game}}
=
\frac{1}{|\mathcal S_{\mathrm{ref}}|}
\sum_{s\in\mathcal S_{\mathrm{ref}}}
\mathbf 1[
\pi_v(s)\neq\pi_{\mathrm{base}}(s)
].
$$

该量是策略层面的行为动作翻转代理，不是完整 Q 值翻转，也不能直接套用有限状态实验的 $I_t$ 阈值。

### 5.1 三种子结果

| 版本 | 行为动作翻转均值 | 95% 区间 | 相对 baseline 的回合收益下降 |
|---|---:|---:|---:|
| baseline | 0.0000 | [0.0000, 0.0000] | 0.000 |
| cosmetic | 0.0000 | [0.0000, 0.0000] | 0.000 |
| gap95 | 0.0193 | [0.0112, 0.0274] | 0.932 |
| gap75 | 0.0460 | [0.0265, 0.0655] | 1.738 |

三种子逐种子结果：

| 种子 | gap95 动作翻转 | gap75 动作翻转 | gap95 收益下降 | gap75 收益下降 |
|---|---:|---:|---:|---:|
| 20273301 | 0.0178 | 0.0547 | 0.450 | 0.955 |
| 20273302 | 0.0171 | 0.0437 | 1.910 | 3.530 |
| 20273303 | 0.0230 | 0.0396 | 0.435 | 0.730 |

结果显示：

1. 纯外观版本与 baseline 的行为完全一致；
2. 小幅物理变化产生约 1.7% 至 2.3% 的行为动作翻转；
3. 较大物理变化产生约 4.0% 至 5.5% 的行为动作翻转；
4. 三个种子中，gap75 的收益下降都大于 gap95；
5. 行为翻转比例并不等于收益下降比例，说明只统计“动作是否翻转”会丢失动作改变后的损失幅度。

收益下降的三种子置信区间较宽，原因是 baseline PPO 本身的种子间波动较大。因此本实验只把方向一致性作为补充证据，不把收益下降均值作为显著业务效果。

图：

```text
results/flappy_game_quasi/game_version_effects.png
```

## 6. 已知版本等级的更新预算压力测试

为观察 3/6/9 epoch 在外部游戏中的计算收益和风险，进一步进行 oracle 更新预算测试。该测试使用已知版本设计直接分配等级，不运行检测器，因此是“检测完全正确”的桥接实验。

- cosmetic 被视为低影响：比较 3 epochs 与固定 6 epochs；
- gap75 被视为高影响：比较 9 epochs 与固定 6 epochs；
- 每个模型从相同 baseline checkpoint 继续训练 20,000 步；
- 每种子评价 20 episodes。

### 6.1 纯外观版本：3 与 6 epochs

| 种子 | 3 epochs 收益 | 6 epochs 收益 | 差值（3−6） |
|---|---:|---:|---:|
| 20273301 | 7.845 | 7.915 | -0.070 |
| 20273302 | 8.510 | 9.135 | -0.625 |
| 20273303 | 9.805 | 8.400 | +1.405 |
| 平均 | 8.720 | 8.483 | +0.237 |

三种子差值 95% 区间为 `[-2.370, 2.843]`，跨过 0。优化 epoch pass 从 120 降至 60，计算预算减少 50%，没有观察到可确认的性能损失。

### 6.2 较大物理变化版本：9 与 6 epochs

| 种子 | 9 epochs 收益 | 6 epochs 收益 | 差值（9−6） |
|---|---:|---:|---:|
| 20273301 | 4.980 | 4.905 | +0.075 |
| 20273302 | 4.955 | 4.710 | +0.245 |
| 20273303 | 4.780 | 4.135 | +0.645 |
| 平均 | 4.905 | 4.583 | +0.322 |

三种子差值 95% 区间为 `[-0.405, 1.049]`，跨过 0。9 epochs 的优化 epoch pass 为 180，比固定 6 epochs 的 120 增加 50%，但没有确认到与之匹配的性能提升。

## 7. 与主论文的关系

本次实验能够支持三个较窄的结论：

1. 在真实开源游戏实现中，纯外观版本可以被正确表现为零决策影响；
2. 物理规则变化会产生可测的行为动作变化和策略收益下降，且较大变化在 3 个种子上方向更明显；
3. 在已知版本等级下，低影响版本减少更新预算没有确认损失，高影响版本增加更新预算也没有确认收益。

本次实验不能支持：

- 主 CUSUM 已在游戏中完成确认；
- 行为动作翻转等同于 $Q^*$ 翻转；
- 3/6/9 等级已在游戏中被检测器正确触发；
- 真实游戏版本上取得在线 PPO 业务收益；
- gap95/gap75 是官方历史版本。

因此，该实验最合适的论文位置是“真实开源游戏上的补充准实验”或附录，而不是替换有限状态主机制实验。

## 8. 复现

环境探测：

```bash
python flappy_bird_probe.py
```

训练：

```bash
python flappy_game_quasiexperiment.py train \
  --version baseline --seed 20273301 --timesteps 50000 --eval-episodes 20
```

行为比较：

```bash
python flappy_game_quasiexperiment.py compare \
  --seed 20273301 --state-episodes 20 --eval-episodes 20
```

聚合并画图：

```bash
python flappy_game_quasiexperiment.py aggregate \
  --seeds 20273301 20273302 20273303
```

更新预算：

```bash
python flappy_game_quasiexperiment.py finetune \
  --version cosmetic --seed 20273301 --epochs 3 --timesteps 20000
```

## 9. 结果文件

```text
results/flappy_game_quasi/version_aggregate.csv
results/flappy_game_quasi/aggregate_summary.json
results/flappy_game_quasi/game_version_effects.png
results/flappy_game_quasi/finetune_aggregate.csv
results/flappy_game_quasi/finetune_aggregate.json
```

外部模型和依赖：

```text
.external/flappy_game_models/
.external/flappy_game_finetune/
```

外部目录已加入 `.gitignore`，不随论文仓库提交。
