# Flappy Bird 决策目标局部校准开发报告（v1）

> 日期：2026-12-02  
> 性质：3 个新基础模型的开发原型  
> 结论：目标局部校准在 physics 版本出现正向但噪声较大的得分信号，
> baseline 保留能力未通过安全门槛

## 1. 方法

从 3 个全新的 200,000 步 PPO baseline checkpoint 出发，在 physics 版本继续
训练 6 个 2,048 步 block。比较：

- `fixed`：标准 PPO；
- `decision_local`：用 12 步动作价值选择 QoS 目标动作与当前策略不同的
  physics 快照，仅做 20 步 actor 局部交叉熵校准，并对 baseline 快照使用
  初始策略 KL anchor；
- `random_local`：使用相同 PPO 预算、局部梯度步数、QoS 标签和 KL anchor，
  但随机选择相同数量的快照。

基础种子：`20278401-20278403`  
适配种子：`20278501-20278503`

## 2. 结果

| 方法 | physics 平均得分 | baseline 保留得分 |
|---|---:|---:|
| fixed | 0.933 | 1.233 |
| decision-local | 1.133 | 0.867 |
| random-local | 0.567 | 1.100 |

逐 seed decision-local - random-local：

```text
20278501:  0.0
20278502: +0.2
20278503: +1.5
```

pair mean = `+0.567`，95% t 区间约 `[-1.457, +2.590]`。

decision-local - fixed：

```text
20278501: -0.2
20278502: -0.1
20278503: +0.9
```

pair mean = `+0.200`，95% t 区间约 `[-1.311, +1.711]`。

## 3. 冻结门槛

```text
decision beats random by at least 0.5 points: true
decision not worse than fixed in mean: true
at least 2/3 positive seed directions: true
baseline retained score >= 1.0: false
equal local gradient budget: true
all checks passed: false
```

因此本版本停止，不进入确认，不调整局部学习率、局部步数、Q horizon、
margin 或 anchor 系数。

## 4. 解释

与 8 状态环境相比，physics 版本提供了更明显的性能 headroom。decision-local
在 physics 上的平均得分高于随机局部校准，也高于 fixed，但 3 个种子的方差很大，
且出现明显灾难性遗忘。

这说明：

1. 决策相关快照选择确实可能比随机局部更新更有效；
2. 仅依赖输出层 KL anchor 不能保护共享 actor MLP；
3. 局部校准当前不能作为稳定主方法，必须先解决 baseline 能力保留。

## 5. 下一步

不修改 v1 后重算。若继续，另建独立 v2：

- 冻结 actor MLP，只允许 action head 更新；
- 保留相同局部学习率和步数；
- 使用全新基础和适配种子；
- 同时评价 physics 得分和 baseline 保留。

## 6. 产物

```text
实验协议_FlappyBird局部校准_v1.md
flappy_local_calibration_v3.py
analyze_flappy_local_adaptation.py
results/flappy_local_adapt_v1/seed_summary.csv
results/flappy_local_adapt_v1/summary.json
results/flappy_local_adapt_v1/flappy_local_adaptation_v1.png
```
