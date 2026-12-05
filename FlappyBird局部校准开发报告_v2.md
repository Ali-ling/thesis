# Flappy Bird 参数隔离局部校准开发报告（v2）

> 日期：2026-12-02  
> 性质：v1 之后的独立开发原型  
> 结论：冻结 actor MLP 改善了原环境保留，但 physics 局部适应优势消失

## 1. 方法

v2 使用全新基础种子 `20278601-20278603` 和适配种子
`20278701-20278703`。

v2 与 v1 的唯一机制差异是：

- 冻结 actor MLP；
- 只更新 action head；
- 不更新 critic；
- 其他 PPO、QoS、局部步数、学习率、anchor 和种子完全按协议保持。

## 2. 结果

| 方法 | physics 平均得分 | baseline 保留得分 |
|---|---:|---:|
| fixed | 1.067 | 1.333 |
| decision-local | 1.200 | 1.333 |
| random-local | 1.167 | 1.267 |

逐 seed decision-local - random-local：

```text
20278701: -0.2
20278702: +0.4
20278703: -0.1
```

pair mean = `+0.033`，95% t 区间约 `[-0.765, +0.832]`。

decision-local - fixed：

```text
20278701:  0.0
20278702: +0.6
20278703: -0.2
```

pair mean = `+0.133`，区间约 `[-0.901, +1.168]`。

## 3. 冻结门槛

```text
decision beats random by at least 0.5 points: false
decision not worse than fixed in mean: true
at least 2/3 positive seed directions: false
baseline retained score >= 1.0: true
equal local gradient budget: false
all checks passed: false
```

其中 local gradient budget 不一致，是因为 decision/random 的模型轨迹在局部
更新后发生分叉，随后部分 block 的候选目标数量不同。该问题本身也说明当前
局部校准还不能作为稳定、可预算控制的算法。

## 4. 解释

v1 的结果表明：

```text
physics: decision 1.133 > fixed 0.933 > random 0.567
baseline retention: decision 0.867 < 1.0
```

v2 通过冻结 actor MLP 将 baseline 保留恢复到 1.333，但也将
`decision - random` 的 physics 优势从 `+0.567` 降到 `+0.033`。

因此当前观察是：

1. Flappy Bird physics 版本存在实质性能 headroom；
2. 决策目标局部校准可以影响游戏表现；
3. 共享 actor 参数更新会产生灾难性遗忘；
4. 参数隔离可以防止遗忘，但同时消除了大部分适应收益；
5. 该矛盾没有通过现有局部校准设计解决。

## 5. 对“游戏够不够复杂”的回答

Flappy Bird 不是大型连续控制环境，但比 8 状态机制环境具有更多有效 headroom：

- 12 维结构化连续状态；
- 2 个离散动作；
- 管道位置和速度变化会显著改变动作价值；
- physics 版本使 baseline 策略平均得分从约 1.77 降到约 0.52；
- 固定 PPO 仍有恢复优化空间。

因此它足以暴露“目标选择 vs 灾难性遗忘”这一算法级矛盾，但不适合承担论文的
唯一算法证明。它作为补充准实验是合适的，作为主实验则仍受随机性、手动版本和
小样本评价限制。

## 6. 停止决定

v2 未通过，不扩大确认，不调局部学习率、Q horizon、margin、anchor 或冻结层。
两版游戏实验均不进入论文主方法。

## 7. 产物

```text
实验协议_FlappyBird局部校准_v1.md
实验协议_FlappyBird局部校准_v2.md
FlappyBird局部校准开发报告_v1.md
FlappyBird局部校准开发报告_v2.md
flappy_local_calibration_v3.py
analyze_flappy_local_adaptation.py
results/flappy_local_adapt_v1/summary.json
results/flappy_local_adapt_v2/summary.json
```
