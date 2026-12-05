# 实验协议：Flappy Bird 决策目标局部校准（v1）

> 冻结日期：2026-12-02  
> 性质：开源游戏上的算法级可行性原型  
> 基础环境：`flappy-bird-gymnasium==0.4.0`

## 1. 为什么使用 Flappy Bird

当前 8 状态环境的 fixed PPO 已较快恢复，难以区分不同更新机制。Flappy Bird
具有 12 维结构化状态、连续物理量、随机管道和明显版本敏感度。已有准实验显示：

```text
baseline 策略平均得分 = 1.770
physics 版本平均得分 = 0.517
固定 PPO 适配后平均得分 = 1.217
```

因此 physics 版本仍存在明显性能空间，适合检验局部 actor 校准能否改善适应。
该实验只提供外部算法合理性，不替代有限状态机制验证，也不代表官方游戏版本。

## 2. 新开发种子

重新训练 3 个基础模型：

```text
base seeds = 20278401-20278403
adaptation seeds = 20278501-20278503
```

每个 adaptation seed 与同索引 base checkpoint 配对。未参与该实验的旧确认
checkpoint 不进入本实验。

## 3. 方法

从同一 baseline checkpoint 开始，在 physics 版本继续训练 6 个 block，每个
block 2048 步、6 个 PPO epoch。

### fixed

仅执行标准 PPO。

### decision_local

标准 PPO 后执行固定 20 步局部 actor 校准：

- 从当前 physics block 的实际游戏快照中选择 QoS 代理动作与当前策略动作
  不同的状态；
- QoS 代理为已有 12 步短程动作价值；
- 排序边际至少 0.02；
- 交叉熵目标为 QoS 代理的 argmax 动作；
- 在 baseline snapshots 上对初始策略加入 KL anchor；
- 只更新 actor MLP 和 action head，不修改 critic。

### random_local

与 decision_local 使用相同 PPO block、相同局部梯度步数、相同 KL anchor；
但从当前 physics 与 baseline 快照中随机选择相同数量状态，而不是使用决策
目标筛选。QoS 标签、学习率和网络更新范围完全一致。

## 4. 冻结参数

```text
base timesteps = 200000
adaptation blocks = 6
block steps = 2048
PPO epochs per block = 6
local gradient steps = 20
local learning rate = 0.0001
anchor coefficient = 1.0
label smoothing = 0.05
Q proxy horizon = 12
Q margin = 0.02
max snapshots per block = 128
evaluation episodes = 10
```

正式运行前，基础模型每个 seed 训练 200000 步，并使用 5 个评价回合检查
`P(score>=1)>=0.60`；不重新训练已失败的基础模型。

## 5. 评价

主要指标：

- physics 版本最终平均 score；
- decision_local 与 random_local 的配对差；
- decision_local 与 fixed 的配对差；
- baseline 版本最终 score，检查灾难性遗忘；
- QoS 目标动作一致率；
- baseline anchor KL。

开发门槛：

1. decision_local 相对 random_local 的 physics 平均 score 至少提高 0.5；
2. decision_local 相对 fixed 的 physics 平均 score 不低于 0；
3. 三个 seed 中至少两个方向为正；
4. baseline score 不低于 1.0；
5. decision_local 与 random_local 使用相同局部更新预算。

门槛通过后才考虑扩大种子和独立确认；未通过则停止，不调整局部学习率、步数、
Q horizon 或 margin。

## 6. 解释边界

- QoS 是 12 步短程代理，不是无限期 \(Q^*\)；
- Flappy Bird 只是补充准实验；
- 结果不能直接外推到其他游戏或真实业务；
- 该实验不改变论文主机制验证和真实数据结论。
