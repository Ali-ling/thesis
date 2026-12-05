# 实验协议：Flappy Bird 参数隔离局部校准（v2）

> 冻结日期：2026-12-02  
> 实验性质：v1 之后的独立开发原型  
> v1 结果不并入 v2

## 1. v1 结果与问题

v1 在 physics 版本上的平均得分：

```text
fixed          = 0.933
decision_local = 1.133
random_local   = 0.567
```

decision-local 相对 random 的平均差为 `+0.567`，相对 fixed 为 `+0.200`，
但 baseline 保留得分只有 `0.867`，低于冻结门槛 1.0。v1 因此失败。

问题来源是局部校准更新了 actor MLP 和 action head，虽然 KL anchor 作用在
baseline states 上，但仍不足以保护原能力。

## 2. v2 假设

> 冻结 actor MLP、只更新动作输出头，可以在保留 physics 决策校准收益的
> 同时避免 baseline 能力灾难性遗忘。

## 3. 新种子

重新训练基础 PPO：

```text
base seeds = 20278601-20278603
adaptation seeds = 20278701-20278703
```

不复用 v1 的基础或适配种子。

## 4. 方法

比较：

```text
fixed
decision_local
random_local
```

三种方法均执行 6 个 physics PPO block，每 block 2048 步、6 个 PPO epoch。

`decision_local` 与 `random_local` 的局部校准预算仍为：

```text
local gradient steps = 20
local learning rate = 0.0001
Q proxy horizon = 12
Q margin = 0.02
anchor coefficient = 1.0
label smoothing = 0.05
```

v2 唯一改变是：

- 冻结 `mlp_extractor.policy_net`；
- 只允许 `action_net` 参数更新；
- critic 不更新。

decision/random 的目标快照选择、QoS 动作、anchor 样本和梯度步数保持一致。

## 5. 开发门槛

与 v1 相同：

1. decision-local 相对 random-local 的 physics 平均得分至少高 0.5；
2. decision-local 相对 fixed 的均值不低于 0；
3. 至少 2/3 个 seed 的 decision-random 方向为正；
4. baseline 平均得分不低于 1.0；
5. decision/random 使用相同局部梯度预算。

不通过时停止，不调整学习率、局部步数、anchor、Q horizon 或 margin。

## 6. 解释边界

即使 v2 通过，也只能说明 output-head-only 校准在该开源游戏和 physics 版本上
有开发阶段收益。确认阶段需要 10 个全新基础模型。不能据此声称真实平台收益。
