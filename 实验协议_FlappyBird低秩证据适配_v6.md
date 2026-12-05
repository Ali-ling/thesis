# 实验协议：Flappy Bird 隔离策略与低秩证据适配（v6）

> 冻结日期：2026-12-02  
> 实验性质：v5 之后的独立开发实验  
> 结论状态：尚未运行

## 1. 研究问题

v5 表明完整 task-policy 副本可以精确保留 baseline，但对完整 actor 做短目标
校准会破坏 task 性能。v6 将两个问题拆开：

1. 不带局部校准的完整隔离 task policy，是否与 fixed PPO 的评价完全一致？
2. 在冻结 task policy 后，仅训练 rank-4 残差适配器，决策目标选择是否优于
   同等预算的随机目标选择？

## 2. 独立种子

```text
base seeds       = 20279801-20279803
adaptation seeds = 20279901-20279903
```

## 3. 环境

```text
baseline: pipe_gap=100, gravity=1.00, flap=1.00
strong_a: pipe_gap=85,  gravity=1.12, flap=0.95
```

## 4. 两阶段

### 阶段 A：训练共享 task policy

每个 adaptation seed 从对应 base checkpoint 出发，在 `strong_a` 上执行
标准 PPO：

```text
6 blocks x 2048 steps
PPO epochs = 6
```

产生一个共享 task checkpoint。

### 阶段 B：四种评价/校准

#### fixed

直接评价共享 task checkpoint，baseline 也用该 task checkpoint 评价，用于
测量普通持续 PPO 的遗忘。

#### isolated

直接评价共享 task checkpoint，但 baseline 环境使用冻结的 base checkpoint。
该分支不执行局部校准，用来验证“同任务策略、不同路由”的安全隔离是否
不损害适应成绩。

#### decision_lora

从共享 task checkpoint 克隆任务模型并冻结全部原参数。将 actor 的第一层
policy MLP 包装为：

```text
y = W x + b + B(Ax)
rank(A) <= 4
```

其中 `B` 零初始化，因此初始输出与原 task policy 完全一致。每轮从
`strong_a` rollout 中收集 snapshot，选择 32 个决策教师目标，执行 100 步
局部梯度；只更新 `A/B`。

#### random_lora

结构和预算与 decision_lora 完全相同，仅随机选择 32 个可判定教师目标。

## 5. 冻结参数

```text
base timesteps = 200000
task blocks = 6
task block steps = 2048
calibration rounds = 6
rollout steps per round = 2048
targets per round = 32
local gradient steps per round = 100
local learning rate = 0.0005
low-rank width = 4
task-anchor samples = 16
task-anchor coefficient = 1.0
teacher horizon = 12
teacher margin = 0.02
evaluation episodes = 50
```

decision/random 每个 seed 都必须执行：

```text
6 x 32 = 192 个局部目标
6 x 100 = 600 步适配器梯度
```

## 6. 冻结门槛

只有同时满足以下条件，才进入全新 10-seed 独立确认：

1. isolated 与 fixed 的 task mean score 完全一致，或差异绝对值不超过
   `0.01`；
2. isolated baseline retention 平均不低于 `0.99`；
3. decision baseline retention 平均不低于 `0.99`；
4. decision 相对 random 的 task 平均得分至少高 `0.10`；
5. 至少 `2/3` 个 decision-random 种子方向为正；
6. decision 相对 fixed 的 task 平均得分下降不超过 `0.10`；
7. decision 最终教师动作一致率平均不低于 `0.80`；
8. decision/random 的实际目标数和局部梯度步数完全一致。

## 7. 停止规则

若门槛失败：

- 不调 rank width、学习率、步数、anchor 或目标数；
- 不扩大确认；
- 将该阶段作为方法边界结果保留；
- 不再把“扩大模型容量”作为默认修复方式。

## 8. 解释边界

- fixed 与 isolated 共用同一 task checkpoint，因此其 task 性能相同是
  设计属性，真正比较的是 baseline 遗忘；
- low-rank 适配器是受控机制原型，不是完整生产系统；
- score 不代表业务收益；
- 三种子只用于开发筛选；
- 共享 task policy 的训练计算只计算一次，方法差异来自阶段 B。
