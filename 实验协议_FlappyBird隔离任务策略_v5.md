# 实验协议：Flappy Bird 隔离任务策略与证据校准（v5）

> 冻结日期：2026-12-02  
> 实验性质：v4 之后的独立开发实验  
> 结论状态：尚未运行

## 1. 研究问题

v4 表明：

- 冻结原策略头并只训练 64 宽残差头，可以精确保留 baseline；
- decision 目标选择相对 random 有 `+0.133` 的正向信号；
- 但残差头容量不足，task 得分显著低于完整 fixed PPO。

v5 检验：

> 若把 task 适应交给完整的 task-policy 副本，同时继续用决策证据选择
> 局部校准状态，能否同时达到 fixed PPO 的适应能力和零 baseline 遗忘？

该方法是双策略安全更新，不是只调整 PPO epoch。

## 2. 独立种子

```text
base seeds       = 20279601-20279603
adaptation seeds = 20279701-20279703
```

不复用 v1-v4 基础或适应种子。

## 3. 环境

继续使用可控开源游戏变体 `strong_a`：

```text
flappy-bird-gymnasium == 0.4.0
baseline: pipe_gap=100, gravity=1.00, flap=1.00
strong_a: pipe_gap=85,  gravity=1.12, flap=0.95
```

## 4. 方法

### fixed

从 base checkpoint 复制一个标准 PPO 模型并在 `strong_a` 上训练全部参数。

### decision_isolated

同时保留两个模型：

- `baseline_policy`：base checkpoint 的完整冻结副本；
- `task_policy`：从同一 base checkpoint 复制的完整可训练策略。

task policy 与 fixed 使用相同的 PPO 数据量、网络和优化参数。每个 block
完成后，从 32 个决策教师目标中执行固定 200 步 actor 校准：

- 优先选择教师动作与当前 task policy 不一致的状态；
- 同一类别按教师动作价值差排序；
- 可判定目标不足时，有放回重采样补足 32 个；
- 校准包含 actor MLP 与 action head；
- 在 16 个 baseline snapshot 上对冻结 baseline policy 做输出 KL anchor；
- critic 保持 PPO 训练后的状态，不重置。

评价时，baseline 环境使用冻结 `baseline_policy`；变化环境使用
`task_policy`。

### random_isolated

结构与 decision_isolated 相同。每 block 也从可判定状态池选择 32 个目标，
执行 200 步相同校准；唯一区别是状态随机选择。

## 5. 冻结参数

```text
base timesteps = 200000
adaptation blocks = 6
block steps = 2048
PPO epochs per block = 6
PPO learning rate = 0.0003
PPO entropy coefficient = 0.01
PPO clip range = 0.20
local targets per block = 32
local gradient steps per block = 200
local learning rate = 0.0001
anchor coefficient = 1.0
label smoothing = 0.05
teacher horizon = 12
teacher margin = 0.02
evaluation episodes = 50
```

## 6. 指标

- `strong_a` task mean score；
- baseline mean score retention；
- decision 与 random 的配对 task score 差；
- decision 与 fixed 的配对 task score 差；
- 局部教师动作一致率；
- 两方法的实际目标数、局部梯度步数和 PPO block 数。

## 7. 冻结开发门槛

只有同时满足以下条件，才进入全新 10-seed 独立确认：

1. decision baseline retention 平均不低于 `0.99`；
2. decision 相对 fixed 的 task 平均得分下降不超过 `0.05`；
3. decision 相对 random 的 task 平均得分至少高 `0.10`；
4. 至少 `2/3` 个 decision-random 种子方向为正；
5. decision 最终教师动作一致率平均不低于 `0.80`；
6. decision/random 都是每 seed `6 x 32 = 192` 个目标、
   `6 x 200 = 1200` 步局部梯度。

## 8. 停止规则

若门槛失败：

- 不重新调局部学习率、anchor、目标数或环境强度；
- 不扩大确认；
- 保留为独立开发边界；
- 不再把“增加游戏复杂度”作为默认解决方案。

## 9. 解释边界

- task policy 复制带来额外模型存储；
- PPO 和局部校准计算预算必须分别报告；
- score 只代表受控开源游戏变体；
- 这是开发实验，不是确认性结论或真实业务收益；
- baseline 精确保留是路由隔离的设计属性，仍需报告 task 适应代价。
