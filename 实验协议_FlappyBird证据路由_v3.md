# 实验协议：Flappy Bird 证据路由残差适配器（v3）

> 冻结日期：2026-12-02  
> 实验性质：v1/v2 之后的独立开发实验  
> 结论状态：尚未运行

## 1. 研究问题

v1 在 physics 版本上出现了目标校准的适应信号，但共享 actor 更新导致
baseline 能力遗忘；v2 冻结共享 actor MLP 后保住了 baseline，却使
decision 相对 random 的优势消失。v3 不再通过调节 epoch 或局部学习率
规避这一矛盾，而是检验：

> 保留原策略作为基线头，并以零初始化的残差适配器承载任务适应，
> 能否同时获得接近无损的原环境保留和决策目标校准收益？

v3 是算法机制的开发原型，不是确认性实验，也不替代有限状态主实验或真实数据
应用证据。

## 2. 独立种子

不复用 v1/v2 的任何基础或适应种子。

```text
base seeds      = 20278801-20278803
adaptation seeds = 20278901-20278903
```

第 i 个 adaptation seed 与同索引 base checkpoint 配对。

## 3. 游戏版本

使用固定依赖 `flappy-bird-gymnasium==0.4.0` 和项目中的受控版本：

```text
baseline: pipe_gap=100, gravity_scale=1.00, flap_scale=1.00
physics:  pipe_gap=90,  gravity_scale=1.10, flap_scale=0.95
```

physics 是可控的开源游戏变体，不是官方历史版本。

## 4. 方法

### fixed

从 base checkpoint 出发，在 physics 版本执行标准 PPO。全部策略和价值网络
参数均可更新。

### decision_residual

保留 base checkpoint 的 actor 特征、critic 和原 action head。新增一个残差头：

```text
r(feature) = Linear(d_model, 64) -> Tanh -> Linear(64, 2)
logits_task(feature) = logits_base(feature) + r(feature)
```

残差头最后一层零初始化，因此初始任务策略与原策略完全一致。训练期间冻结
actor 特征、critic 和原 action head，仅更新残差头。用当前 physics block 中
教师动作与当前策略动作不一致、且教师动作价值差不少于 `0.02` 的 snapshot 做
局部校准目标。

### random_residual

网络结构、PPO block、局部梯度步数、学习率、anchor、教师和标签规则都与
`decision_residual` 相同；唯一区别是随机选择与 decision 相同数量的 snapshot
作为局部校准目标。

## 5. 冻结参数

```text
base timesteps = 200000
adaptation blocks = 6
block steps = 2048
PPO epochs per block = 6
PPO learning rate = 0.0003
PPO entropy coefficient = 0.01
PPO clip range = 0.20
local gradient steps = 20
local learning rate = 0.0001
residual hidden width = 64
anchor coefficient = 1.0
label smoothing = 0.05
Q proxy horizon = 12
Q margin = 0.02
snapshot record interval = 16
max snapshots per block = 128
evaluation episodes = 30
```

此外冻结 `random_residual` 与 `decision_residual` 的 PPO 参数、局部梯度步数、
局部目标数、评价 episode 和评价随机种子。若目标池不足，使用有放回抽样补足
到同一目标数。

## 6. 指标

主要指标：

- physics 版本平均 score；
- adaptation seed 配对的 `decision_residual - random_residual`；
- adaptation seed 配对的 `decision_residual - fixed`；
- baseline 版本能力保留率：
  `post_adaptation_baseline_score / pre_adaptation_baseline_score`；
- 局部教师目标一致率；
- PPO block 数、局部梯度步数和局部目标数。

## 7. 冻结开发门槛

只有同时满足以下条件，才允许进入全新的 10-seed 独立确认：

1. `decision_residual` 相对 `random_residual` 的 physics 平均分提高至少
   `0.25`；
2. 至少 `2/3` 个 adaptation seed 的
   `decision_residual - random_residual` 为正；
3. `decision_residual` 相对 `fixed` 的 physics 平均分不低 `0`；
4. `decision_residual` 的 baseline 平均能力保留率不低于 `0.95`；
5. decision 与 random 的 PPO block 数、局部梯度步数和局部目标数完全一致；
6. 三个 seed 的局部教师目标一致率相对局部更新前均不下降。

## 8. 停止规则

若任一门槛失败：

- 不扩大确认；
- 不调整残差宽度、anchor 系数、局部步数、目标阈值或随机对照；
- 保留为稳定性与可塑性边界的开发结果；
- 不在论文中将其描述为算法级正向结论。

## 9. 解释边界

- 教师是 12 步启发式动作价值代理，不是无限期 \(Q^*\)；
- physics 是手工构造的受控版本变化，不是官方版本发布；
- score 评价只说明该开源游戏中的适应表现，不代表真实业务收益；
- 3 个种子足以做开发筛选，不足以做统计确认；
- v3 不改变既有有限状态、KuaiRand 或 PPO 非劣效结论。
