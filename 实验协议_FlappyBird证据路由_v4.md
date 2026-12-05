# 实验协议：Flappy Bird 固定预算证据残差适配（v4）

> 冻结日期：2026-12-02  
> 实验性质：v3 之后的独立开发实验  
> 结论状态：尚未运行

## 1. 目的

v3 的双头隔离成功保住了原环境能力，但实现中 decision/random 的实际局部
预算不一致，且决策目标一致率始终为 0。因此 v3 不能检验决策目标校准是否
有效。v4 在完全独立的数据和种子上重新检验：

> 在参数隔离安全的前提下，把固定局部更新预算优先分配给决策相关状态，
> 是否比把同样预算分配给随机状态获得更高的变化后环境回报？

v4 不是通过调节 PPO epoch 获得结果，而是改变状态定位、参数隔离和局部
教师拟合机制。

## 2. 环境版本选择

环境选择只使用 v3 基础模型作校准，不比较 v4 方法结果。

| 版本 | 决策翻转 | 未适应得分 |
|---|---:|---:|
| physics | 0.0349 | 0.46 |
| strong_a | 0.0640 | 0.36 |
| strong_b | 0.0872 | 0.00 |
| severe | 0.0814 | 0.00 |

v4 冻结使用 `strong_a`：

```text
pipe_gap = 85
gravity_scale = 1.12
flap_scale = 0.95
```

与 `physics` 相比，它提供更密集的决策变化；与 `strong_b/severe` 相比，
它仍有可学习的非零得分空间。

## 3. 独立种子

不复用 v1/v2/v3 的任何基础或适应种子：

```text
base seeds       = 20279201-20279203
adaptation seeds = 20279301-20279303
```

第 i 个 adaptation seed 与同索引 base checkpoint 配对。

## 4. 方法

### fixed

从 base checkpoint 出发，在 `strong_a` 上执行标准 PPO，全部参数可更新。

### decision_residual

保留冻结的 actor 特征、critic 和原 action head，新增零初始化残差头：

```text
r(feature) = Linear(d_model, 64) -> Tanh -> Linear(64, 2)
logits_task = logits_base + r(feature)
```

每个 block 的局部校准集固定为 32 个教师目标：

- 先计算 snapshot 在当前版本中的 12 步教师动作和动作价值差；
- 只保留 `|Q(a=0)-Q(a=1)| >= 0.02` 的可判定 snapshot；
- 优先选择教师动作与当前策略动作不一致的状态；
- 在同一类别内按教师动作价值差从大到小排序；
- 若可判定目标不足 32 个，则有放回重采样补足。

### random_residual

网络结构、PPO、局部目标数量、局部梯度步数、学习率、教师和 anchor
完全一致；仅将每个 block 的 32 个目标替换为从可判定 snapshot 池中随机
抽取的目标。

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
local learning rate = 0.0005
residual hidden width = 64
anchor coefficient = 1.0
label smoothing = 0.05
teacher horizon = 12
teacher margin = 0.02
snapshot record interval = 16
max snapshots per block = 128
evaluation episodes = 50
```

decision 和 random 的每个 block 都必须记录：

```text
target_count = 32
local_steps = 200
```

## 6. 评价指标

- `strong_a` 平均 score；
- baseline 原环境得分保留率；
- decision 与 random 的配对 score 差；
- decision 与 fixed 的配对 score 差；
- 局部教师动作一致率；
- PPO block 数、局部目标数和局部梯度步数；
- 观测到的决策翻转比例和未决质量。

## 7. 冻结开发门槛

只有同时满足以下条件，才允许进入全新 10-seed 独立确认：

1. decision 与 random 的所有 seed 都使用
   `6 x 32 = 192` 个局部目标和 `6 x 200 = 1200` 步局部梯度；
2. decision 每个 seed 的局部教师动作一致率最终至少为 `0.80`；
3. decision 相对 random 的 `strong_a` 平均 score 至少提高 `0.25`；
4. 至少 `2/3` 个 seed 的 decision-random 方向为正；
5. decision 相对 fixed 的平均 score 不低 `0`；
6. decision 的 baseline 平均能力保留率不低于 `0.95`。

## 8. 停止规则

若任一门槛失败：

- 不调局部步数、学习率、目标数、残差宽度、anchor 或环境参数后重报
  v4 结果；
- 不扩大确认；
- 将该版本作为独立开发结果保留；
- 转入更大或更动态的环境评估，而不是继续在 v4 种子上调参。

## 9. 解释边界

- 12 步教师是动作价值代理，不是无限期 \(Q^*\)；
- `strong_a` 是手工构造的开源游戏变体，不是官方版本历史；
- score 不代表真实业务收益；
- 三种子只用于开发筛选，不构成确认性结论；
- v4 不改变有限状态主实验、KuaiRand 应用或 PPO 非劣效结论。
