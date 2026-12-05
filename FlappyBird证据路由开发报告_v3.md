# Flappy Bird 证据路由残差适配器开发报告（v3）

> 日期：2026-12-02  
> 实验性质：独立三种子开发实验  
> 结论：双头隔离显著改善原能力保留，但当前决策局部校准没有形成可验证的适应优势

## 1. 本次是否真的尝试了更复杂环境

已经尝试。Flappy Bird 使用固定版本
`flappy-bird-gymnasium==0.4.0`，具有 12 维结构化连续状态、2 个动作、
随机管道和受控物理规则变化。它不是大型游戏，但明显比 8 状态有限 MDP
更复杂，也足以暴露“任务适应”和“原环境遗忘”的冲突。

本项目此前已经完成两版局部校准：

- v1：共享 actor 可以适应 physics，但 baseline 能力明显遗忘；
- v2：冻结 actor MLP 后 baseline 能力恢复，但 decision 相对 random 的
  适应优势基本消失。

v3 因而不属于“没有试过”，而是针对 v1/v2 暴露的稳定性与可塑性矛盾，
测试原策略头保留、任务残差适配器隔离的独立机制。

## 2. 实验设计

新种子：

```text
base seeds       = 20278801-20278803
adaptation seeds = 20278901-20278903
```

方法：

- `fixed`：标准 PPO，整个 actor 和 critic 可更新；
- `decision_residual`：冻结原 actor/critic，新增零初始化 64 宽残差头；
- `random_residual`：结构与预算相同，但局部目标随机选择。

基础模型每个训练 `200000` 步，评价 `30` episode；适应阶段每个模型运行
`6 x 2048` 步 PPO。正式参数见
`实验协议_FlappyBird证据路由_v3.md`。

## 3. 基础模型

| seed | baseline mean score | P(score>=1) |
|---:|---:|---:|
| 20278801 | 1.700 | 1.000 |
| 20278802 | 1.833 | 1.000 |
| 20278803 | 1.700 | 1.000 |

三个基础策略均通过能力门槛，不是用退化策略制造差异。

## 4. 主要结果

### 原环境保留

| 方法 | baseline 能力保留率 |
|---|---:|
| fixed | 0.551 |
| decision residual | 1.000 |
| random residual | 1.000 |

标准 PPO 在 physics 上继续训练后，在 baseline 上的平均得分只剩原模型的
约 `55.1%`。双头隔离则在三个种子上都精确保留原基线路由。

这是 v3 最明确的正向机制结论：

> 零初始化残差适配器与冻结原策略头可以在不牺牲原环境能力的情况下，
> 为变化后的环境提供独立更新容量。

该结论不等于业务收益，也不说明残差头优于其他安全更新方法。

### physics 适应

| seed | fixed | decision residual | random residual |
|---:|---:|---:|---:|
| 20278901 | 1.500 | 1.467 | 1.367 |
| 20278902 | 1.633 | 1.733 | 1.567 |
| 20278903 | 1.533 | 1.267 | 1.733 |
| mean | 1.556 | 1.489 | 1.556 |

配对均值：

```text
decision - random = -0.0667
95% CI            = [-0.9312, +0.7978]

decision - fixed  = -0.0667
95% CI            = [-0.5277, +0.3944]
```

方向上 2/3 个种子 decision 高于 random，但第三个种子反向幅度较大，
总体均值没有正收益。因此 v3 不能满足预先冻结的算法优势门槛。

## 5. 为什么不能把 v3 解释成“决策证据无效”

运行后发现两个实现问题，必须在解释中保留：

1. 决策与随机方法的局部梯度步数没有完全对齐：

   ```text
   seed 20278901: 120 vs 100
   seed 20278902: 120 vs 120
   seed 20278903:  80 vs 120
   ```

   原因是两种方法的策略轨迹在 PPO 后发生分叉，后续 block 的候选目标数
   不同。这违反了协议中的同预算要求。

2. `decision_residual` 的局部教师目标一致率在四个 block 中始终为 0。
   20 个 Adam 步、学习率 `1e-4` 没有把目标动作真正翻转到教师动作。
   因而局部“决策校准”几乎没有实际执行，physic 得分差异主要来自 PPO
   残差头的随机轨迹差异。

因此 v3 的合法结论只有：

- 双头参数隔离可以精确保护原环境能力；
- 当前残差局部校准实现不足以传递决策目标；
- v3 不能作为决策证据价值的干净负结论；
- 不能进入确认阶段，也不能通过事后增大学习率或步数把 v3 改写成成功。

## 6. Flappy Bird 是否足够复杂

Flappy Bird 足以暴露算法级矛盾，但不足以单独承担算法级证明。

从观测空间看，它比 8 状态环境复杂：12 维连续状态、随机管道、长期信用
分配和物理参数变化。从决策信号密度看，它仍然较弱：

- physics 与 baseline 的教师动作翻转比例通常只有约 `3%-7%`；
- 每 128 个 snapshot 只有约 4-9 个明确决策翻转；
- 未决质量 `unresolved_mass` 常在 `68%-96%`；
- 大部分状态在两个版本中都没有足够强的教师动作偏好。

所以“状态维数更多”不等于“算法差异更容易拉开”。真正决定 headroom 的是
变化后有多少高频状态要求不同动作，以及这些动作差异能否形成足够大的长期
回报差。Flappy 的 physics 版本提供的是中等性能 headroom 和稀疏决策变化，
适合机制诊断，不足以证明方法普遍优越。

## 7. 判定

```text
baseline retention improved       = true
decision adaptation advantage     = false
equal local budget                = false
local target calibration executed = false
frozen go/no-go passed            = false
```

按协议停止。不调整残差宽度、学习率、局部步数、anchor 或目标阈值后重报
同一批结果。若未来继续，只能新建独立协议，先保证：

- 每个 block 固定且完全一致的局部目标数；
- 局部目标一致率达到预先设定的有效阈值；
- 使用决策变化更密集的受控版本或另一结构化环境；
- 使用全新基础种子和适应种子。

## 8. 产物

```text
实验协议_FlappyBird证据路由_v3.md
flappy_evidence_routing_v3.py
analyze_flappy_evidence_routing_v3.py
test_flappy_evidence_routing_v3.py
results/flappy_evidence_routing_v3/seed_summary.csv
results/flappy_evidence_routing_v3/summary.json
results/flappy_evidence_routing_v3/flappy_evidence_routing_v3.png
```

模型和原始运行目录位于 `.external/flappy_v3_evidence_models/` 和
`.external/flappy_v3_evidence_adapt/`，不进入 Git。
