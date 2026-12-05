# Flappy Bird 隔离策略与低秩证据适配开发报告（v6）

> 日期：2026-12-02  
> 实验性质：v5 之后的独立三种子开发实验  
> 结论：安全隔离达到零遗忘且不损失任务成绩；决策目标选择未超过随机对照

## 1. 设计

新种子：

```text
base seeds       = 20279801-20279803
adaptation seeds = 20279901-20279903
```

每个种子先训练一个共享 task checkpoint。四个分支共享该 checkpoint：

- `fixed`：任务环境用 task checkpoint，baseline 也用 task checkpoint；
- `isolated`：任务环境用 task checkpoint，baseline 用冻结 base checkpoint；
- `decision_lora`：冻结 task checkpoint，仅训练 rank-4 输出残差适配器，
  使用决策冲突目标；
- `random_lora`：适配器、PPO、目标和梯度预算相同，仅随机选择目标。

低秩适配器为：

```text
y = W x + b + B(A x), rank(A) <= 4
```

`B` 零初始化，初始任务输出与共享 task policy 完全一致。

## 2. 预算

decision/random 每 seed：

```text
6 rounds x 32 targets = 192 targets
6 rounds x 100 steps = 600 adapter gradient steps
```

两者预算完全相等。

## 3. 结果

| seed | fixed | isolated | decision lora | random lora |
|---:|---:|---:|---:|---:|
| 20279901 | 0.48 | 0.48 | 0.92 | 0.08 |
| 20279902 | 1.10 | 1.10 | 0.32 | 1.16 |
| 20279903 | 0.42 | 0.42 | 0.22 | 0.82 |
| mean | 0.667 | 0.667 | 0.487 | 0.687 |

配对结果：

```text
isolated - fixed  = 0.000

decision - random = -0.200
95% CI            = [-2.457, +2.057]

decision - fixed  = -0.180
95% CI            = [-1.696, +1.336]
```

baseline 保留率：

```text
fixed             = 0.750
isolated          = 1.000
decision lora     = 1.000
random lora       = 1.000
```

decision 教师一致率：

```text
before calibration = 0.901
after calibration  = 0.917
final-round mean   = 0.958
```

## 4. 冻结门槛

```text
isolated matches fixed                    = true
isolated retention >= 0.99                = true
decision retention >= 0.99                = true
decision - random >= 0.10                 = false
at least 2/3 positive vs random           = false
decision - fixed drop <= 0.10             = false
decision target accuracy >= 0.80          = true
exact equal budget                        = true
all checks passed                         = false
```

## 5. 可保留的正向结论

v6 提供了一个比之前更安全、可复现的机制：

> 在共享完全相同的 task policy 时，隔离 baseline 路由不会损失变化环境
> 的适应成绩，同时能把 baseline 保留率从 fixed 的平均 0.750 提高到 1.000。

三个种子的 task 成绩完全一致，说明隔离副本本身不引入评价差异。

rank-4 适配器也没有像 v5 的完整 actor 校准那样全面破坏任务策略，说明
“冻结主策略、只训练受限适配器”的方向比全 actor 局部拟合更稳定。

## 6. 仍失败的部分

decision 目标选择没有稳定优于 random：

- 只有 1/3 个种子为正；
- decision 平均比 random 低 0.200；
- decision 平均比 fixed 低 0.180；
- 教师动作一致率提高，但长期得分没有同向改善。

因此当前证据支持“安全隔离有效”，不支持“决策冲突状态优先级优于随机状态”。

可能原因是：

1. 稀疏教师目标只覆盖少量状态，拟合目标动作不等于提高长期回报；
2. rank-4 输出残差对行为影响有限，随机更新也可能产生有利扰动；
3. 三个种子的游戏评价方差仍然较大；
4. 决策目标应控制“何时允许适应”，而不仅是“拟合哪些动作”。

## 7. 停止决定

不在 v6 种子上调整 rank、学习率、步数、anchor、目标数或评价 episode。

v6 不进入确认。论文中可以保留：

- 隔离 task policy 的零遗忘与非劣适应；
- 低秩适配器避免灾难性破坏；
- decision 目标选择没有稳定收益的负结果。

v6 不能作为决策状态优先级优势的确认性证据。

## 8. 产物

```text
实验协议_FlappyBird低秩证据适配_v6.md
flappy_low_rank_evidence_v6.py
analyze_flappy_low_rank_evidence_v6.py
test_flappy_low_rank_evidence_v6.py
results/flappy_low_rank_evidence_v6/seed_summary.csv
results/flappy_low_rank_evidence_v6/summary.json
results/flappy_low_rank_evidence_v6/flappy_low_rank_evidence_v6.png
```

模型与原始运行目录：

```text
.external/flappy_v6_models/
.external/flappy_v6_tasks/
.external/flappy_v6_adapt/
```

均不进入 Git。
