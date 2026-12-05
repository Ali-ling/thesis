# Flappy Bird 隔离任务策略开发报告（v5）

> 日期：2026-12-02  
> 实验性质：v4 之后的独立三种子开发实验  
> 结论：完整 task-policy 副本精确保留 baseline，但局部全 actor 校准损害 task 性能

## 1. 设计

新种子：

```text
base seeds       = 20279601-20279603
adaptation seeds = 20279701-20279703
```

方法：

- `fixed`：标准 PPO 更新全部参数；
- `decision_isolated`：冻结 baseline policy 副本，同时从同一 checkpoint
  创建完整 task policy 并执行 PPO；随后使用决策冲突目标校准 task actor；
- `random_isolated`：task policy 结构与 PPO 相同，校准预算相同，仅随机选择
  32 个目标。

局部校准参数：

```text
targets per block = 32
local steps       = 200
local learning rate = 0.0001
anchor coefficient = 1.0
```

## 2. 基础模型

| seed | baseline mean score | P(score>=1) |
|---:|---:|---:|
| 20279601 | 1.70 | 1.00 |
| 20279602 | 1.74 | 1.00 |
| 20279603 | 1.64 | 1.00 |

## 3. 结果

| seed | fixed | decision isolated | random isolated |
|---:|---:|---:|---:|
| 20279701 | 0.52 | 0.00 | 0.00 |
| 20279702 | 1.38 | 0.24 | 0.34 |
| 20279703 | 1.52 | 0.00 | 0.12 |
| mean | 1.140 | 0.080 | 0.153 |

配对结果：

```text
decision - random = -0.073
95% CI            = [-0.233, +0.086]

decision - fixed  = -1.060
95% CI            = [-2.314, +0.194]
```

baseline 保留率：

```text
fixed             = 0.382
decision isolated = 1.000
random isolated   = 1.000
```

局部校准：

- 两种 residual 方法每 seed 都恰好执行 192 个目标和 1200 步梯度；
- decision 平均目标一致率从约 0.842 上升到 0.891；
- 但任务 score 仍然崩溃，说明目标一致率不能代表长期控制能力。

## 4. 冻结门槛

```text
decision retention >= 0.99             = true
decision - fixed drop <= 0.05          = false
decision - random >= 0.10              = false
at least 2/3 positive seed directions  = false
decision target accuracy >= 0.80       = true
exact equal budget                     = true
all checks passed                      = false
```

## 5. 解释

v5 得到一个清晰但负面的机制结论：

1. 完整 task policy 副本可以精确保留 baseline；
2. 对全 actor 做 200 步短目标拟合会造成严重过拟合；
3. 教师动作一致率提高，并不保证长期回报提高；
4. decision 与 random 都会破坏 task policy，因此本轮不能判断状态选择本身；
5. 高容量与强局部校准不能简单组合。

v5 不能写成“完整容量 task policy 无效”，因为 task 性能崩溃是由校准层选择和强度造成的。
它也不能作为 decision 目标的负证据，因为 random 同样崩溃。

## 6. 停止决定

不在 v5 种子上调整局部学习率、步数、校准层、anchor 或目标数。

下一阶段应拆成两个独立问题：

1. 先验证不带局部校准的完整隔离 task policy 是否与 fixed PPO 等价；
2. 再在 task policy 内部增加低秩或受限适配器，并让局部校准只作用于该适配器，
   避免破坏已经由 PPO 学到的共享表示。

## 7. 产物

```text
实验协议_FlappyBird隔离任务策略_v5.md
flappy_isolated_policy_v5.py
analyze_flappy_isolated_policy_v5.py
results/flappy_isolated_policy_v5/seed_summary.csv
results/flappy_isolated_policy_v5/summary.json
results/flappy_isolated_policy_v5/flappy_isolated_policy_v5.png
```

模型与原始运行目录：

```text
.external/flappy_v5_models/
.external/flappy_v5_adapt/
```

均不进入 Git。
