# Flappy Bird 证据路由切换开发报告（v7）

> 日期：2026-12-02  
> 实验性质：v6 之后的独立三种子开发实验  
> 结论：隔离路由显著改善跨环境能力保留；证据路由延迟合格，但存在路由抖动

## 1. 设计

新种子：

```text
base seeds       = 20280401-20280403
adaptation seeds = 20280501-20280503
```

12-block 非平稳流：

```text
blocks 0-3   baseline
blocks 4-7   strong_a
blocks 8-11  baseline
```

对比：

- `base_only`：始终使用冻结 base policy；
- `fixed_shared`：一个 PPO policy 在所有 block 持续更新；
- `isolated_oracle`：已知阶段，在 base 与 task policy 间直接切换；
- `isolated_decision`：使用上一 block 的决策证据决定下一 block 路由。

## 2. 结果

| seed | base only | fixed shared | isolated oracle | isolated decision |
|---:|---:|---:|---:|---:|
| 20280501 | 0.48 | 0.18 | 0.94 | 0.56 |
| 20280502 | 0.16 | 0.44 | 0.76 | 0.16 |
| 20280503 | 0.44 | 0.58 | 0.98 | 0.50 |
| mean | 0.360 | 0.400 | 0.893 | 0.407 |

baseline 保留率：

```text
base only         = 1.000
fixed shared      = 0.988
isolated oracle   = 1.000
isolated decision = 1.000
```

注意：fixed 在最后 4 个 baseline block 中重新适应了原环境，因此最终 baseline
平均成绩没有严重下降；真正损失的是它在重新适应 baseline 后对 `strong_a`
的任务能力。isolated 分支同时保留了两种能力。

配对比较：

```text
isolated oracle - fixed   = +0.493
isolated decision - fixed = +0.007
isolated decision - oracle = -0.487
```

## 3. 路由行为

真实变化点：

```text
4: baseline -> strong_a
8: strong_a -> baseline
```

decision switches：

```text
seed 20280501: [5, 7, 8, 9]
seed 20280502: [5, 9]
seed 20280503: [5, 9]
```

- 三个种子的首次进入延迟均为 1 block；
- 切回 baseline 的延迟为 0/1/1 block；
- 变化前 task 路由为 0；
- 第一个种子在变化阶段证据短暂跌破 `0.025`，出现一次进入后又切回 base 的抖动；
- 其余两个种子切换干净。

## 4. 冻结门槛

```text
fixed retention below 0.90             = false
oracle retention >= 0.99               = true
decision retention >= 0.99             = true
decision within 0.10 of oracle         = false
decision within 0.10 of fixed          = true
no pre-change task route               = true
switch delay <= 1 block                = true
all checks passed                      = false
```

协议中“fixed 最终 baseline 保留率应低于 0.90”的假设没有成立，因为流最后
又给了 fixed 4 个 baseline block，它重新适应了原环境。这是停止失败的一部分，
不能事后改成另一门槛。

## 5. 可保留的正向结论

1. oracle 隔离路由在 `strong_a` 上比 fixed 高 `0.493`，并保持 baseline 保留率
   1.000。
2. 固定 shared policy 在环境往返时会在两个任务间产生明显能力挤出。
3. 隔离 base/task policy 能同时保存两种环境下的策略。
4. 决策证据路由没有变化前误切换，进入和退出延迟均不超过 1 block。

这些结果支持：

> 对于会在多个环境版本间往返的非平稳系统，策略隔离路由比单一共享策略
> 更能保留跨版本能力。

## 6. 失败部分

decision route 只达到 fixed 水平，明显低于 oracle：

- 首次变化后延迟一个 block；
- 一个种子的证据短暂跌破阈值，发生路由抖动；
- task policy 获得的更新 block 数少于 oracle；
- 当前 block 级无迟滞阈值不足以稳定维护路由状态。

v7 因此不能证明“证据路由与 oracle 等价”，也不能进入确认。

## 7. 停止决定

不在 v7 种子上调整：

- 证据阈值；
- block 长度；
- PPO 学习率；
- 路由迟滞规则。

下一阶段若继续，应新建 v8，并预先冻结：

- 进入高阈值；
- 退出低阈值；
- 最少保持 block 数；
- 从证据确认到 task 更新的完整因果链。

## 8. 产物

```text
实验协议_FlappyBird证据路由切换_v7.md
flappy_route_switching_v7.py
analyze_flappy_route_switching_v7.py
results/flappy_route_switching_v7/seed_summary.csv
results/flappy_route_switching_v7/summary.json
results/flappy_route_switching_v7/flappy_route_switching_v7.png
```

模型与原始运行目录：

```text
.external/flappy_v7_models/
.external/flappy_v7_adapt/
```

均不进入 Git。
