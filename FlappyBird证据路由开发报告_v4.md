# Flappy Bird 固定预算证据路由开发报告（v4）

> 日期：2026-12-02  
> 实验性质：v3 之后的独立三种子开发实验  
> 结论：固定预算下出现 decision 优于 random 的方向信号，但未通过冻结门槛

## 1. 相对 v3 的修正

v4 使用全新基础与适应种子：

```text
base seeds       = 20279201-20279203
adaptation seeds = 20279301-20279303
```

环境为更难的 `strong_a`：

```text
pipe_gap = 85
gravity_scale = 1.12
flap_scale = 0.95
```

decision 与 random 每个 block 都严格使用：

```text
32 个局部教师目标
200 步局部梯度
```

因此 v4 修正了 v3 的实际预算不一致。三个 decision 种子的局部目标一致率
也确实从平均约 0.807 上升到约 0.901。

## 2. 结果

| seed | fixed | decision | random |
|---:|---:|---:|---:|
| 20279301 | 1.16 | 0.72 | 0.52 |
| 20279302 | 1.30 | 0.36 | 0.08 |
| 20279303 | 1.06 | 0.48 | 0.56 |
| mean | 1.173 | 0.520 | 0.387 |

配对结果：

```text
decision - random = +0.1333
95% CI            = [-0.3362, +0.6029]

decision - fixed  = -0.6533
95% CI            = [-1.2941, -0.0126]
```

baseline 能力保留：

```text
fixed              = 0.395
decision residual  = 1.000
random residual    = 1.000
```

执行预算：

```text
decision target count = 192 each seed
random target count   = 192 each seed
decision local steps  = 1200 each seed
random local steps    = 1200 each seed
```

## 3. 冻结门槛

```text
exact equal budget                         = true
final teacher accuracy >= 0.8 each seed    = false
decision - random mean >= 0.25             = false
at least 2/3 positive seed directions      = true
decision - fixed mean >= 0                    = false
baseline retention >= 0.95                 = true
all checks passed                          = false
```

因此 v4 不进入确认。

## 4. 可以保留的正向证据

v4 比之前几版多出一个方向一致的机制信号：

- decision 与 random 使用完全相同的目标和梯度预算；
- decision 平均比 random 高 `0.133`；
- 2/3 个种子 direction 为正；
- 局部教师一致率确实上升；
- 双头残差仍然精确保护 baseline。

这支持一个有限结论：

> 当局部更新预算固定且确实执行时，优先选择决策冲突状态比随机选择状态
> 更可能带来更好的变化后表现。

但效应不大、置信区间跨 0，而且残差适配明显慢于完整的 fixed PPO。
目前只能作为机制方向性证据，不能写成稳定的算法优势。

## 5. 停止决定

不在 v4 种子上调整：

- 环境强度；
- 局部目标数；
- 局部学习率或步数；
- 残差宽度；
- anchor；
- 教师 margin；
- 评价 episode 数。

这些调整会破坏冻结结果。若继续算法研究，应使用全新协议和种子。

## 6. 产物

```text
实验协议_FlappyBird证据路由_v4.md
flappy_evidence_routing_v4.py
analyze_flappy_evidence_routing_v4.py
results/flappy_evidence_routing_v4/seed_summary.csv
results/flappy_evidence_routing_v4/summary.json
results/flappy_evidence_routing_v4/flappy_evidence_routing_v4.png
```

模型和原始运行目录：

```text
.external/flappy_v4_models/
.external/flappy_v4_adapt/
```

均不进入 Git。
