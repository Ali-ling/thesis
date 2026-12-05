# Flappy Bird 滞回证据路由开发报告（v8）

> 日期：2026-12-02  
> 实验性质：v7 之后的独立三种子开发实验  
> 结论：全部冻结开发门槛通过，可进入全新 10-seed 确认

## 1. 设计

新种子：

```text
base seeds       = 20280601-20280603
adaptation seeds = 20280701-20280703
```

非平稳流：

```text
blocks 0-3   baseline
blocks 4-7   strong_a
blocks 8-11  baseline
```

路由状态机：

```text
entry_threshold = 0.025
exit_threshold  = 0.015
minimum_dwell_blocks = 2
```

task policy 只在当前 actual phase 为 `strong_a` 时更新。

## 2. 结果

| seed | base only | fixed | isolated oracle | hysteresis |
|---:|---:|---:|---:|---:|
| 20280701 | 0.38 | 0.42 | 0.72 | 0.46 |
| 20280702 | 0.36 | 0.30 | 1.08 | 1.10 |
| 20280703 | 0.40 | 0.62 | 1.26 | 0.48 |
| mean | 0.380 | 0.447 | 1.020 | 0.680 |

baseline 保留率：

```text
base only         = 1.000
fixed shared      = 1.015
isolated oracle   = 1.000
isolated hysteresis = 1.000
```

fixed 的最后四个 baseline block 会让它重新适应原环境，因此最终 baseline
平均成绩没有明显下降。它的真实代价是重新适应旧环境后，对 `strong_a`
的任务能力被挤出。

## 3. 路由行为

三个种子的 switch positions 完全一致：

```text
20280701: [5, 9]
20280702: [5, 9]
20280703: [5, 9]
```

因此：

- 首次变化进入 task 的延迟均为 1 block；
- 切回 base 的延迟均为 1 block；
- 变化前 task route 次数为 0；
- 每个种子恰好切换 2 次；
- 没有发生 v7 中的路由抖动。

decision task policy 在三个种子上都执行了 3 个真实 `strong_a` block 的更新。

## 4. 冻结门槛

```text
hysteresis baseline retention >= 0.99       = true
hysteresis target >= fixed target           = true
hysteresis target >= base_only + 0.10       = true
pre-change task routes = 0                  = true
entry/reversion delay <= 1 block            = true
switch count exactly 2                      = true
oracle baseline retention >= 0.99           = true
all checks passed                           = true
```

## 5. 可保留的正向结论

> 在受控非平稳游戏流中，基于决策证据的滞回路由可以在 1-block 延迟内
> 切换 base/task policy，避免路由抖动，并同时保持原环境能力。

三个种子的 hysteresis 平均 `strong_a` 得分为 `0.680`，高于 fixed 的
`0.447` 和 base-only 的 `0.380`；baseline 保留率保持 `1.000`。

该机制的实际作用是双向能力保留：

- 变化阶段不破坏 baseline policy；
- 回到 baseline 阶段时，task policy 不被重新训练覆盖；
- 再次进入变化环境时无需重新学习先前任务。

## 6. 解释边界

- 当前证据使用受控阶段对应的教师规则；
- 这不是未知变化类型下的完整在线检测器；
- 三个种子是开发筛选，不是确认性结论；
- 需要全新 10-seed 独立确认后才能写成主结果；
- isolated 方法需要额外模型副本和显式路由状态。

## 7. 下一步

按冻结协议进入全新 10-seed 确认，不复用：

```text
base seeds       = 20280601-20280603
adaptation seeds = 20280701-20280703
```

确认必须保持：

- 相同阈值和 dwell；
- 相同 PPO 预算；
- 相同评价 episode；
- 相同四项方法对比。

## 8. 产物

```text
实验协议_FlappyBird滞回路由_v8.md
flappy_hysteresis_routing_v8.py
analyze_flappy_hysteresis_routing_v8.py
results/flappy_hysteresis_routing_v8/seed_summary.csv
results/flappy_hysteresis_routing_v8/summary.json
results/flappy_hysteresis_routing_v8/flappy_hysteresis_routing_v8.png
```

模型与原始运行目录：

```text
.external/flappy_v8_models/
.external/flappy_v8_adapt/
```

均不进入 Git。
