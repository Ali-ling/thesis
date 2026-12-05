# Flappy Bird 滞回证据路由独立确认报告（v1）

> 日期：2026-12-02  
> 实验性质：v8 之后的独立 10-seed 确认  
> 结论：全部预注册确认门槛通过

## 1. 确认种子

```text
base seeds       = 20280801-20280810
adaptation seeds = 20280901-20280910
```

所有种子均为新种子，不参与 v8 开发或参数选择。

## 2. 配置

12-block 非平稳流：

```text
blocks 0-3   baseline
blocks 4-7   strong_a
blocks 8-11  baseline
```

滞回路由保持 v8 冻结参数：

```text
entry_threshold = 0.025
exit_threshold = 0.015
minimum_dwell_blocks = 2
```

## 3. 总体结果

| 方法 | `strong_a` 平均得分 | 95% CI | baseline 保留率 |
|---|---:|---:|---:|
| base only | 0.324 | [0.288, 0.360] | 1.000 |
| fixed shared | 0.304 | [0.256, 0.352] | 0.9996 |
| isolated oracle | 1.212 | [0.956, 1.468] | 1.000 |
| isolated hysteresis | 0.958 | [0.622, 1.294] | 1.000 |

配对效果：

```text
hysteresis - base only = +0.634
95% CI                  = [0.314, 0.954]

hysteresis - fixed     = +0.654
95% CI                  = [0.312, 0.996]

hysteresis - oracle    = -0.254
95% CI                  = [-0.573, +0.065]
```

逐 seed 方向：

```text
hysteresis > base only     = 10/10
hysteresis >= fixed        = 10/10
```

## 4. 路由正确性

所有 10 个种子：

```text
switch_positions = [5, 9]
```

因此：

```text
首次进入 task 位于 block 5 = 10/10
切回 base 位于 block 9     = 10/10
恰好切换 2 次              = 10/10
变化前 task route          = 0
路由抖动种子               = 0
```

进入延迟和退出延迟均为 1 block。

## 5. 冻结确认门槛

```text
baseline retention >= 0.99          = true
hysteresis - base >= 0.10           = true
hysteresis - fixed >= -0.05         = true
at least 8/10 positive vs base      = true (10/10)
at least 8/10 nonnegative vs fixed  = true (10/10)
no pre-change task route            = true
at least 9/10 first switch at 5     = true (10/10)
at least 9/10 reversion at 9        = true (10/10)
at least 9/10 exactly two switches  = true (10/10)
oracle retention >= 0.99            = true
all checks passed                   = true
```

## 6. 确认结论

在确认集上，可以成立：

> 决策证据驱动的滞回路由在受控环境版本往返流中稳定切换 base/task
> policy，消除无变化阶段的误切换和路由抖动，并在 1-block 延迟内完成
> 进入与退出。

> 与单一 shared policy 相比，滞回路由使最终变化环境得分提高 0.654，
> 同时精确保留 baseline policy。

oracle 路由仍略高，说明证据路由存在一个 block 的检测延迟和任务更新预算
损失；但区间的上界已接近 0，确认数据不支持“滞回路由显著低于 oracle”。

## 7. 适用边界

- 证据使用受控阶段对应的教师规则；
- 该实验不是未知变化类型的完整在线部署；
- 在线变化检测仍由 CUSUM、KuaiRand 和其他真实数据实验承担；
- 游戏得分不代表线上业务收益；
- 隔离方法需要额外 policy 存储和路由状态。

## 8. 后续

停止在该机制上继续调参。下一步是论文整合：

- 将本确认结果作为补充算法验证写入第 4/5 章；
- 明确“受控 current-version evidence”与未知变化在线检测的边界；
- 与有限状态 CUSUM、PPO 非劣效和真实 KuaiRand 应用分开陈述；
- 不将本游戏结果写成真实平台部署或业务收益。

## 9. 产物

```text
实验协议_FlappyBird滞回路由确认_v1.md
analyze_flappy_hysteresis_confirmation_v1.py
results/flappy_hysteresis_confirm_v1/seed_summary.csv
results/flappy_hysteresis_confirm_v1/summary.json
results/flappy_hysteresis_confirm_v1/flappy_hysteresis_confirm_v1.png
```

模型、checkpoint 和原始运行目录不进入 Git。
