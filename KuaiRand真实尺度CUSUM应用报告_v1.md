# KuaiRand 真实尺度 CUSUM 监测应用报告 v1

> 日期：2026-11-27  
> 开发数据：第三方 KuaiRand 处理版 block 1  
> 独立验证：block 2  
> 结论：已知变化召回、误报控制和上下文定位通过；自然窗口无告警

## 1. 应用定位

本报告检验真实推荐日志上的决策变化监测应用：

- 是否在真实曝光结构上发现已知决策变化；
- 是否控制稳定和奖励平移误报；
- 是否能在变化前保持安静；
- 告警是否能定位到具体上下文；
- 自然窗口产生多少告警。

不估计策略收益，不声称在线 PPO 应用成功。

## 2. 冻结配置

```text
window_hours = 24
top_k = 1
min_exposures = 100
margin = 0.005
prior_strength = 50
bootstrap_samples = 100
CUSUM input = ci_lower
allowance = 0.03
target_ARL0 = 600
```

block 1 使用 20 个 stable 种子校准，得到：

```text
threshold = 0.001
estimated_ARL0 = 1001
```

阈值冻结后在 block 2 使用 10 个新种子验证。

## 3. block 2 独立验证

| 场景 | 单窗触发 | CUSUM 触发 | 变化前告警 | 定位精度 | 定位召回 |
|---|---:|---:|---:|---:|---:|
| stable | 0% | 0% | 0% | — | — |
| global reward shift | 0% | 0% | 0% | — | — |
| high-exposure local | 100% | 100% | 0% | 0.967 | 1.000 |
| low-exposure local | 90% | 100% | 0% | 1.000 | 0.725 |
| global flip | 100% | 100% | 0% | 1.000 | 0.817 |
| gradual flip | 0% | 0% | 0% | — | — |

结果满足协议中的主要标准：

- stable 和奖励平移 0 告警；
- 高曝光局部和全局翻转 100% 召回；
- 低曝光局部由单窗 90% 提升到 CUSUM 100%；
- 变化前告警为 0；
- 检测延迟均为 0 个窗口；
- 告警定位精度高，主要不足是全局/低曝光变化的上下文召回约 73%–82%。

## 4. 自然真实窗口

在 block 2 的 31 个完整日窗口、30 个转换上直接使用实际长播反馈：

```text
CUSUM alerts = 0
alert burden = 0.0
single-window high events = 0
mean impact = 0.0376
mean unresolved mass = 0.1043
```

自然窗口没有产生无法解释的告警。这可以作为保守性证据，但不能证明真实平台没有变化，
也不能代替已知变化召回。

## 5. 应用价值

可以支持的应用主张：

> 在真实 KuaiRand 曝光结构和半合成已知变化下，基于决策影响置信下界的 CUSUM
> 能在稳定/奖励平移中保持零告警，同时以 100% 召回发现高曝光和全局动作偏好
> 变化，并将告警定位到具体上下文。

必须保留的边界：

- 渐变变化仍为 0 召回；
- 低曝光和全局变化的上下文定位召回未达到 100%；
- 自然窗口没有确认变化；
- 第三方处理版没有 propensity，不能估计策略收益；
- 本次“真实尺度”是真实曝光结构上的半合成反馈，不是在线平台实验。

## 6. 下一步

1. 使用官方 KuaiRand-Pure 的 `is_rand` 随机曝光干预做真正的已知曝光机制变化；
2. 对渐变变化重新设计持续效应统计量，或明确列为边界；
3. 输出告警定位表，而不是只输出全局告警；
4. 不重新调整当前 block 2 阈值；
5. 不把自然窗口零告警解释为业务上完全稳定。

## 7. 产物

- `实验协议_KuaiRand真实监测应用_v1.md`
- `run_kuairand_cusum_application.py`
- `results/kuairand_cusum_application_block1_dev/`
- `results/kuairand_cusum_application_block2_confirm/evaluation_summary.csv`
- `results/kuairand_cusum_application_block2_confirm/evaluation_runs.csv`
- `results/kuairand_cusum_application_block2_confirm/natural_summary.json`
