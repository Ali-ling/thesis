# KuaiRand 真实尺度 CUSUM 监测应用协议 v1

> 冻结日期：2026-11-27
> 状态：在运行阈值校准和正式评估前冻结
> 数据：`salmon1802/KuaiRand` 第三方处理版 block 1/2

## 1. 应用目标

本实验不再声称在线 PPO 收益，而检验：

- 真实推荐窗口中的告警负担；
- 已知变化注入下的召回和延迟；
- 告警能否定位到上下文和动作；
- placebo 无变化序列中的误报。

## 2. 监测链路

```text
30-minute counts
→ 24-hour windows
→ context × action long-view rates
→ empirical Top-1 decision change
→ paired block bootstrap 95% CI
→ CUSUM on ci_lower
```

冻结监测参数：

```text
window_hours = 24
top_k = 1
min_exposures = 100
margin = 0.005
prior_strength = 50
delta0 = 0.03
delta1 = 0.15
bootstrap_samples = 100
change_window = 15
effect_size = 0.06
```

## 3. CUSUM 校准

```text
input = ci_lower
allowance = 0.03
target_ARL0 = 600
threshold = calibrated on block 1 stable sequences
```

block 1 校准种子：

```text
20272801–20272820
```

每个种子生成真实曝光上的 stable 长播结果，不注入排名变化。

## 4. 开发评估

block 1 新种子：

```text
20272901–20272910
```

场景：

- stable；
- global_reward_shift；
- high_exposure_local；
- low_exposure_local；
- global_flip；
- gradual_flip。

## 5. 独立验证

冻结阈值后只在 block 2 上使用新种子：

```text
20273001–20273010
```

不重新校准。

## 6. 成功标准

block 2 独立验证：

1. stable、全局奖励平移和低曝光误报不超过 10%；
2. 高曝光局部和全局翻转召回至少 80%；
3. 低曝光局部召回至少 40%；
4. 变化前 CUSUM 告警率不超过 10%；
5. 检测延迟不高于单窗高证据；
6. 每个真实告警输出具体上下文和动作。

渐变翻转作为边界指标，不决定通过/失败。

## 7. 真实自然窗口

使用实际长播结果运行 CUSUM，报告：

- 告警数量和日期；
- 每个告警的上下文；
- 参考/近期 Top-1 动作；
- 动作变化概率；
- 告警负担；
- 不宣称没有真值的变化为业务收益。
