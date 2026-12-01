# 分层监测 block 2 独立确认协议 v1

> 冻结日期：2026-11-26  
> 状态：在下载和读取 block 2 结果前冻结  
> 模型：`hierarchical_change_monitor.py` 当前版本

## 1. 原因

分层 Beta-Binomial 原型在 block 1 上改善了低曝光局部召回，但 block 0 未复现。
诊断显示两个 block 的 Top-1 排序边际和可比较上下文质量不同。

不得继续在 block 0/1 上调先验。使用未使用的 block 2 检验当前冻结版本能否
保持基本召回和误报控制。

## 2. 冻结参数

```text
context_prior_strength = 50
window_prior_strength = 50
posterior_samples = 1000
ranking_margin = 0.005
min_switch_effect = 0.01
delta0 = 0.03
delta1 = 0.15
confidence = 0.95
max_unresolved_mass = 0.20
window_hours = 24
top_k = 1
change_window = 15
effect_size = 0.06
```

## 3. 数据

下载并聚合 KuaiRand HF 第三方处理版 block 2：

```text
train/data, user_info, item_info
valid/data, user_info, item_info
test/data, user_info, item_info
```

结构审计要求与 block 0/1 相同：序列索引、item/action 对齐和非单调时间违规
必须全部为 0。

## 4. 确认指标

十种子半合成：

- stable、global reward shift 高影响误报；
- high-exposure local、global flip 召回；
- low-exposure local 召回；
- gradual flip 作为边界指标。

真实窗口：

- 高/不确定/低影响数量；
- 平均未决质量；
- 候选变化的日期和上下文；
- 不把没有真值的自然候选宣称为确认变化。

## 5. 成功标准

以下条件需同时满足：

1. stable 与 global reward shift 的高影响误报率均不高于 5%；
2. high-exposure local 与 global flip 的召回均至少 80%；
3. low-exposure local 召回至少 40%；
4. 真实窗口产生的高影响候选必须保留未决和来源解释；
5. 不因 block 2 结果回头修改上述参数。

渐变翻转不决定通过/失败，但必须报告。

## 6. 失败处理

若 block 2 不满足标准，停止将分层模型接入 PPO。论文中保留为：

> 分层收缩改善了部分低曝光召回，但决策排序边际不足导致跨分区不稳定。

不得再用其他 block 调参后重新宣称同一版本得到确认。
