# KuaiRand 第三方处理版独立验证协议 v2

> 冻结日期：2026-11-26  
> 状态：在读取 block 1 正式结果前冻结  
> 开发数据：block 0  
> 独立验证数据：block 1

## 1. 为什么需要独立验证

block 0 的 12 上下文 × Top-3 设计出现大量近邻动作并列，未决质量约为 0.30。
block 0 的 6 上下文支持度敏感性实验仍未解决 Top-3 边界排序不稳定问题。

因此本协议把“当前策略最优动作是否变化”作为主问题，使用 Top-1 最优动作变化，
而不是要求前三个动作集合都稳定可辨。Top-3 仅作为敏感性分析，不参与主要结论。

block 0 已用于发现问题、覆盖诊断和代码调试，故不能作为本协议的确认性证据。
以下全部正式指标必须在尚未查看结果的 block 1 上运行。

## 2. 数据与真实性声明

- 使用 `salmon1802/KuaiRand` 第三方处理版 `part-00001`；
- 必须写成“基于 KuaiRand 的第三方处理版”，不是官方 KuaiRand-Pure；
- 不使用日志倾向得分，不估计离线策略价值；
- 不把结果表述为在线 PPO 适应成功。

## 3. 冻结的数据聚合

- 时间范围、30 分钟块、24 小时窗口与 block 0 协议相同；
- 丢弃不完整首日；
- 上下文只保留 6 个高覆盖分层：
  - `active_6|tab_1`；
  - `active_6|tab_2`；
  - `active_6|tab_5`；
  - `high_7_or_9|tab_1`；
  - `high_7_or_9|tab_2`；
  - `high_7_or_9|tab_5`；
- 动作标签只使用 block 1 train 暴露的 Top-8 `primary_tag`，其余为 `other`；
- 主奖励：`long_view`；
- 次奖励：`is_click`。

## 4. 主统计量

对每个上下文估计相邻窗口的长播率，并比较 Top-1 最优动作。

```text
decision_target = argmax_action long_view_rate
impact = sum_context occupancy(context) * 1(best_action_changed)
```

冻结参数：

```text
top_k = 1
min_exposures_per_context_action = 100
ranking_margin = 0.005
prior_strength = 50
delta0 = 0.03
delta1 = 0.15
max_unresolved_mass = 0.20
bootstrap_samples = 500
bootstrap_unit = 30-minute block
real_window_seed = 20271501
```

解释：

- `impact >= 0.15` 表示至少约 15% 的真实曝光上下文质量发生最优动作变化；
- 高影响要求 bootstrap 下界不低于 `delta1`；
- 未决质量超过 0.20 时仍判为不确定。

## 5. 半合成已知变化

沿用 block 0 的六个场景，但使用 block 1 的真实曝光、新种子和 Top-1 决策。

```text
change_window = 15
effect_size = 0.06
seeds = 20271501–20271510
bootstrap_samples_per_transition = 100
```

场景：

1. `stable`；
2. `global_reward_shift`；
3. `high_exposure_local`；
4. `low_exposure_local`；
5. `global_flip`；
6. `gradual_flip`。

## 6. 结论门槛

只有满足以下条件，才将独立验证写为正向：

1. 稳定和仅奖励平移场景的高影响误报率为 0 或很低；
2. 全局和局部已知变化具有多数召回；
3. 真实窗口中出现可解释的高影响变化，或明确报告无高影响；
4. 不根据正式结果重新选择动作数、窗口、阈值或种子。

若 Top-1 独立验证仍以不确定为主，则论文结论必须保留为边界结果，并说明
Top-K 集合在近邻动作并列下的识别限制；不得回头调参后冒充确认性结果。
