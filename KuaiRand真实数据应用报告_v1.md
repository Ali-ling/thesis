# 基于 KuaiRand 第三方处理版的真实数据应用报告 v1

> 日期：2026-11-26  
> 数据：`salmon1802/KuaiRand` 第三方处理版  
> 独立验证：block 1  
> 结论：高覆盖已知变化得到正向支持，真实窗口仍为边界结果

## 1. 数据来源与可写表述

本实验使用 Hugging Face 上的 `salmon1802/KuaiRand`
`KuaiRand_Video_Action` 处理版，不是官方 KuaiRand-Pure 原始包。

论文中应写为：

> 基于 KuaiRand 的第三方处理版。

不得写为“官方 KuaiRand-Pure 原始数据”。该处理版不含日志倾向得分，因此本报告
只分析条件奖励率和最优动作变化，不估计离线策略价值，也不声称完成在线 PPO
适应。

## 2. 数据真实性审计

block 0 用于开发，block 1 用于独立验证。两个 block 的三个 split 均通过：

- `seq_len` 不越界；
- 事件 item 与用户历史 item 完全一致；
- 多标签反馈与历史 action 编码完全一致；
- 用户历史时间戳单调。

block 1 的审计结果：

| split | 日期 | 曝光行数 | 用户数 | 点击率 | 长播率 |
|---|---:|---:|---:|---:|---:|
| train | 04-07 至 05-02 | 7,925,129 | 852 | 0.3845 | 0.2665 |
| valid | 05-03 至 05-05 | 4,227,822 | 3,350 | 0.3781 | 0.2588 |
| test | 05-06 至 05-08 | 4,140,341 | 3,317 | 0.3729 | 0.2557 |

全部结构检查的错误数均为 0。

## 3. 应用建模

主聚合表使用：

- 30 分钟块；
- 24 小时窗口；
- 6 个高覆盖上下文：活跃度层 `active_6` 或 `high_7_or_9`
  与页面 `tab=1/2/5` 的组合；
- block 1 train 暴露排序得到的 Top-8 `primary_tag`，其余为 `other`；
- 主奖励：`long_view`；
- 次奖励：`is_click`。

独立验证聚合表共包含 14,994,276 次真实曝光、5,757,418 次点击和
3,962,202 次长播。

## 4. 真实窗口结果

共形成 2022-04-08 至 2022-05-08 的 31 个完整日窗口和 30 个相邻转换。

Top-1 最优动作结果：

| 指标 | 结果 |
|---|---:|
| 高影响 | 0 / 30 |
| 低影响 | 0 / 30 |
| 不确定 | 30 / 30 |
| 平均影响 | 0.0770 |
| 最大点影响 | 0.2018 |
| 平均未决质量 | 0.0913 |

最大点影响出现在 2022-05-01/05-02 附近，点估计为 0.199 和 0.202，已超过
冻结的 `delta1=0.15`，但 block bootstrap 的 95% 下界仍为 0，因此按协议不能
判为高影响。

进一步检查发现，高曝光上下文 `high_7_or_9|tab_2` 的最优动作在
05-01 从 `tag_7` 切换到 `tag_25`，次日又切回 `tag_7`。这说明存在短期候选
变化，但缺乏持续性，和宽置信区间一致。

这些候选变化与五一假期时间接近，但没有平台干预真值，也没有倾向得分，不能
把时间重合解释为因果影响。因此真实窗口的正式结论是：

> 真实 KuaiRand 窗口存在若干高幅度候选变化，但在当前统计设计下没有通过
> 高影响确认门槛。

这是真实数据的负向/边界结果，不是应用成功。

## 5. 早期 Top-3 尝试

block 0 的 Top-3 结果：

| 设计 | 窗口转换 | 高影响 | 不确定 | 平均未决质量 |
|---|---:|---:|---:|---:|
| 12 上下文 × 11 动作 | 30 | 0 | 29 | 0.3095 |
| 6 上下文 × 9 动作 | 30 | 0 | 30 | 0.3024 |

主要原因是 Top-3 边界动作的长播率差小于冻结的 0.005 排序间隔。该结果说明
真实内容动作往往在 Top-3 边界形成近似的并列关系，不适合把“前三个动作都没有
变化”作为唯一成功标准。

## 6. 独立半合成已知变化

半合成实验保留 block 1 的真实上下文、动作曝光和 30 分钟结构，只替换二值
长播结果的条件概率。所有场景使用变化窗口 15、效应 0.06 和
20271501–20271510 十个新种子。

| 场景 | 真实高影响事件 | 检出高影响 | 召回 | 高影响误报 |
|---|---:|---:|---:|---:|
| stable | 0 | 0 | — | 0 |
| global reward shift | 0 | 0 | — | 0 |
| high-exposure local | 10 | 10 | 1.00 | 0 |
| low-exposure local | 10 | 2 | 0.20 | 0 |
| global flip | 10 | 10 | 1.00 | 0 |
| gradual flip | 20 | 0 | 0.00 | 0 |

在 20 个高曝光局部/全局完全变化事件中，检出 20 个，检测延迟均为 0 个窗口。
在全部 1,800 个半合成窗口中，没有出现高影响误报。

可写的主要正向结论是：

> 当决策相关的真实曝光质量较高且变化幅度明确时，长播率驱动的最优动作监测
> 可以在变化发生窗口立即产生高影响证据，同时不把稳定或统一奖励平移误判为
> 决策变化。

同时必须保留两个负向边界：

1. 低曝光局部变化只召回 2/10，因为其有效决策质量接近阈值；
2. 渐变翻转只有最后两个窗口超过真实影响阈值，当前 block bootstrap 无法稳定
   区分，召回为 0。

## 7. 应用价值与边界

正向部分：

- 在真实 KuaiRand 曝光结构上，点击和长播正例充足；
- 高覆盖局部变化和全局变化均能即时召回；
- 稳定场景及仅奖励整体平移没有高影响误报；
- 说明“决策相关变化”与“奖励整体变化”可以区分。

负向部分：

- 真实窗口未通过高影响确认；
- 低曝光局部变化和渐变变化仍难检出；
- Top-3 集合在近邻动作并列时未决质量高；
- 不能把条件率变化写成策略收益或在线 PPO 提升。

## 8. 复现

```bash
python download_kuairand_hf_sample.py \
  --splits train valid test --block 1 --include-metadata

python audit_kuairand_hf_sample.py \
  --block 1 --splits train valid test \
  --output results/kuairand_block1_audit.json

python build_kuairand_application.py \
  --block 1 --context-design v2 --top-actions 8 \
  --output-dir data/kuairand/application_v2_block1

python analyze_kuairand_topk.py \
  --data data/kuairand/application_v2_block1/aggregated.npz \
  --metadata data/kuairand/application_v2_block1/metadata.json \
  --output-dir results/kuairand_top1_block1 \
  --top-k 1 --seed 20271501

python run_kuairand_semisynthetic.py \
  --data data/kuairand/application_v2_block1/aggregated.npz \
  --metadata data/kuairand/application_v2_block1/metadata.json \
  --output-dir results/kuairand_semisynthetic_top1_block1 \
  --top-k 1 --seed-start 20271501 --seeds 10
```

原始数据、聚合表和轨迹不进入 Git；结果 CSV、JSON 和图片可进入 Git。
