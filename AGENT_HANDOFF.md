# 跨设备项目交接说明

> 最后同步：2026-12-05
> 分支：`main`  
> 远程：`git@github.com:Ali-ling/thesis.git`

## 1. 项目目标

论文暂定题目：

> 非平稳强化学习中的决策相关变化检验与证据驱动的分级策略更新研究

核心问题不是“环境统计量是否变化”，而是：

> 当前策略实际访问的状态或上下文中，最优动作是否发生变化；证据强弱是否足以改变 PPO 更新强度。

当前贡献边界：

- 不宣称首次提出非平稳检测或变化触发更新；
- 不宣称证据驱动 PPO 在所有场景提高最终回报；
- 主要验证决策变化检测的选择性、更新成本和适用边界。

## 2. 当前完成度

已完成：

- 8 状态、2 动作的已知真值环境；
- 经验 `R/P`、价值迭代、动作翻转、状态占用加权和区块自助法；
- 8 状态 PPO；
- 固定、周期、奖励漂移 CUSUM、决策证据四组更新调度；
- 10 个种子 × 6 场景 × 4 方法的正式实验；
- 更新强度消融与 oracle 调度分析；
- Open Bandit 完整数据下载、审计、真实窗口分析；
- Open Bandit 半合成已知变化注入原型；
- KuaiRand 第三方处理版 block 0/1 下载、结构审计和真实窗口分析；
- KuaiRand block 1 独立 Top-1 真实窗口实验；
- KuaiRand block 1 十个新种子的已知变化半合成实验；
- `decision_hold` 无界与 bounded 开发实验，并确认暂停更新会损害恢复；
- 20 个全新种子的 decision-vs-fixed 非劣效确认实验；
- 置信区间下界驱动的决策 CUSUM 及 10 个新种子独立确认；
- 官方 KuaiRand-Pure 下载、MD5 校验、随机干预聚合与覆盖审计；
- 统一论文结果总表、图表清单和结果章节草稿；
- 形成 `论文完整稿_v2.md`：含封面占位、声明、中英文摘要、第 1–6 章、
  32 篇正文引用、讨论、有效性威胁、参考文献、算法与复现附录；
- 完成 Flappy Bird 开源游戏 10 种子独立确认补充准实验，并更新论文第 5.14 节；
- 完成端到端 PPO 训练成本 10 种子完全串行确认：价值非劣效通过，但 5% wall-clock 目标未通过；
- 33 个主测试和 2 个 Open Bandit 单元测试。

未完成：

- 官方 KuaiRand-Pure 尚未进入时间干预监测，只完成了聚合与数据审计；
- 第三方 KuaiRand 自然窗口没有确认告警，只能作为边界结果；
- 高曝光/全局已知变化已得到正向支持，低曝光局部和渐变变化仍失败；
- 真实数据章节尚未系统写入论文正文。
- 毕业论文完整工作稿已形成，下一步是逐章审校、套用学校模板和核对参考文献格式。

## 3. 冻结的有限状态实验参数

参见 `实验协议_v3.md`。

```text
pretrain_timesteps = 12000
entropy_coef = 0.02
behavior_epsilon = 0
online_timesteps = 16000
change_step = 2000
monitor_window = 1500
monitor_interval = 256
monitor_min_visits = 2
bootstrap_samples = 200
base_epochs = 3
standard_epochs = 6
strong_epochs = 9
```

正式实验种子：

```text
20270501–20270510
```

这些种子已经用于主结果。后续确认性实验必须使用新种子。

## 4. 正式实验结论

证据驱动方法：

- 在稳定、奖励平移、转移扰动、局部翻转中没有高影响误报；
- 在全局和渐变翻转中高影响触发率为 90%；
- 未触发种子为 `20270505`；
- 相对固定 PPO 的最终价值差在所有场景的 95% CI 均跨过 0；
- 更新轮数明显少于周期方法，但没有恢复速度优势。

最稳妥的论文结论：

> 决策证据调度降低了无效加强更新，但在当前设置下没有观察到最终策略回报的显著提升。

详细结果：

- `正式实验报告_v1.md`
- `results/formal_v3/analysis/group_summary.csv`
- `results/formal_v3/analysis/decision_vs_fixed.csv`
- `results/formal_v3/figures/`

### 非劣效确认

2026-11-26 使用全新种子 `20271701–20271720` 完成 240 次配对适配：

```text
six scenarios all pass 2% value-noninferiority
scenario-mean PPO epochs reduced by about 31%–45%
global_flip high trigger rate = 100%
gradual_flip high trigger rate = 100%
other four scenarios high trigger rate = 0%
```

六个场景的相对最终价值差 95% 区间下界均高于 `-0.02`。因此当前最强的正向
结论是：

> decision 在预设价值容差内保持非劣，同时显著降低了 PPO 优化轮数。

这不是最终回报提升，也不是总 wall-clock 成本下降。详见：

- `实验协议_非劣效确认_v1.md`
- `非劣效确认报告_v1.md`
- `results/noninferiority_confirm_v1/analysis/decision_vs_fixed.csv`
- `results/noninferiority_confirm_v1/analysis/noninferiority_confirmation.png`

### 决策 CUSUM 独立确认

在已有 decision 日志上新增置信区间下界驱动的单边 CUSUM：

```text
x_t = ci_lower(I_t)
allowance = 0.20
threshold = 0.03
estimated_ARL0 = 2001
```

开发种子 `20270501–20270510` 回放显示稳定、奖励平移和转移扰动 0 误报，
全局/渐变召回从 90% 提升到 100%。

冻结阈值后在全新种子 `20272701–20272710` 确认：

```text
stable / reward / transition / local: 0 alarms
global flip: 100% recall
gradual flip: 100% recall
pre-change alarms: 0
```

种子 `20272707` 的检测延迟由 1328 降到 1072，其余不晚于单窗方法。这是目前
最强的统计检测正向结果。详见：

- `实验协议_决策CUSUM确认_v1.md`
- `决策CUSUM确认报告_v1.md`
- `results/decision_cusum_confirm_v1/summary.csv`

### KuaiRand 真实尺度 CUSUM 应用

在第三方 KuaiRand block 1 上校准 `ci_lower` CUSUM：

```text
allowance = 0.03
threshold = 0.001
estimated_ARL0 = 1001
```

block 2 使用 10 个新种子独立验证：

```text
stable: 0% alarms
global reward shift: 0% alarms
high-exposure local: 100% recall
low-exposure local: 100% recall
global flip: 100% recall
gradual flip: 0% recall
pre-change alarms: 0
```

定位：

```text
high-exposure precision=0.967, recall=1.000
low-exposure precision=1.000, recall=0.725
global precision=1.000, recall=0.817
```

block 2 自然 30 个转换没有 CUSUM 告警，平均影响 0.0376，平均未决质量 0.1043。
这是真实曝光结构上的半合成已知变化应用，不是在线平台实验。详见
`KuaiRand真实尺度CUSUM应用报告_v1.md`。

### 开源游戏补充准实验

游戏：`flappy-bird-gymnasium==0.4.0`（MIT），12 维结构化状态，2 动作。
依赖固定为 `gymnasium==0.29.1`、`pygame==2.5.2`、
`stable-baselines3==2.7.0`。v2 使用开发种子 `20273311–20273313` 和独立确认
种子 `20273401–20273410`。

确认基线：

```text
training = 200000 PPO steps per seed
mean score = 1.710, minimum seed mean = 1.533
mean P(score >= 1) = 0.977, minimum = 0.900
```

10 个确认种子上的引擎短程动作价值影响：

```text
baseline = 0
cosmetic = 0
gap92 = 0.0370, 95% CI [0.0273, 0.0467]
physics = 0.0411, 95% CI [0.0350, 0.0472]
severe = 0.0793, 95% CI [0.0632, 0.0954]
```

检测确认：

```text
pre-change alarms = 0/10 seeds
gap92 detection = 4/10
physics detection = 10/10
mean physics alarm delay = 0.8 blocks
```

固定与证据驱动联合调度：

```text
fixed final score = 1.2167
adaptive final score = 1.1833
paired difference = -0.0333, 95% CI [-0.4587, 0.3920]
fixed optimizer epoch passes = 108
adaptive optimizer epoch passes = 83.7
mean reduction = 22.5%
```

可写结论：训练增加后 10/10 种子达到能力门槛；外观变化零影响；局部、物理和
严重规则变化呈递增方向；变化前 CUSUM 零误报；physics 检出 10/10；联合调度
减少约 22.5% 的名义 PPO optimizer epoch pass（108→83.7），且未发现显著得分
差异。该数字不是 wall-clock 或总训练计算量。

边界：动作价值是 12 步启发式后续控制代理，不是无限期 Q*；弱 gap92 仅 4/10
检出；未预注册得分非劣效界，不能写正式非劣效通过。详见
`FlappyBird游戏准实验报告_v2.md`，论文第 5.14 节已更新。

### wall-clock 追踪

2026-11-26 增加了逐 rollout 的分项计时：

```text
rollout / GAE / detection / bootstrap / PPO / policy evaluation / total
```

结果：

- 原 `200 bootstrap + 256 interval`：PPO 节省约 0.8–1.5 秒，但监测多出
  7–15 秒，整轮通常比 fixed 慢 24%–56%；
- bootstrap 向量化后保持策略和触发完全一致，但整轮仍偏慢；
- `50 bootstrap + 512 interval` 在 10 个种子上价值非劣效与触发行为通过；
- 并行计时受 CPU 竞争污染，不能使用；
- 完全串行复测中发生一次外部暂停异常，用同 checkpoint 重测后恢复；
- post-hoc 串行敏感性分析显示约 `3.2%` wall-clock 下降，
  95% 区间约 `[-4.50%, -2.01%]`，但未达到预注册 5% 目标。

因此只能写“小幅 wall-clock 收益”，不能写“31%–45% 总训练成本下降”。

### 端到端成本独立确认（2026-12-01）

新增种子 `20274801–20274810`，6 场景、fixed/decision 配对，共 120 次完全串行
运行（单 worker、单 torch 线程、CPU、快速监测 `50 bootstrap / 512 interval`）：

```text
all six scenarios pass 2% value noninferiority
seed-scenario mean wall-clock change = -2.81%
95% CI = [-5.95%, +0.26%]
fixed total = 600.57 s
decision total = 579.49 s
pooled time ratio = -3.51%
5% target passed = false
```

分项平均差（decision - fixed）：

```text
PPO update = -1.138 s
detection = +0.850 s
  bootstrap is a sub-interval of detection = +0.677 s
rollout = -0.063 s
total = -0.351 s
```

PPO 更新节省大于监测开销，因此 direction 为正；但总效应小、区间跨 0，且未达到
5%。运行顺序固定为 fixed 后 decision，仍可能存在顺序效应。不能把成本优化提升
为主贡献。详见 `端到端训练成本确认报告_v1.md` 和
`results/cost_confirm_v1/analysis/cost_summary.json`。

详见：

- `计时与更新成本报告_v1.md`
- `实验协议_计时基准_v1.md`
- `实验协议_快速监测计时复测_v2.md`
- `results/fast_monitor_timing_v2/analysis/wall_clock_aggregate_repeat_sensitivity.json`

### 分层 Beta-Binomial 最小原型

已实现：

- `hierarchical_change_monitor.py`
- `analyze_hierarchical_kuairand.py`
- `run_hierarchical_semisynthetic.py`
- 3 个单元测试

它采用动作全局率 → 上下文长期率 → 日窗口 Beta 后验的经验贝叶斯收缩，不需要
bootstrap。冻结原型参数为：

```text
context_prior_strength = 50
window_prior_strength = 50
posterior_samples = 1000
ranking_margin = 0.005
min_switch_effect = 0.01
delta0 = 0.03
delta1 = 0.15
max_unresolved_mass = 0.20
```

block 1 的 10 种子半合成：

```text
stable false high = 0
global reward shift false high = 0
high-exposure local recall = 10/10
low-exposure local recall = 6/10
global flip recall = 10/10
gradual flip recall = 0/20
```

block 0 未复现：

```text
high-exposure local recall = 6/10
low-exposure local recall = 0/10
global flip recall = 3/10
gradual flip recall = 0/30
all false high = 0
```

两个 block 的自然窗口都是 0 个高影响。该原型目前不接入 PPO，也不能继续在
block 0/1 上调先验挑结果。详见 `分层监测最小原型报告_v1.md`。

### block 2 独立确认（失败）

block 2 三个 split 均通过结构审计，共聚合 15,586,295 次曝光。按
`实验协议_分层监测block2确认_v1.md` 冻结参数运行 10 个新种子：

```text
stable false high = 0
global reward shift false high = 0
high-exposure local recall = 5/10
low-exposure local recall = 3/10
global flip recall = 6/10
gradual flip recall = 1/30
```

召回门槛全部失败。真实 block 2 窗口：

```text
0 high, 20 uncertain, 10 low
mean unresolved mass = 0.1640
```

按协议停止分层监测器接入 PPO，不再在 block 0/1/2 上调先验。详见
`分层监测block2独立确认报告_v1.md`。

### 暂停更新负结果

无界 `decision_hold` 在开发种子 `20271601` 的 global/gradual flip 中把最终
价值从约 27.8 降到约 21.2–21.6。加入最多暂停 4 轮的安全阀后仅恢复到
23.5–23.8，仍明显差于 fixed 和 decision。因此暂停更新路线被否决。

### 预算中性分配负结果

新增 `fixed_base`（每轮 3 epochs）和 `budgeted`（总预算不超过 fixed_base，
low 为 0、uncertain 为 3、high 最多 9）。3 个新开发种子结果：

```text
global flip:  budgeted=21.532, fixed_base=27.674, recovery=0%
gradual flip: budgeted=21.675, fixed_base=27.630, recovery=0%
```

稳定、奖励平移和局部变化没有严重退化，但全局/渐变翻转全部失败。原因是
low 阶段长期 0 epoch，实际平均仅约 1.1 epochs/round，预算没有在变化前使用。

按协议停止该版本，不再调整 low epochs 或预算总额。详见
`预算分配调度开发报告_v1.md`。

## 5. 更新强度消融

关键结论：

- 全局翻转中，fixed3 和 fixed9 都显著差于 fixed6；
- 稳定场景中 fixed9 显著差于 fixed6；
- decision 与 fixed6 的最终价值差大多不显著；
- 动态价值反馈 oracle 会过度更新，不是严格上界；
- 后验固定强度 oracle 与 decision 的均值差仅约 `0.07–0.11`。

详见 `消融与Oracle实验报告.md`。

## 6. Open Bandit 真实数据状态

完整数据规模：

```text
12,357,200 exposures
61,208 clicks
80 actions
2019-11-24 to 2019-11-30
```

真实数据应用尝试：

- 商品级上下文动作模型；
- 商品类别聚类；
- Top-3 集合；
- 区块 bootstrap；
- 安慰剂阈值校准；
- 真实曝光背景下的已知变化注入。

结果：

- 真实窗口基本全部为“不确定”；
- 商品级和类别级半合成实验没有通过已知高影响召回；
- 当前确定性 Top-K 方法不适配 Open Bandit 的低点击率和相近动作价值。

不得把 Open Bandit 结果写成真实应用成功。详细原因：

- `真实数据应用验证总结.md`
- `真实数据半合成实验报告_v1.md`

## 7. 原始数据不随仓库分发

`.gitignore` 排除了：

```text
data/
results/ 中未显式跟踪的原始日志
*.pt
*.trajectory.csv.gz
```

只把最终汇总 CSV 和论文图强制加入 Git。

### Open Bandit 小样例

```bash
python download_open_bandit_sample.py
python audit_open_bandit.py --root data/open_bandit/sample
```

### Open Bandit 完整 BTS/All

```bash
python download_open_bandit_full.py
python audit_open_bandit_full.py
```

完整文件约 6 GB。下载来源是官方 Hugging Face 镜像，目标大小：

```text
6321017454 bytes
```

### Open Bandit 聚合数据

商品级第二版：

```bash
python build_open_bandit_application.py \
  --output-dir data/open_bandit/application_v2 \
  --context-clusters 8 --top-actions 10 --positions all
```

商品类别版：

```bash
python build_open_bandit_application.py \
  --item-context data/open_bandit/full/item_context.csv \
  --output-dir data/open_bandit/application_categories \
  --context-clusters 8 --action-clusters 5 --positions all
```

## 8. KuaiRand 第三方处理版

当前实际数据源：

```text
Hugging Face dataset: salmon1802/KuaiRand
处理路径: KuaiRand_Video_Action
镜像 endpoint: https://hf-mirror.com
license: apache-2.0
```

这不是官方 KuaiRand-Pure 原始包。论文必须写“基于 KuaiRand 的第三方处理版”。

已下载：

```text
block 0:
  train/data, train/user_info, train/item_info
  valid/data, valid/user_info, valid/item_info
  test/data, test/user_info, test/item_info

block 1:
  与 block 0 相同的 9 个配对分片
```

本地位置：

```text
data/kuairand/hf_sample/
data/kuairand/hf_metadata/
data/kuairand/application_v1/
data/kuairand/application_v2/
data/kuairand/application_v2_block1/
```

未来若要继续使用未下载的 block，可直接运行：

```bash
python download_kuairand_hf_sample.py \
  --splits train valid test --block <BLOCK_ID> --include-metadata
```

### 关键数据审计

block 1：

```text
train rows = 7,925,129 users = 852 click = 0.3845 long_view = 0.2665
valid rows = 4,227,822 users = 3,350 click = 0.3781 long_view = 0.2588
test  rows = 4,140,341 users = 3,317 click = 0.3729 long_view = 0.2557
```

三个 split 均满足：

- `seq_len` 无越界；
- 事件 item 与 `full_item_seq[seq_len]` 完全一致；
- 反馈标签组合与 `full_action_seq[seq_len]` 完全一致；
- 用户历史时间戳无不单调。

### 真实应用结果

block 1 的 6 上下文 × Top-1 独立实验：

```text
31 daily windows, 30 transitions
0 high, 0 low, 30 uncertain
mean impact = 0.0770
max point impact = 0.2018
mean unresolved mass = 0.0913
```

真实窗口存在短期候选变化，但 bootstrap 下界为 0，不能写成确认性变化。

block 1 Top-1 半合成：

```text
high-exposure local: 10/10 recall, delay = 0
global flip:         10/10 recall, delay = 0
low-exposure local:  2/10 recall
gradual flip:        0/20 recall
stable:              0/300 high
global reward shift: 0/300 high
all false high:      0/1800
```

最稳妥的 KuaiRand 结论：

> 在真实曝光结构和高覆盖已知变化下，长播率决定的最优动作变化可被即时确认，
> 且稳定或统一奖励平移不会误报；真实自然窗口、低曝光局部变化和渐变变化仍是
> 未通过确认的边界结果。

关键产物：

- `KuaiRand真实数据实验协议_v1.md`
- `KuaiRand真实数据实验协议_v2.md`
- `KuaiRand真实数据应用报告_v1.md`
- `results/kuairand_block1_audit.json`
- `results/kuairand_top1_block1/`
- `results/kuairand_semisynthetic_top1_block1/`
- `results/kuairand_summary_figures/`

### 官方 KuaiRand-Pure（已取得）

- <https://kuairand.com/>
- <https://github.com/chongminggao/KuaiRand>
- <https://zenodo.org/records/10439422>

目标文件：

```text
KuaiRand-Pure.tar.gz
MD5: 0820331067a3784d9691136f772b35a7
```

2026-11-24 尝试时官方源返回 500/502，镜像返回 429。

2026-11-26 已从 Zenodo 成功下载并校验：

```text
archive bytes = 47,432,272
MD5 = 0820331067a3784d9691136f772b35a7
path = data/kuairand/pure/KuaiRand-Pure.tar.gz
```

解压后日志规模：

```text
random 2022-04-22..05-08: 1,186,059 rows, 27,285 users, 7,583 videos
standard 2022-04-09..04-21: 1,141,112 rows, 26,210 users, 7,538 videos
standard 2022-04-22..05-08: 295,497 rows, 25,877 users, 6,618 videos
```

随机日志 `is_rand=1` 为 1,186,059 条，标准日志 `is_rand=0`。该数据具备
已知随机曝光干预、时间戳、用户/视频特征和 12 类反馈，可作为第三优先真实
应用数据。审计产物：

- `audit_kuairand_pure.py`
- `results/kuairand_pure_audit.json`
- `build_kuairand_pure_application.py`
- `audit_kuairand_pure_intervention.py`
- `results/kuairand_pure_intervention_audit/`
- `KuaiRandPure已知干预数据审计报告_v1.md`

官方干预审计的关键约束：

```text
tab=1:     standard=223,513, random=1,178,025
tab=0:     standard=28,074,  random=0
tab=4:     standard=17,641,  random=0
tab=other: standard=26,269,  random=8,034
```

随机曝光几乎只出现在 `tab=1`，因此总体随机/标准比较会被页面组成严重混杂。
后续主分析必须限定在 `tab=1` 的四个用户活跃度上下文中，`tab=other` 只作
敏感性分析。

### 官方 Pure 随机曝光静态干预确认

在共同支持的 `tab=1` 四上下文中执行 `is_rand=1` vs `0`：

```text
full impact = 0.9305, high, 3/4 contexts changed
early impact = 0.9769, high, 3/4 contexts changed
late impact = 0.9213, high, 3/4 contexts changed
placebo high-impact = 0 / 200
```

变化的上下文均从 `tag_3` 切换到 `tag_9`。这是真实随机曝光干预导致的决策
结构变化证据。不能说 tag_9 业务更优，也不能据此估计标准策略收益。

关键产物：

- `实验协议_KuaiRandPure静态干预确认_v1.md`
- `KuaiRandPure静态干预确认报告_v1.md`
- `analyze_kuairand_pure_intervention_effect.py`
- `results/kuairand_pure_intervention_effect/summary.json`

### 官方 Pure 时间 CUSUM 边界结果

v1 错误地从半天日志 04-09 开始，首个转换出现假告警。v2 改用完整日
04-10 至 05-08，共 29 天，并在 04-10 至 04-21 上校准：

```text
threshold = 0.001
estimated ARL0 = 1001
```

真实时间序列：

```text
mean impact = 0.0301
max impact = 0.2056
max ci_lower = 0
high evidence transitions = 0
mean unresolved mass = 0.4794
CUSUM triggers = 0
```

因此 04-22 平台干预没有被日级 CUSUM 检出。原因是日窗口支持不足且干预是持续
混合曝光机制，而不是单个清晰动作翻转。静态同期 `is_rand` 对比仍是主要真实
数据正向证据。不要调窗口或阈值追求时间 CUSUM 正结果。详见
`KuaiRandPure时间CUSUM边界报告_v1.md`。

## 9. 新电脑启动步骤

```bash
git clone git@github.com:Ali-ling/thesis.git
cd thesis
python -m pip install -r requirements-ppo.txt
python -m pip install -r requirements-analysis.txt
python -m pip install -r requirements-game-quasi.txt
```

先阅读：

1. `AGENTS.md`
2. `AGENT_HANDOFF.md`
3. `实验协议_v3.md`
4. `正式实验报告_v1.md`
5. `真实数据应用验证总结.md`
6. `KuaiRand真实数据实验协议_v1.md`
7. `KuaiRand真实数据实验协议_v2.md`
8. `KuaiRand真实数据应用报告_v1.md`
9. `实验协议_非劣效确认_v1.md`
10. `非劣效确认报告_v1.md`
11. `分层监测最小原型报告_v1.md`
12. `分层监测block2独立确认报告_v1.md`
13. `预算分配调度开发报告_v1.md`
14. `实验协议_决策CUSUM确认_v1.md`
15. `决策CUSUM确认报告_v1.md`
16. `实验协议_KuaiRand真实监测应用_v1.md`
17. `KuaiRand真实尺度CUSUM应用报告_v1.md`
18. `KuaiRandPure已知干预数据审计报告_v1.md`
19. `实验协议_KuaiRandPure静态干预确认_v1.md`
20. `KuaiRandPure静态干预确认报告_v1.md`
21. `实验协议_KuaiRandPure时间CUSUM确认_v1.md`
22. `实验协议_KuaiRandPure时间CUSUM确认_v2.md`
23. `KuaiRandPure时间CUSUM边界报告_v1.md`
24. `论文结果总表_v1.md`
25. `论文图表清单_v1.md`
26. `论文结果章节草稿_v1.md`
27. `论文完整稿_v2.md`
28. `FlappyBird游戏准实验报告_v2.md`
29. `论文方法来源与引用映射_v1.md`
30. `端到端训练成本确认报告_v1.md`

验证测试：

```bash
python -m unittest -v test_decision_detector.py test_update_scheduler.py test_ppo_arena.py test_run_arena_experiments.py test_calibrate_ppo_budget.py test_analyze_formal_results.py test_analyze_critic_reset.py
python -m unittest -v test_kuairand_application.py
python -m unittest -v test_open_bandit_topk.py
```

KuaiRand 测试可与主测试一起运行；Open Bandit 测试应单独运行。

## 10. 推荐下一步

优先级 1：

- 以 `论文完整稿_v2.md` 为主文件，逐章核对事实、统计口径和行文；
- `论文完整稿_v2.md` 含 32 篇参考文献，正文引用覆盖 [1]–[32]；
- 按 `论文方法来源与引用映射_v1.md` 校对正文引用，禁止把组合方法归给单篇论文；
- 以 `论文结果总表_v1.md` 为唯一结果口径，停止新增实验；
- 按 `论文结果章节草稿_v1.md` 完成第 4/5/6 章正文；
- 按 `论文图表清单_v1.md` 固定主文表格和附录表；
- 统一结论为“2% 价值容差内约 31%–45% PPO epoch 下降”，不写最终回报提升；
- 官方 Pure 随机曝光静态干预作为真实数据主正向证据；
- 第三方 KuaiRand 真实尺度 CUSUM 作为外部有效性验证；
- 所有失败调度器和日级时间 CUSUM 作为适用边界。

优先级 2：

- 完成参考文献、方法公式符号表和实验参数统一；
- 把 wall-clock 结果降级为工程边界，不进入主贡献；
- 以 `端到端训练成本确认报告_v1.md` 的 10 种子串行结果为准；旧 3.2% 仅保留为历史
  post-hoc 敏感性分析；
- 将 Open Bandit、hierarchical 和 budgeted 失败整理成附录；
- 检查所有图表的样本量、置信区间和数据来源标注。

优先级 3：

- 只有在导师明确要求业务收益时，才考虑新增带标准策略 propensity 的数据；
- 当前论文不因缺少完整 OPE 而阻塞；
- 不把 KuaiRand 条件率变化解释成 PPO 回报提升。

## 11. 当前禁止事项

- 不要删除 Open Bandit 负结果；
- 不要根据正式测试结果重新选择窗口或阈值；
- 不要在 block 0/1 上继续调 Top-K、动作数、窗口或置信阈值后冒充确认性结果；
- 不要用 `20270501–20270510` 作为新方法确认性实验种子；
- 不要用 `20271701–20271720` 再做参数选择；它们已经用于非劣效确认；
- 不要把半合成结果称为真实在线实验；
- 不要把第三方 KuaiRand 镜像写成官方 KuaiRand-Pure；
- 不要提交原始数据或大模型文件。

## 12. Critic 可塑性恢复开发实验（2026-12-01）

为提升方法的机制层次，新增独立开发实验
`decision_critic_reset`。它不替代原 epoch 调度，也不修改既有确认结果。

冻结设计：

```text
development seeds = 20275101-20275105
pretrain_timesteps = 12000
online_timesteps = 60000
change_step = 20000
critic_reset_fraction = 0.5
trigger = non-high -> high edge only
```

最小实现只软重置 critic 输出头并清空其 Adam 状态，actor 和共享 backbone
不变。新参数来自私有 generator，不得推进全局 PyTorch RNG。两次中止运行的
原因和目录已记录在 `实验协议_critic可塑性恢复_v1.md`：

```text
results/critic_reset_dev_v1_aborted_rng/
results/critic_reset_dev_v1_aborted_repeated_high/
```

正式开发结果：

```text
stable/reward/local reset events = 0
global reset events = 5/5
gradual reset events = 5/5
global final value vs decision = -0.095%
gradual final value vs decision = -0.414%
global 95% recovery delay increase = 3788.8 steps
gradual 95% recovery delay increase = 4249.6 steps
go/no-go passed = false
```

该版本已按协议停止，不进入 10 种子确认，不调整 alpha、重置层或触发规则。
详细结果见：

- `Critic可塑性恢复开发报告_v1.md`
- `results/critic_reset_dev_v1/analysis/gate_evaluation.json`
- `results/critic_reset_dev_v1/analysis/paired_contrasts.csv`
- `results/critic_reset_dev_v1/analysis/critic_reset_development.png`

论文完整稿已增加方法、结果、摘要、讨论和结论中的对应负结果。参考文献已扩展
到 51 篇，正文编号 [1]-[51] 均有引用。当前下一步不是继续调 critic reset，
而是完成全文口径、图表、引用格式和答辩材料；若导师明确要求继续研究适应机制，
应在新的独立协议下优先测试近期样本权重/replay 或 Adam 局部时间，不能复用
本实验的开发种子。

## 13. 复旦大学硕士论文 LaTeX 工程（2026-12-01）

已基于 `fduMath_thesis-main` 模板新建独立工程：

```text
thesis_fdu_master/
```

关键配置：

```text
\documentclass[type=master,twoside]{fduthesis}
degree = professional
major = 应用统计
```

论文已拆分为摘要、符号表、6 章正文、4 个附录和 50 项 `references.bib`。
编译使用：

```powershell
cd thesis_fdu_master
latexmk -C main.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
```

当前 `main.pdf` 为 A4、87 页；51 篇文献全部由 Biber 处理，最终日志无
overfull box、未定义引用或空参考文献。封面为“硕士学位论文（专业学位）”。
第 3.10 节已正式给出滞回证据路由状态机，附录 A 增加对应算法 4；中英文摘要
置于目录之前，正文贡献结构已收束为五项。

论文已完成章节重构：第 3 章统一为“决策相关变化检验与证据映射方法”，第 4 章
统一承载有限状态数值实验和开源游戏高保真数值实验，第 5 章只保留 KuaiRand、
KuaiRand-Pure 和 Open Bandit 等真实推荐数据应用。游戏内容通过
`contents/chapter4_game.tex` 引入，不再与真实数据混章。

交付时以 `thesis_fdu_master/` 下的 LaTeX 源码和 `main.pdf` 为最终版本；
`论文完整稿_v2.md` 是较早的 Markdown 工作稿，只用于内容追溯。若在另一台
电脑继续修改，应先以 `thesis_fdu_master/contents/` 为正文事实来源，并重新
编译核对，不要直接从旧 Markdown 反向覆盖 LaTeX。
作者已填写为黄宗悍，英文作者为 Huang Zonghan；导师为张淑芹；学号为
2521010036。

原始模板目录 `fduMath_thesis-main/` 不应修改；后续论文正文修改在
`thesis_fdu_master/contents/` 中进行。LaTeX PDF、源码、图和 BibTeX 需要同步
提交；辅助文件由该目录 `.gitignore` 排除。

## 14. 决策定位局部优化开发实验（2026-12-01）

为解决“只调整全局 epoch 过粗”的问题，新增状态级 actor 加权和未翻转状态
KL 锚定。局部方法与同预算随机局部方法都固定 6 epochs。

### v1

```text
development seeds = 20276101-20276105
trigger = aggregate high evidence only
local_flip local-target updates = 0
global local-random final gain = +0.53%
gradual local-random final gain = -0.07%
all checks passed = false
```

v1 的失败原因是全局 high 阈值与局部状态定位错位，不是局部加权完全等价。

### v2

```text
development seeds = 20277101-20277105
trigger = any confirmed flip, impact >= 0.20,
          unresolved mass <= 0.20
local_flip local-target updates = 2.6
local_flip local-random final gain = -0.11%
global_flip local-random final gain = +0.12%
gradual_flip local-random final gain = 0.00%
all checks passed = false
```

v2 已真实执行局部更新，但没有超过随机局部对照。两个版本均停止，不进入确认，
不调整 beta 或 anchor。详细结果：

- `实验协议_决策局部优化_v1.md`
- `实验协议_决策局部优化_v2.md`
- `决策局部优化开发报告_v1.md`
- `决策局部优化开发报告_v2.md`
- `results/local_adaptation_dev_v1/analysis/gate_evaluation.json`
- `results/local_adaptation_dev_v2/analysis/gate_evaluation.json`

该负结果应在论文中作为“已经尝试比 epoch 更细粒度的定位更新，但当前低成本
环境没有性能收益空间”的证据，不能隐藏，也不能把随机局部对照删除后重报。

## 15. 证据驱动的状态级信赖域实验（2026-12-02）

新增 `decision_state_trust` / `random_state_trust`。检测器现在从 bootstrap
重抽样中保存每个状态的翻转频率，并计算单侧 Wilson 置信下界。actor 使用
状态置信度权重和逐状态 KL 预算；PPO 使用 primal-dual 罚函数，critic 不 reset。

开发种子：

```text
20278101-20278105
```

结果：

```text
local_flip  state-trust vs random final = +0.32%
global_flip state-trust vs random final = +0.64%
gradual_flip state-trust vs fixed final = -1.57%
all checks passed = false
```

未达到“至少一个变化场景 +2% 最终价值或恢复时间改善 10%”的冻结门槛，且
trust violation 控制未通过。停止，不进入确认，不调整 KL 跨度、dual learning
rate 或罚函数系数。

关键产物：

- `实验协议_证据状态信赖域_v1.md`
- `证据状态信赖域开发报告_v1.md`
- `results/state_trust_dev_v1/analysis/gate_evaluation.json`
- `results/state_trust_dev_v1/analysis/paired_contrasts.csv`

论文正文不再展开这些低收益探索；只在附录表中压缩记录，避免稀释主结论。

## 16. Flappy Bird 证据路由残差实验（2026-12-02）

新增独立 v3 开发实验，不再只调整 PPO epoch，而是保留原冻结 action head，
用零初始化残差适配器承载 physics 版本更新：

```text
base seeds       = 20278801-20278803
adaptation seeds = 20278901-20278903
```

基础策略全部通过能力门槛，baseline mean score 为 1.700、1.833、1.700。
三种子结果：

```text
fixed physics mean             = 1.556
decision residual physics mean = 1.489
random residual physics mean   = 1.556

fixed baseline retention       = 0.551
decision baseline retention    = 1.000
random baseline retention      = 1.000

decision - random              = -0.067
decision - fixed               = -0.067
all frozen checks passed       = false
```

可保留的正向机制结论：

> 零初始化任务残差头与冻结原策略头可以在不损失原环境能力的情况下，
> 为变化后的环境提供独立更新容量。

但本次不能解释成“决策证据无效”，因为运行后发现：

- decision/random 的局部梯度步数分别为 `120 vs 100`、
  `120 vs 120`、`80 vs 120`，未满足同预算要求；
- decision 的局部教师目标一致率始终为 0，20 步 Adam 更新没有真正
  将目标动作翻转到教师动作；
- physics 决策翻转比例仅约 3%-7%，`unresolved_mass` 常为 68%-96%，
  决策相关变化较稀疏。

因此 v3 只能说明双头隔离解决了遗忘，当前局部校准实现未有效执行。
不调残差宽度、学习率、局部步数、anchor 或目标阈值重报同一批结果，
也不进入确认。Flappy Bird 足以诊断稳定性与可塑性矛盾，但不足以单独
证明算法级优势。详细结果见 `FlappyBird证据路由开发报告_v3.md`。

产物：

- `实验协议_FlappyBird证据路由_v3.md`
- `flappy_evidence_routing_v3.py`
- `analyze_flappy_evidence_routing_v3.py`
- `test_flappy_evidence_routing_v3.py`
- `results/flappy_evidence_routing_v3/`

模型目录 `.external/flappy_v3_evidence_models/` 和
`.external/flappy_v3_evidence_adapt/` 不进入 Git。

## 17. Flappy v4 与复杂环境探测（2026-12-02）

v4 使用全新种子 `20279201-20279203` / `20279301-20279303`，在更强的
Flappy `strong_a` 上固定每个 block 使用 32 个目标、200 步局部梯度。
结果：

```text
fixed target mean             = 1.173
decision residual target mean = 0.520
random residual target mean   = 0.387

decision - random             = +0.133
95% CI                        = [-0.336, +0.603]
decision - fixed              = -0.653
baseline retention            = 1.000 for both residual methods
exact local budget            = true
all frozen checks passed      = false
```

decision 相对 random 有方向性正向信号，2/3 种子为正，局部教师一致率
从约 0.807 提升到 0.901，但效应未达到冻结的 0.25 门槛，且仍显著慢于
fixed。因此只能作为机制方向性证据，不进入确认，不写入论文主正向结论。
详细结果见 `FlappyBird证据路由开发报告_v4.md`。

复杂环境可行性探测也已完成：

- BipedalWalker 30k/100k 的平均回报为 -62.47/-104.80，没有学会行走；
- LunarLanderContinuous 100k 和 LunarLander discrete 200k 均未学会着陆；
- 新增 32 状态、2 动作、4 上下文块的已知真值 `arena_protocol_32.json`；
- 局部/全局奖励翻转恢复过快；
- 纯 transition shift 有 headroom，但 oracle epoch 调度反而更差；
- `hybrid_shift` 中 fixed 和 state-trust 均恢复至约 12.49/12.50，
  无法拉开差距。

因此“更大的环境”没有自动解决算法比较问题。不要继续在 BipedalWalker、
LunarLander 或当前 32 状态 pilot 上追加调参。详细边界见
`复杂环境可行性探测报告_v1.md`。

新增代码与协议：

- `实验协议_FlappyBird证据路由_v4.md`
- `flappy_evidence_routing_v4.py`
- `analyze_flappy_evidence_routing_v4.py`
- `calibrate_flappy_versions_v4.py`
- `bipedal_walker_probe.py`
- `lunar_lander_probe.py`
- `build_arena32_protocol.py`
- `arena_protocol_32.json`
- `test_larger_arena.py`

## 18. Flappy v5 隔离完整任务策略（2026-12-02）

为消除 v4 的残差头容量瓶颈，v5 使用全新种子
`20279601-20279603` / `20279701-20279703`：

- 冻结完整 baseline policy；
- 从同一 checkpoint 复制完整 task policy；
- task policy 执行与 fixed 相同的 PPO；
- decision/random 再对完整 actor MLP + action head 做固定预算局部校准。

结果：

```text
fixed mean                   = 1.140
decision isolated mean       = 0.080
random isolated mean         = 0.153

fixed baseline retention     = 0.382
decision baseline retention  = 1.000
random baseline retention    = 1.000

decision - random            = -0.073
decision - fixed             = -1.060
all frozen checks passed     = false
```

局部目标和梯度预算保持一致，decision 教师一致率从约 0.842 提高到 0.891，
但两种局部方法都把 task policy 打坏。因此：

- 完整 task-policy 副本可以精确保留 baseline；
- 在完整 actor 上做短目标拟合会产生严重过拟合；
- 本轮既不能证明 decision 目标优越，也不能作为干净负证据；
- 高容量与强局部校准不能简单组合。

不调 v5 学习率、步数、校准层或 anchor。下一步应拆成 v6 两个问题：
先验证无局部校准的完整隔离 task policy 是否与 fixed 等价，再测试只作用于
低秩/受限适配器的局部更新。详见 `FlappyBird隔离任务策略开发报告_v5.md`。

## 19. Flappy v6 隔离策略与 rank-4 证据适配（2026-12-02）

v6 使用全新种子 `20279801-20279803` / `20279901-20279903`，先为每个 seed
训练一个共享 task checkpoint，再由 fixed、isolated、decision_lora、
random_lora 共用。

结果：

```text
fixed mean              = 0.667
isolated mean           = 0.667
decision_lora mean      = 0.487
random_lora mean        = 0.687

fixed baseline retention    = 0.750
isolated baseline retention = 1.000
decision baseline retention = 1.000
random baseline retention   = 1.000

decision - random = -0.200
decision - fixed  = -0.180
all frozen checks passed = false
```

clean positive mechanism:

> 共用同一 task checkpoint 时，隔离 baseline 路由不改变任务成绩，
> 同时把三个种子的 baseline 保留率从 fixed 的平均 0.750 提高到 1.000。

rank-4 适配器避免了 v5 的全 actor 灾难性破坏，教师一致率也上升到平均
约 0.917/最终轮约 0.958，但 decision 相对 random 只有 1/3 种子为正。
因此当前不能声称决策冲突状态的局部优先级稳定优于随机状态。

不调 v6 rank、学习率、步数、anchor 或目标数。可写入论文的结论只有
“安全隔离与非劣适应”，决策优先级仍是边界/负结果。详见
`FlappyBird低秩证据适配开发报告_v6.md`。

## 20. Flappy v7 证据路由切换（2026-12-02）

v7 使用全新种子 `20280401-20280403` / `20280501-20280503`，非平稳流为
4 baseline blocks -> 4 `strong_a` blocks -> 4 baseline blocks。

三种子最终 `strong_a` 平均成绩：

```text
base only         = 0.360
fixed shared      = 0.400
isolated oracle   = 0.893
isolated decision = 0.407
```

baseline 最终保留率：

```text
fixed shared      = 0.988
isolated oracle   = 1.000
isolated decision = 1.000
```

fixed 在最后四个 baseline blocks 中重新适应了原环境，因此最终 baseline
均值接近 1；真正损失的是重新适应 baseline 后对 `strong_a` 的任务能力。
oracle 隔离同时保留两套策略。

证据路由：

```text
switch positions:
  20280501: [5, 7, 8, 9]
  20280502: [5, 9]
  20280503: [5, 9]

entry delays   = [1, 1, 1]
reversion delay = [0, 1, 1]
pre-change task routes = 0
```

正向：

- oracle 比 fixed 的 `strong_a` 高 0.493，baseline 保留率仍为 1.000；
- 证据路由无变化前误切换，进入/退出延迟最多 1 block；
- 多环境往返时，隔离路由明显减少任务能力挤出。

失败：

- decision 只达到 fixed 水平并明显低于 oracle；
- seed 20280501 因证据短暂跌破 0.025 出现路由抖动；
- v7 的门槛未通过，因为 fixed 最终 baseline 保留率没有低于 0.90，
  且 decision 与 oracle 差距过大。

不调 v7 阈值、block 长度或学习率。若继续，只能新建 v8，并预先冻结
高进入阈值、低退出阈值、最少保持 block 数及完整因果路由链。详见
`FlappyBird证据路由切换开发报告_v7.md`。

## 21. Flappy v8 滞回路由开发实验（2026-12-02）

v8 使用全新种子 `20280601-20280603` / `20280701-20280703`，固定：

```text
entry_threshold = 0.025
exit_threshold = 0.015
minimum_dwell_blocks = 2
```

非平稳流为 4 baseline -> 4 `strong_a` -> 4 baseline blocks。结果：

```text
base only target         = 0.380
fixed shared target      = 0.447
isolated oracle target   = 1.020
isolated hysteresis target = 0.680

fixed baseline retention = 1.015
oracle baseline retention = 1.000
hysteresis baseline retention = 1.000
```

三个种子的切换位置全部严格为 `[5, 9]`：

- entry delay = 1 block；
- reversion delay = 1 block；
- pre-change task routes = 0；
- switch count = 2；
- 无路由抖动；
- hysteresis 平均目标高于 fixed 0.233、高于 base-only 0.300。

全部冻结开发门槛通过。这是当前游戏补充实验中最强的正向算法结果：

> 滞回证据路由能在受控多版本往返流中稳定切换 base/task policy，
> 保持原环境能力，并保留变化环境下的独立 task policy。

该结果仅限开发阶段。下一步必须使用全新 10-seed 独立确认，且保持 v8
阈值、dwell、PPO 预算和评价协议不变。不得复用 v8 种子做参数选择。
详见 `FlappyBird滞回路由开发报告_v8.md`。

## 22. Flappy v8 滞回路由 10-seed 独立确认（2026-12-02）

使用全新确认种子 `20280801-20280810` / `20280901-20280910`，保持 v8
全部参数不变。确认结果：

```text
base only target         = 0.324
fixed shared target      = 0.304
isolated oracle target   = 1.212
isolated hysteresis target = 0.958

hysteresis - base only   = +0.634
95% CI                   = [0.314, 0.954]

hysteresis - fixed       = +0.654
95% CI                   = [0.312, 0.996]

hysteresis - oracle      = -0.254
95% CI                   = [-0.573, +0.065]

base retention           = 1.000
fixed retention          = 0.9996
oracle retention         = 1.000
hysteresis retention     = 1.000
```

逐 seed：

```text
hysteresis > base only = 10/10
hysteresis >= fixed    = 10/10
switch positions       = [5,9] for 10/10 seeds
pre-change task routes = 0
exactly two switches   = 10/10
```

全部预注册确认门槛通过。这是一个确认性的补充游戏结果，但仍受边界约束：
证据使用受控 current-version teacher rules，不是未知变化类型的完整在线
检测器，也不代表业务收益。

该机制停止继续调参。下一步转入论文整合，将确认结果作为补充算法验证，
与有限状态 CUSUM、PPO 非劣效和 KuaiRand 真实数据证据分开陈述。详见
`FlappyBird滞回路由确认报告_v1.md`。
