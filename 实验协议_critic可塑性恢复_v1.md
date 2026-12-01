# 实验协议：决策证据驱动的 Critic 可塑性恢复（v1）

> 冻结日期：2026-12-01  
> 实验性质：独立开发实验  
> 当前阶段：只运行开发种子；开发门槛通过后才允许建立独立确认协议

## 1. 研究问题

已有主实验将决策证据映射为 PPO 每轮 rollout 的 3/6/9 个优化 epoch。
该映射已经通过价值非劣效确认，但增加 epoch 对最终价值的边际收益有限。
本实验检验一个不同的适应机制：

> 当决策证据达到高水平时，除增加 PPO epoch 外，恢复 critic 输出头的
> 可塑性，能否改善环境变化后的价值恢复？

本实验不修改 PPO 裁剪目标、actor 结构、环境交互预算、检测阈值或三档
epoch 映射。评论家输出 \(V(s)\) 是状态价值估计，不是 \(Q^*(s,a)\) 或
\(Q^\pi(s,a)\)。

## 2. 与既有实验的隔离

本实验使用全新种子：

```text
development seeds = 20275101, 20275102, 20275103, 20275104, 20275105
confirmation seeds = 尚未启用；仅在开发门槛通过后另行冻结
```

不得复用以下任何种子或在其结果上重新选择参数：

```text
主实验:             20270501-20270510
非劣效确认:         20271701-20271720
决策 CUSUM 确认:    20272701-20272710
端到端成本确认:     20274801-20274810
Flappy Bird 开发:   20273311-20273313
Flappy Bird 确认:   20273401-20273410
```

既有检测器阈值不重新校准。无界暂停、预算分配和分层监测均不纳入本实验。

## 3. 比较方法

每个开发种子先在稳定环境中预训练一个 checkpoint，三种方法加载完全相同
的初始策略：

1. `fixed`：每轮固定 6 个 PPO epoch；
2. `decision`：按既有低/不确定/高证据执行 3/6/9 个 epoch；
3. `decision_critic_reset`：前两项决策行为不变；仅当一次新的检测结果达到
   `high` 时，先对 critic 输出头执行一次冻结强度的 soft reset，再执行该轮
   PPO 更新。

“一次新的高证据事件”定义为当前轮实际运行了检测，检测结果为 `high`，且
前一次实际检测结果不是 `high`。滚动窗口在持续高证据期间会重复报告
`high`，这些重复报告只维持 9 个 epoch，不重复 reset critic。只有证据先
离开高等级并再次进入高等级时，才视为新的高证据事件。

## 4. Critic soft reset

令 critic 输出头参数为 \(\phi\)，新初始化参数为 \(\phi_0\)，冻结混合权重
为 \(\alpha=0.5\)：

$$
\phi \leftarrow (1-\alpha)\phi+\alpha\phi_0.
$$

同时执行：

- 只重置 `critic` 线性输出头的权重和偏置；
- 清空该输出头参数的 Adam 状态；
- 不修改 actor 输出头；
- 不修改共享 backbone；
- 不改变学习率、裁剪系数、熵系数或 PPO epoch。

该设计的目的是引入有限的新价值拟合能力，同时避免完整网络重置导致策略
立即失效。`alpha=0.5` 在本实验全部开发与确认阶段保持不变。

新 critic 头参数由私有随机数生成器产生，不能推进 PyTorch 全局随机数状态。
否则 reset 组会从重置时点开始使用与 decision 组不同的动作采样序列，使
“重置机制”和“随机轨迹差异”发生混杂。实现单元测试必须验证：reset 前后
全局 RNG 状态逐位一致、actor 与 backbone 参数逐位一致、critic Adam 状态
被清空。

选择输出头而非完整 critic 网络，是因为当前有限状态模型共享 backbone，
完整重置会同时破坏 actor 使用的状态表示，使 actor 与 critic 的效应无法
分离。该限制将在论文中明确说明。

## 5. 环境与训练参数

```text
pretrain_timesteps = 12000
online_timesteps = 60000
change_step = 20000
rollout_steps = 256
standard_epochs = 6
base_epochs = 3
strong_epochs = 9
minibatch_size = 64
learning_rate = 0.0003
gamma = 0.92
gae_lambda = 0.95
clip_range = 0.20
value_coef = 0.5
entropy_coef = 0.02
hidden_size = 64
monitor_window = 1500
monitor_interval = 256
monitor_min_visits = 2
bootstrap_samples = 200
bootstrap_block_length = 10
critic_reset_fraction = 0.5
```

开发场景：

```text
stable
reward_shift
local_flip
global_flip
gradual_flip
```

`transition_shift` 不进入本轮开发实验，以控制种子和计算量。若开发方法有效，
确认阶段再预先冻结是否加入该场景。

## 6. 评价指标

主要指标：

- 变化前精确策略价值；
- 变化后最低精确策略价值；
- 最终精确策略价值；
- 达到变化前价值 95% 的恢复步数；
- `decision_critic_reset - decision` 的配对最终价值差；
- critic reset 次数及其耗时。

诊断指标：

- PPO 优化 epoch；
- value loss；
- critic 输出头梯度范数；
- critic 输出头参数范数；
- detection、bootstrap、PPO 和总 wall-clock 分项。

本实验不计算“dormant critic 比例”。当前 critic 只有一个标量输出单元，
直接套用深度网络 dormant-neuron 指标没有统计意义。

## 7. 开发阶段 go/no-go 门槛

开发实验只用于判断是否值得开展独立确认，不用于确认性推断。

同时满足以下条件才可进入确认阶段：

1. 在 `global_flip` 或 `gradual_flip` 中，`decision_critic_reset` 相对
   `decision` 的平均最终价值至少提高 `2%`；
2. 同一提升场景中，变化后最低价值或 95% 恢复步数至少有一项方向改善；
3. 任一其他场景的最终价值相对 `decision` 的平均损失不超过 `2%`；
4. `stable` 和 `reward_shift` 中 reset 次数为 0；
5. reset 分项耗时被完整记录，不能将 epoch 数变化解释为 wall-clock 变化。

上述四个数值门槛在查看开发结果前冻结。未通过时停止该版本，不通过调整
重置层、混合比例、触发阈值或场景集合来挽救结果。

若开发门槛通过，确认阶段必须使用全新 10 个种子、原样冻结本协议参数，
并使用配对区间和预先规定的非劣效界分析。开发种子的结果不能并入确认样本。

## 8. 预期边界

可能出现的负结果包括：

- 8 状态 critic 太小，未观察到明显可塑性损失；
- reset 暂时破坏价值基线并延长恢复；
- 高证据只出现一次，reset 的收益无法抵消短期扰动；
- 共享 backbone 中已有表示仍然限制 critic 重新拟合；
- 最终价值没有提高，但恢复速度或最低价值改善。

以上结果均需原样报告。不能把“机制在文献中有效”当作本实验已获正向结果。

## 9. 运行命令

开发实验的冻结命令为：

```powershell
python run_arena_experiments.py `
  --scenarios stable reward_shift local_flip global_flip gradual_flip `
  --methods fixed decision decision_critic_reset `
  --seed-start 20275101 --seed-count 5 `
  --pretrain-timesteps 12000 --online-timesteps 60000 `
  --change-step 20000 --rollout-steps 256 `
  --update-epochs 6 --base-epochs 3 --strong-epochs 9 `
  --monitor-window 1500 --monitor-interval 256 `
  --bootstrap-samples 200 --bootstrap-block-length 10 `
  --critic-reset-fraction 0.5 --workers 4 --torch-threads 1 `
  --output-dir results/critic_reset_dev_v1
```

该运行仅用于开发判断，不用于确认性推断。运行产物保存到：

```text
results/critic_reset_dev_v1/
```

原始日志和 checkpoint 不提交到 Git；只提交汇总 CSV、图和报告。

## 10. 实现审计记录

首次启动在查看任何完整五种子结果前停止。初步实现使用全局 PyTorch RNG
重新初始化 critic 头，会同时改变后续动作采样。该部分运行保存为
`results/critic_reset_dev_v1_aborted_rng/`，不进入分析。

第二次启动同样在查看 global/gradual 结果前停止。当时每次滚动检测报告
`high` 都会 reset，可能使持续高证据阶段的 critic 反复清零。冻结语义改为
高证据上沿触发；重复高证据只维持 9 个 epoch，不再 reset。最终开发运行
使用修正后的私有 RNG 和上沿触发实现。上述中止均应在最终报告中作为实现
审计记录保留。
