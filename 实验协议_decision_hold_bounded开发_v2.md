# decision_hold_bounded 开发实验协议 v2

> 冻结日期：2026-11-26
> 状态：开发实验
> 前序结果：无界 `decision_hold` pilot 在全局/渐变翻转中严重延迟恢复

## 1. 前序失败

开发种子 `20271601` 的无界暂停结果：

```text
stable final: fixed=27.79, decision=27.71, decision_hold=27.56
global_flip final: fixed=27.81, decision=27.73, decision_hold=21.59
gradual_flip final: fixed=27.81, decision=27.72, decision_hold=21.18
```

无界低证据暂停导致变化后只执行少量更新，恢复了更新成本但没有恢复策略性能。
因此不能继续把无界 hold 作为候选确认方法。

## 2. v2 安全阀

新增：

```text
decision_hold_bounded:
  low -> 最多连续 4 轮执行 0 epoch
  low 第 5 轮 -> 强制执行 standard update（6 epochs）
  uncertain -> 6 epochs
  high -> 9 epochs
```

大约每 1,024 步强制进行一次安全更新。安全更新后计数器清零。该设计用于避免
长期错过真实变化，同时保留低证据阶段的更新成本节省。

## 3. 冻结参数

```text
max_hold_rounds = 4
pretrain_timesteps = 12000
online_timesteps = 16000
change_step = 2000
monitor_window = 1500
monitor_interval = 256
bootstrap_samples = 200
base_epochs = 3
standard_epochs = 6
strong_epochs = 9
```

## 4. 开发顺序

1. 在种子 `20271601` 上运行 `decision_hold_bounded`；
2. 与同一 checkpoint 上已有的 fixed、decision 结果比较；
3. 只有当全局/渐变翻转恢复不再严重恶化时，才扩展到
   `20271601–20271610`；
4. 任何确认性实验必须另用 `20271701–20271730`。

## 5. 停止条件

出现以下任一情况，停止扩展：

- 全局或渐变翻转最终价值相对 fixed 明显退化；
- 安全更新未能改善恢复；
- stable 的成本下降主要由严重性能退化换来。
