# 决策影响 CUSUM 独立确认报告 v1

> 日期：2026-11-26  
> 开发种子：`20270501–20270510`  
> 确认种子：`20272701–20272710`  
> 结论：预注册误报、召回和延迟标准全部通过

## 1. 方法

CUSUM 使用每个决策窗口的 95% bootstrap 下界作为输入：

```text
x_t = ci_lower(I_t)
S_t = max(0, S_(t-1) + x_t - allowance)
trigger if S_t >= threshold
```

与直接使用点估计相比，`ci_lower` 能避免把未决状态和近邻动作并列累积成告警。

## 2. 开发校准

只使用 stable 场景的 decision 日志进行校准：

```text
allowance = 0.20
threshold = 0.03
target_ARL0 = 1000
estimated_ARL0 = 2001
```

开发种子 `20270501–20270510` 回放：

| 场景 | 单窗高证据 | CUSUM |
|---|---:|---:|
| stable | 0% | 0% |
| reward shift | 0% | 0% |
| transition shift | 0% | 0% |
| global flip | 90% | 100% |
| local flip | 0% | 10% |
| gradual flip | 90% | 100% |

CUSUM 补回了单窗方法在种子 `20270505` 上的漏报。

## 3. 独立确认

阈值冻结后，使用全新 decision 种子 `20272701–20272710`，没有重新校准。

| 场景 | 单窗高证据 | CUSUM | 变化前 CUSUM 误报 |
|---|---:|---:|---:|
| stable | 0% | 0% | 0% |
| reward shift | 0% | 0% | 0% |
| transition shift | 0% | 0% | 0% |
| global flip | 100% | 100% | 0% |
| local flip | 0% | 0% | 0% |
| gradual flip | 100% | 100% | 0% |

确认阶段满足协议中的全部标准：

- 无关场景告警率不高于 10%；
- local flip 高影响告警率不高于 10%；
- global 和 gradual flip 召回不低于 90%；
- 变化前误报率为 0；
- 平均检测延迟不高于单窗方法。

## 4. 检测延迟

大多数种子的 CUSUM 延迟与单窗方法相同，均为 `1072` 步。

种子 `20272707`：

```text
single-window delay = 1328
CUSUM delay         = 1072
```

CUSUM 在保持零误报的同时缩短了检测延迟。

## 5. 结论

当前最强的正式统计正向结果是：

> 使用置信区间下界驱动的 CUSUM，在 10 个新种子上保持 zero false alarm，
> 对全局和渐变决策翻转达到 100% 召回，并至少不增加检测延迟。

该结果比直接使用单窗高证据更稳定，也补回了开发阶段的漏报种子。

## 6. 边界

- 本实验是离线回放 CUSUM，尚未把 CUSUM 触发接入 PPO 更新强度；
- 阈值只在 stable 序列上校准，不应直接迁移到 KuaiRand 的其他尺度和动作；
- 真实数据需要单独校准与安慰剂验证；
- 不能把 zero false alarm 解释为对所有非平稳场景都有保证；
- e-process 尚未实现，当前误报保证来自 CUSUM 的模拟 ARL0 校准。

## 7. 产物

- `sequential_decision_cusum.py`
- `replay_decision_cusum.py`
- `test_sequential_decision_cusum.py`
- `实验协议_决策CUSUM确认_v1.md`
- `results/decision_cusum_dev_ci_lower_allow020/`
- `results/decision_cusum_confirm_v1/summary.csv`
- `results/decision_cusum_confirm_v1/runs.csv`
