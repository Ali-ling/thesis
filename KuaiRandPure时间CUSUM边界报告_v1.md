# 官方 KuaiRand-Pure 时间 CUSUM 边界报告 v1

> 日期：2026-11-27  
> 结论：时间 CUSUM 未检出 04-22 干预；同期静态随机曝光效应仍为高影响

## 1. v1 日期窗口错误

v1 从 04-09 开始，但 04-09 日志从 11:46 才开始，是半天窗口。该版本在第一个
转换出现变化前告警，不能用于结论。

保留 v1 失败记录，不删除：

```text
results/kuairand_pure_temporal_cusum/
```

## 2. v2 完整日协议

修正后：

```text
04-10 至 05-08
29 个完整日窗口
04-22 为已知平台干预点
参考期 04-10 至 04-21，共 12 天
```

只在参考期完整 blocks 上生成 20 条 stable 序列并校准：

```text
allowance = 0.03
threshold = 0.001
estimated ARL0 = 1001
```

## 3. 时间 CUSUM 结果

```text
transitions = 28
mean impact = 0.0301
max impact = 0.2056
max ci_lower = 0
high evidence transitions = 0
mean unresolved mass = 0.4794
CUSUM triggers = 0
```

因此：

- 变化前没有告警；
- 04-22 后也没有告警；
- 定位列表为空；
- 时间 CUSUM 没有检出该真实平台干预。

## 4. 为什么与静态干预结果不同

在 04-22 至 05-08 合并全部曝光后比较 `is_rand=1` 与 `0`：

```text
impact = 0.9305
early impact = 0.9769
late impact = 0.9213
placebo high-impact rate = 0/200
```

3/4 个 tab=1 上下文从 `tag_3` 转向 `tag_9`。

这说明真实随机曝光干预确实改变了聚合决策结构，但它没有在单个日窗口内形成
足够稳定、可辨识的 Top-1 翻转。日级数据的主要问题是支持度不足：

```text
mean unresolved mass = 0.4794
```

约一半决策质量在日窗口中缺乏足够上下文动作覆盖。干预效应是持续混合的曝光
机制变化，而不是一个清晰的单日动作翻转。

## 5. 正确结论

必须分开写：

- **同期随机 vs 标准静态干预**：高影响、时间重复、placebo 0，是官方真实数据
  的主要正向证据；
- **04-22 日级时间 CUSUM**：没有检出，是应用边界；
- 不能用时间 CUSUM 失败否定静态干预结果；
- 也不能用静态干预结果声称时间 CUSUM 已成功识别平台上线事件。

## 6. 不再继续调参

不通过缩短/扩大窗口、降低 rank margin、降低 min exposure 或重新校准阈值来
追时间 CUSUM 正结果。这些操作会变成对官方干预结果的调参。

若未来继续，应预先注册新的聚合方法，例如：

- 多日累积窗口；
- 分层贝叶斯跨日部分池化；
- 随机曝光与标准曝光的直接 posterior contrast；

但不能复用当前阈值结果选择最优版本。

## 7. 产物

- `实验协议_KuaiRandPure时间CUSUM确认_v1.md`
- `实验协议_KuaiRandPure时间CUSUM确认_v2.md`
- `run_kuairand_pure_temporal_cusum.py`
- `results/kuairand_pure_temporal_cusum/`
- `results/kuairand_pure_temporal_cusum_v2/`
