# 官方 KuaiRand-Pure 时间 CUSUM 确认协议 v2

> 冻结日期：2026-11-27  
> 前序：v1 错误地将 04-09 半天日志作为完整日窗口，导致第一个转换误报

## 1. 修正

官方日志 04-09 从 11:46 才开始，不满足完整日窗口要求。v2 改为：

```text
分析范围：2022-04-10 至 2022-05-08
完整日窗口：29
干预点：2022-04-22
```

干预前完整日：

```text
04-10 至 04-21，共 12 天
```

干预后：

```text
04-22 至 05-08，共 17 天
```

## 2. 不变设置

```text
tab = 1
四个 user_active_degree 上下文
Top-10 pre-period video tags + other
reward = long_view
48 30-minute blocks/day
bootstrap_samples = 100
allowance = 0.03
target_ARL0 = 600
```

只使用 04-10 至 04-21 的 complete-day blocks 生成 20 条 stable 校准序列。

## 3. 成功标准

1. 变化前 CUSUM 告警为 0；
2. 04-22 后 2 个日窗口内触发；
3. 告警定位到至少两个 tab=1 上下文；
4. 主要方向与同期静态干预一致，预期为 tag_3→tag_9；
5. 不使用干预后结果重新校准阈值。

如果仍失败，则时间 CUSUM 作为边界结果，官方 Pure 的同期 is_rand 静态干预确认
仍是主要真实数据证据。
