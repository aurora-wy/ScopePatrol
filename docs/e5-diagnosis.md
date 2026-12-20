# E5 评测结果诊断(2026-12-15)

> **后续复核**　本文保留早期排查记录。阈值复测已完成，固定窗口的几何限制足以解释 AP50 为零。下文关于分类器塌缩的猜测尚无独立验证。最新结论和小滑窗对照方案见[实验交接 §7.1](HANDOVER.md)。

> 针对 PR#7 的 `runs/E5_rescue/report.md`:救援三类 AP 全 0.0,大类也低于 B0。**判断:评测口径/阈值问题,不是方法结论**。修复后需重跑 eval。

## 问题 1:大类掉分是 conf 口径不一致(确定)

- report 中 hand 0.692 vs B0 0.802,但 E5 的大类预测**直接来自 B0 的 predict**——理论上不可能差这么多
- 原因:`predict_full()` 默认不传 conf,Ultralytics predict 默认 **conf=0.25**;而主表 B0 行来自 `model.val()`,用 **conf=0.001** 跑完整 PR 曲线
- 低置信 TP 被砍掉 → AP 系统性偏低。E3 的报告之所以正确,是因为主流程显式传了 `conf=0.001`(05 第 67-71 行已有该参数)
- **修复**:10_roi_rescue.eval_rescue 里 B0 预测改用 `tiled.predict_full(b0, img, 640, conf=0.001)`,并做 NMS(iou 0.7, max_det 300)与 E3 一致

## 问题 2:救援类全 0.0 —— 阈值或分类器,需两步排查

救援类预测要求 `probs[:, ci] > 0.6`(10 第 218 行)。两种可能:

**(a) 分类器根本没学出来(全预测背景)** — 先查训练日志:
- 训练命令是否完整跑完 5 epoch?val acc 多少?背景:正样本 ≈ 24:1,**若 val acc 虚高(如 0.75)但救援类全 0,就是分类器塌缩到背景类**
- 修复:类加权 CrossEntropy(`weight=[1,1,1,0.1]`)或下采样背景;当前 label_smoothing 不够

**(b) 学了但阈值太严** — 滑窗 192px/步 64 对 distal_end(34×26px)而言目标只占窗口 ~2.4%,分类器输出概率普遍偏低,0.6 可能一个都过不了
- 修复:先打印 probs 分布(每类 max/mean),把阈值调到 0.3~0.4 再看;或改为 **top-k 窗口**策略

## 排查顺序(组员执行,约 20 分钟)

```bash
# 1. 看分类器在 val 裁片上的逐类准确率(不是总体 acc)
python -c "import torch; from torchvision import datasets,models,transforms; ..."  # 或在 train 里加 per-class 输出
# 2. 把 eval 的类阈值改成参数 --thr,先跑 --limit 300 快速扫 0.3/0.4/0.5/0.6
python 10_roi_rescue.py eval runs/E5_rescue runs/B0/weights/best.pt --limit 300 --thr 0.3
```

## 结论如何写

- 若修复后救援类仍 ≈0:**这是真正的负结果**,写进论文——"滑窗分类器在 24:1 背景比例下塌缩,distal_end 需要更强的两阶段设计(如 ROI 对齐到 B0 的镜体框)",仍是有效发现
- 若某阈值下 distal_end > 0.112:**两阶段救援成立**,论文 §5.7 填数
- 两种情况都不要用当前 report 的数字下结论

## 附:本次顺带修复的 gitignore 问题

根因:旧规则写的是 `runs/*`(仓库根),实际目录是 `pipeline/runs/`,**规则从未生效**——64 个训练可视化 jpg/png(22.4 MB)因此入库。已合并 PR#7 的修复并用 `git rm --cached` 移除跟踪(本地文件保留,它们是提交物(2)的一部分)。验证:`git check-ignore pipeline/runs/B0/train_batch0.jpg` 命中新规则。
