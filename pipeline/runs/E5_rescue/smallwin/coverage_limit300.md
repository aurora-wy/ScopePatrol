# E5 小滑窗网格覆盖

val 前 300 帧，只统计 syringe / distal / brush。
IoU≥0.5 的比例是候选框覆盖能力，不是检测召回。

## 192/64

- syringe: n=0 median maxIoU=0.000 IoU≥0.5 0/0
- scope_distal_end: n=300 median maxIoU=0.032 IoU≥0.5 0/300
- short_brush: n=0 median maxIoU=0.000 IoU≥0.5 0/0
- 无重叠 0/300; 框伸出网格右侧 0; 伸出底部 0

## 64/64

- syringe: n=0 median maxIoU=0.000 IoU≥0.5 0/0
- scope_distal_end: n=300 median maxIoU=0.165 IoU≥0.5 0/300
- short_brush: n=0 median maxIoU=0.000 IoU≥0.5 0/0
- 无重叠 0/300; 框伸出网格右侧 0; 伸出底部 0

## 64/16

- syringe: n=0 median maxIoU=0.000 IoU≥0.5 0/0
- scope_distal_end: n=300 median maxIoU=0.290 IoU≥0.5 0/300
- short_brush: n=0 median maxIoU=0.000 IoU≥0.5 0/0
- 无重叠 0/300; 框伸出网格右侧 0; 伸出底部 0

进入 GPU 的网格: 无
