# E5 小滑窗网格覆盖

全量验证集 5173 帧。
取样方式：按文件名排序后的全部验证图。
只统计 syringe / distal / brush。
IoU≥0.5 的比例是几何覆盖率，不是检测召回率。零样本类别无法评估。

## 192/64

- syringe: n=786 median maxIoU=0.110 几何覆盖 IoU≥0.5 0/786
- scope_distal_end: n=3270 median maxIoU=0.030 几何覆盖 IoU≥0.5 0/3270
- short_brush: n=461 median maxIoU=0.120 几何覆盖 IoU≥0.5 0/461
- 无重叠 1/4517; 框伸出网格右侧 0; 伸出底部 270

## 64/64

- syringe: n=786 median maxIoU=0.288 几何覆盖 IoU≥0.5 3/786
- scope_distal_end: n=3270 median maxIoU=0.200 几何覆盖 IoU≥0.5 0/3270
- short_brush: n=461 median maxIoU=0.389 几何覆盖 IoU≥0.5 83/461
- 无重叠 1/4517; 框伸出网格右侧 0; 伸出底部 270

## 64/16

- syringe: n=786 median maxIoU=0.412 几何覆盖 IoU≥0.5 102/786
- scope_distal_end: n=3270 median maxIoU=0.269 几何覆盖 IoU≥0.5 0/3270
- short_brush: n=461 median maxIoU=0.443 几何覆盖 IoU≥0.5 218/461
- 无重叠 0/4517; 框伸出网格右侧 0; 伸出底部 0

进入 GPU 的网格: [(64, 64), (64, 16)]
