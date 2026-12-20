# E5 小滑窗网格覆盖

验证集抽样 300 帧。
均匀抽样 300/5173，sorted_imgs[i * 5173 // 300]，i=0..299。
只统计 syringe / distal / brush。
IoU≥0.5 的比例是几何覆盖率，不是检测召回率。零样本类别无法评估。

## 192/64

- syringe: n=46 median maxIoU=0.100 几何覆盖 IoU≥0.5 0/46
- scope_distal_end: n=192 median maxIoU=0.030 几何覆盖 IoU≥0.5 0/192
- short_brush: n=26 median maxIoU=0.195 几何覆盖 IoU≥0.5 0/26
- 无重叠 0/264; 框伸出网格右侧 0; 伸出底部 15

## 64/64

- syringe: n=46 median maxIoU=0.288 几何覆盖 IoU≥0.5 0/46
- scope_distal_end: n=192 median maxIoU=0.201 几何覆盖 IoU≥0.5 0/192
- short_brush: n=26 median maxIoU=0.389 几何覆盖 IoU≥0.5 4/26
- 无重叠 0/264; 框伸出网格右侧 0; 伸出底部 15

## 64/16

- syringe: n=46 median maxIoU=0.421 几何覆盖 IoU≥0.5 6/46
- scope_distal_end: n=192 median maxIoU=0.269 几何覆盖 IoU≥0.5 0/192
- short_brush: n=26 median maxIoU=0.469 几何覆盖 IoU≥0.5 13/26
- 无重叠 0/264; 框伸出网格右侧 0; 伸出底部 0

进入 GPU 的网格: [(64, 64), (64, 16)]
