# 验收报告 · C2a-t70

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.242 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.082 | ≥ 0.3 |
| 平均 precision | 0.704 | — |
| 平均 recall | 0.268 | — |
| AP_small (area<32²) | 0.036 | — |
| 推理 FPS | 1010 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.659 | 0.801 | 0.674 |
| scope_control_body | 0.507 | 0.375 | 0.355 |
| scope_mid_section | 0.435 | 0.401 | 0.371 |
| syringe | 1.000 | 0.000 | 0.000 |
| scope_distal_end | 0.621 | 0.030 | 0.053 |
| short_brush | 1.000 | 0.000 | 0.000 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.242 < 0.5
- 整体 mAP50-95 0.082 < 0.3
- scope_control_body recall 0.375 < 0.7
- scope_mid_section recall 0.401 < 0.7
- scope_mid_section precision 0.435 < 0.5
- syringe recall 0.000 < 0.7
- scope_distal_end recall 0.030 < 0.7
- short_brush recall 0.000 < 0.7
