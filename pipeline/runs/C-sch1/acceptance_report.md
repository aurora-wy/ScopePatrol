# 验收报告 · C-sch1

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.361 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.120 | ≥ 0.3 |
| 平均 precision | 0.439 | — |
| 平均 recall | 0.407 | — |
| AP_small (area<32²) | 0.015 | — |
| 推理 FPS | 1015 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.785 | 0.882 | 0.787 |
| scope_control_body | 0.557 | 0.680 | 0.589 |
| scope_mid_section | 0.650 | 0.374 | 0.384 |
| syringe | 0.345 | 0.412 | 0.361 |
| scope_distal_end | 0.264 | 0.043 | 0.037 |
| short_brush | 0.035 | 0.052 | 0.009 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.361 < 0.5
- 整体 mAP50-95 0.120 < 0.3
- scope_control_body recall 0.680 < 0.7
- scope_mid_section recall 0.374 < 0.7
- syringe recall 0.412 < 0.7
- syringe precision 0.345 < 0.5
- scope_distal_end recall 0.043 < 0.7
- scope_distal_end precision 0.264 < 0.5
- short_brush recall 0.052 < 0.7
- short_brush precision 0.035 < 0.5
