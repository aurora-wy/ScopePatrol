# 验收报告 · D-smoke

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.250 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.077 | ≥ 0.3 |
| 平均 precision | 0.381 | — |
| 平均 recall | 0.268 | — |
| AP_small (area<32²) | 0.053 | — |
| 推理 FPS | 620 | — |
| 参数量 | 9359122 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.672 | 0.854 | 0.773 |
| scope_control_body | 0.320 | 0.356 | 0.308 |
| scope_mid_section | 0.559 | 0.288 | 0.283 |
| syringe | 0.000 | 0.000 | 0.009 |
| scope_distal_end | 0.505 | 0.106 | 0.113 |
| short_brush | 0.231 | 0.004 | 0.015 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.250 < 0.5
- 整体 mAP50-95 0.077 < 0.3
- scope_control_body recall 0.356 < 0.7
- scope_control_body precision 0.320 < 0.5
- scope_mid_section recall 0.288 < 0.7
- syringe recall 0.000 < 0.7
- syringe precision 0.000 < 0.5
- scope_distal_end recall 0.106 < 0.7
- short_brush recall 0.004 < 0.7
- short_brush precision 0.231 < 0.5
