# 验收报告 · E12

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.383 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.135 | ≥ 0.3 |
| 平均 precision | 0.508 | — |
| 平均 recall | 0.352 | — |
| AP_small (area<32²) | 0.027 | — |
| 推理 FPS | 76 | — |
| 参数量 | 8919176 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.760 | 0.868 | 0.751 |
| scope_control_body | 0.626 | 0.484 | 0.526 |
| scope_mid_section | 0.744 | 0.184 | 0.429 |
| syringe | 0.578 | 0.548 | 0.535 |
| scope_distal_end | 0.323 | 0.023 | 0.050 |
| short_brush | 0.019 | 0.004 | 0.008 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.383 < 0.5
- 整体 mAP50-95 0.135 < 0.3
- scope_control_body recall 0.484 < 0.7
- scope_mid_section recall 0.184 < 0.7
- syringe recall 0.548 < 0.7
- scope_distal_end recall 0.023 < 0.7
- scope_distal_end precision 0.323 < 0.5
- short_brush recall 0.004 < 0.7
- short_brush precision 0.019 < 0.5
