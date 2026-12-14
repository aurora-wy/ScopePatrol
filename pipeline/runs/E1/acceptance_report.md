# 验收报告 · E1

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.385 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.133 | ≥ 0.3 |
| 平均 precision | 0.570 | — |
| 平均 recall | 0.366 | — |
| AP_small (area<32²) | 0.046 | — |
| 推理 FPS | 80 | — |
| 参数量 | 8919176 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.795 | 0.865 | 0.805 |
| scope_control_body | 0.600 | 0.514 | 0.488 |
| scope_mid_section | 0.841 | 0.261 | 0.462 |
| syringe | 0.491 | 0.514 | 0.483 |
| scope_distal_end | 0.673 | 0.038 | 0.066 |
| short_brush | 0.024 | 0.002 | 0.004 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.385 < 0.5
- 整体 mAP50-95 0.133 < 0.3
- scope_control_body recall 0.514 < 0.7
- scope_mid_section recall 0.261 < 0.7
- syringe recall 0.514 < 0.7
- syringe precision 0.491 < 0.5
- scope_distal_end recall 0.038 < 0.7
- short_brush recall 0.002 < 0.7
- short_brush precision 0.024 < 0.5
