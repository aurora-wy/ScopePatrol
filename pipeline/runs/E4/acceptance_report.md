# 验收报告 · E4

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.337 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.116 | ≥ 0.3 |
| 平均 precision | 0.463 | — |
| 平均 recall | 0.376 | — |
| AP_small (area<32²) | 0.034 | — |
| 推理 FPS | 1016 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.804 | 0.899 | 0.803 |
| scope_control_body | 0.518 | 0.346 | 0.375 |
| scope_mid_section | 0.563 | 0.387 | 0.384 |
| syringe | 0.375 | 0.567 | 0.389 |
| scope_distal_end | 0.477 | 0.046 | 0.059 |
| short_brush | 0.038 | 0.009 | 0.012 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.337 < 0.5
- 整体 mAP50-95 0.116 < 0.3
- scope_control_body recall 0.346 < 0.7
- scope_mid_section recall 0.387 < 0.7
- syringe recall 0.567 < 0.7
- syringe precision 0.375 < 0.5
- scope_distal_end recall 0.046 < 0.7
- scope_distal_end precision 0.477 < 0.5
- short_brush recall 0.009 < 0.7
- short_brush precision 0.038 < 0.5
