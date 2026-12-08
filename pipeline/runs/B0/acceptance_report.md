# 验收报告 · B0

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.377 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.120 | ≥ 0.3 |
| 平均 precision | 0.494 | — |
| 平均 recall | 0.427 | — |
| AP_small (area<32²) | 0.051 | — |
| 推理 FPS | 1076 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.755 | 0.885 | 0.802 |
| scope_control_body | 0.516 | 0.641 | 0.577 |
| scope_mid_section | 0.717 | 0.378 | 0.415 |
| syringe | 0.277 | 0.555 | 0.352 |
| scope_distal_end | 0.676 | 0.082 | 0.112 |
| short_brush | 0.024 | 0.020 | 0.006 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.377 < 0.5
- 整体 mAP50-95 0.120 < 0.3
- scope_control_body recall 0.641 < 0.7
- scope_mid_section recall 0.378 < 0.7
- syringe recall 0.555 < 0.7
- syringe precision 0.277 < 0.5
- scope_distal_end recall 0.082 < 0.7
- short_brush recall 0.020 < 0.7
- short_brush precision 0.024 < 0.5
