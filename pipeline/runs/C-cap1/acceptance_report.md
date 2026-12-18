# 验收报告 · C-cap1

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.375 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.127 | ≥ 0.3 |
| 平均 precision | 0.452 | — |
| 平均 recall | 0.480 | — |
| AP_small (area<32²) | 0.030 | — |
| 推理 FPS | 411 | — |
| 参数量 | 20057634 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.759 | 0.881 | 0.810 |
| scope_control_body | 0.436 | 0.677 | 0.449 |
| scope_mid_section | 0.562 | 0.723 | 0.627 |
| syringe | 0.252 | 0.429 | 0.194 |
| scope_distal_end | 0.648 | 0.132 | 0.159 |
| short_brush | 0.053 | 0.039 | 0.008 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.375 < 0.5
- 整体 mAP50-95 0.127 < 0.3
- scope_control_body recall 0.677 < 0.7
- scope_control_body precision 0.436 < 0.5
- syringe recall 0.429 < 0.7
- syringe precision 0.252 < 0.5
- scope_distal_end recall 0.132 < 0.7
- short_brush recall 0.039 < 0.7
- short_brush precision 0.053 < 0.5
