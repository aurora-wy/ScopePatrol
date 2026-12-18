# 验收报告 · A3

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.348 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.127 | ≥ 0.3 |
| 平均 precision | 0.410 | — |
| 平均 recall | 0.394 | — |
| AP_small (area<32²) | 0.014 | — |
| 推理 FPS | 1008 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.772 | 0.893 | 0.812 |
| scope_control_body | 0.648 | 0.670 | 0.685 |
| scope_mid_section | 0.571 | 0.285 | 0.324 |
| syringe | 0.255 | 0.476 | 0.250 |
| scope_distal_end | 0.210 | 0.033 | 0.017 |
| short_brush | 0.004 | 0.007 | 0.003 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.348 < 0.5
- 整体 mAP50-95 0.127 < 0.3
- scope_control_body recall 0.670 < 0.7
- scope_mid_section recall 0.285 < 0.7
- syringe recall 0.476 < 0.7
- syringe precision 0.255 < 0.5
- scope_distal_end recall 0.033 < 0.7
- scope_distal_end precision 0.210 < 0.5
- short_brush recall 0.007 < 0.7
- short_brush precision 0.004 < 0.5
