# 验收报告 · D

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.325 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.110 | ≥ 0.3 |
| 平均 precision | 0.446 | — |
| 平均 recall | 0.365 | — |
| AP_small (area<32²) | 0.043 | — |
| 推理 FPS | 625 | — |
| 参数量 | 9359122 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.742 | 0.880 | 0.783 |
| scope_control_body | 0.451 | 0.580 | 0.444 |
| scope_mid_section | 0.582 | 0.311 | 0.319 |
| syringe | 0.428 | 0.392 | 0.373 |
| scope_distal_end | 0.474 | 0.029 | 0.031 |
| short_brush | 0.000 | 0.000 | 0.000 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.325 < 0.5
- 整体 mAP50-95 0.110 < 0.3
- scope_control_body recall 0.580 < 0.7
- scope_control_body precision 0.451 < 0.5
- scope_mid_section recall 0.311 < 0.7
- syringe recall 0.392 < 0.7
- syringe precision 0.428 < 0.5
- scope_distal_end recall 0.029 < 0.7
- scope_distal_end precision 0.474 < 0.5
- short_brush recall 0.000 < 0.7
- short_brush precision 0.000 < 0.5
