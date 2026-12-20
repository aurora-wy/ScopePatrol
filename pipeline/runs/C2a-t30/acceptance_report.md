# 验收报告 · C2a-t30

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.346 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.114 | ≥ 0.3 |
| 平均 precision | 0.472 | — |
| 平均 recall | 0.404 | — |
| AP_small (area<32²) | 0.034 | — |
| 推理 FPS | 1007 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.735 | 0.879 | 0.783 |
| scope_control_body | 0.468 | 0.497 | 0.396 |
| scope_mid_section | 0.371 | 0.493 | 0.360 |
| syringe | 0.307 | 0.410 | 0.324 |
| scope_distal_end | 0.806 | 0.136 | 0.199 |
| short_brush | 0.143 | 0.011 | 0.015 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.346 < 0.5
- 整体 mAP50-95 0.114 < 0.3
- scope_control_body recall 0.497 < 0.7
- scope_control_body precision 0.468 < 0.5
- scope_mid_section recall 0.493 < 0.7
- scope_mid_section precision 0.371 < 0.5
- syringe recall 0.410 < 0.7
- syringe precision 0.307 < 0.5
- scope_distal_end recall 0.136 < 0.7
- short_brush recall 0.011 < 0.7
- short_brush precision 0.143 < 0.5
