# 验收报告 · E2

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.349 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.136 | ≥ 0.3 |
| 平均 precision | 0.471 | — |
| 平均 recall | 0.368 | — |
| AP_small (area<32²) | 0.016 | — |
| 推理 FPS | 95 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.748 | 0.852 | 0.718 |
| scope_control_body | 0.613 | 0.590 | 0.559 |
| scope_mid_section | 0.803 | 0.321 | 0.522 |
| syringe | 0.314 | 0.423 | 0.230 |
| scope_distal_end | 0.349 | 0.019 | 0.061 |
| short_brush | 0.000 | 0.000 | 0.003 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.349 < 0.5
- 整体 mAP50-95 0.136 < 0.3
- scope_control_body recall 0.590 < 0.7
- scope_mid_section recall 0.321 < 0.7
- syringe recall 0.423 < 0.7
- syringe precision 0.314 < 0.5
- scope_distal_end recall 0.019 < 0.7
- scope_distal_end precision 0.349 < 0.5
- short_brush recall 0.000 < 0.7
- short_brush precision 0.000 < 0.5
