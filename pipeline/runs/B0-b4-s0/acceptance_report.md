# 验收报告 · B0-b4-s0

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.384 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.140 | ≥ 0.3 |
| 平均 precision | 0.516 | — |
| 平均 recall | 0.353 | — |
| AP_small (area<32²) | 0.035 | — |
| 推理 FPS | 96 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.785 | 0.879 | 0.807 |
| scope_control_body | 0.543 | 0.484 | 0.553 |
| scope_mid_section | 0.816 | 0.291 | 0.489 |
| syringe | 0.321 | 0.415 | 0.294 |
| scope_distal_end | 0.622 | 0.039 | 0.158 |
| short_brush | 0.011 | 0.009 | 0.004 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.384 < 0.5
- 整体 mAP50-95 0.140 < 0.3
- scope_control_body recall 0.484 < 0.7
- scope_mid_section recall 0.291 < 0.7
- syringe recall 0.415 < 0.7
- syringe precision 0.321 < 0.5
- scope_distal_end recall 0.039 < 0.7
- short_brush recall 0.009 < 0.7
- short_brush precision 0.011 < 0.5
