# 验收报告 · C2a

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.326 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.109 | ≥ 0.3 |
| 平均 precision | 0.392 | — |
| 平均 recall | 0.410 | — |
| AP_small (area<32²) | 0.028 | — |
| 推理 FPS | 1005 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.751 | 0.897 | 0.828 |
| scope_control_body | 0.386 | 0.428 | 0.283 |
| scope_mid_section | 0.459 | 0.656 | 0.555 |
| syringe | 0.229 | 0.359 | 0.148 |
| scope_distal_end | 0.520 | 0.119 | 0.143 |
| short_brush | 0.007 | 0.002 | 0.000 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.326 < 0.5
- 整体 mAP50-95 0.109 < 0.3
- scope_control_body recall 0.428 < 0.7
- scope_control_body precision 0.386 < 0.5
- scope_mid_section recall 0.656 < 0.7
- scope_mid_section precision 0.459 < 0.5
- syringe recall 0.359 < 0.7
- syringe precision 0.229 < 0.5
- scope_distal_end recall 0.119 < 0.7
- short_brush recall 0.002 < 0.7
- short_brush precision 0.007 < 0.5
