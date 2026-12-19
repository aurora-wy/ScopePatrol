# 验收报告 · C2a

结论: **FAIL ❌**

## 整体指标

| 指标 | 值 | 门槛 |
|------|----|----|
| mAP@0.5 | 0.342 | ≥ 0.5 |
| mAP@0.5:0.95 | 0.159 | ≥ 0.3 |
| 平均 precision | 0.597 | — |
| 平均 recall | 0.401 | — |
| AP_small (area<32²) | 0.192 | — |
| 推理 FPS | 920 | — |
| 参数量 | 9430114 | — |

## 逐类指标

| 类别 | precision | recall | mAP@0.5 |
|------|-----------|--------|---------|
| hand | 0.599 | 0.929 | 0.763 |
| scope_control_body | 0.225 | 0.250 | 0.089 |
| scope_mid_section | 0.924 | 0.883 | 0.925 |
| syringe | 0.062 | 0.117 | 0.031 |
| scope_distal_end | 0.774 | 0.226 | 0.242 |
| short_brush | 1.000 | 0.000 | 0.001 |

门槛:逐类 recall ≥ 0.7、precision ≥ 0.5

## 未达标项

- 整体 mAP50 0.342 < 0.5
- 整体 mAP50-95 0.159 < 0.3
- scope_control_body recall 0.250 < 0.7
- scope_control_body precision 0.225 < 0.5
- syringe recall 0.117 < 0.7
- syringe precision 0.062 < 0.5
- scope_distal_end recall 0.226 < 0.7
- short_brush recall 0.000 < 0.7
