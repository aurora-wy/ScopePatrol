# 混淆矩阵

B0-b4-s0 · unified_6cls/val · 5173/5173 帧 · val JSON（0 帧无记录，按无预测计） · conf ≥ 0.25 · IoU ≥ 0.5 · 帧与标注指纹 c0efed31ebf58b8e

行是真实类别，列是预测类别。background 行统计多余预测，miss 列统计未匹配标注。

| GT vs Pred | hand | scope_control_body | scope_mid_section | syringe | scope_distal_end | short_brush | miss |
|---|---|---|---|---|---|---|---|
| hand | 7780 | 3 | 0 | 0 | 0 | 0 | 1175 |
| scope_control_body | 1 | 1972 | 27 | 0 | 0 | 0 | 2566 |
| scope_mid_section | 0 | 128 | 1214 | 0 | 0 | 0 | 3161 |
| syringe | 0 | 0 | 0 | 246 | 0 | 0 | 540 |
| scope_distal_end | 0 | 0 | 0 | 0 | 61 | 0 | 3209 |
| short_brush | 0 | 0 | 0 | 0 | 0 | 2 | 459 |
| background | 1841 | 1067 | 133 | 307 | 29 | 116 | 0 |
