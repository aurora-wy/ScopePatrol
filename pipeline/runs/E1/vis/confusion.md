# 混淆矩阵

E1 · unified_6cls/val · 5173/5173 帧 · val JSON（0 帧无记录，按无预测计） · conf ≥ 0.25 · IoU ≥ 0.5 · 帧与标注指纹 c0efed31ebf58b8e

行是真实类别，列是预测类别。background 行统计多余预测，miss 列统计未匹配标注。

| GT vs Pred | hand | scope_control_body | scope_mid_section | syringe | scope_distal_end | short_brush | miss |
|---|---|---|---|---|---|---|---|
| hand | 7717 | 0 | 0 | 0 | 0 | 0 | 1241 |
| scope_control_body | 0 | 2195 | 14 | 0 | 0 | 0 | 2357 |
| scope_mid_section | 5 | 307 | 1145 | 0 | 0 | 0 | 3046 |
| syringe | 0 | 0 | 0 | 380 | 0 | 2 | 404 |
| scope_distal_end | 0 | 0 | 0 | 0 | 118 | 0 | 3152 |
| short_brush | 0 | 0 | 0 | 0 | 0 | 1 | 460 |
| background | 1927 | 1121 | 159 | 274 | 52 | 29 | 0 |
