# 混淆矩阵

B0 · unified_6cls/val · 5173/5173 帧 · val JSON（0 帧无记录，按无预测计） · conf ≥ 0.25 · IoU ≥ 0.5 · 帧与标注指纹 c0efed31ebf58b8e

行是真实类别，列是预测类别。background 行统计多余预测，miss 列统计未匹配标注。

| GT vs Pred | hand | scope_control_body | scope_mid_section | syringe | scope_distal_end | short_brush | miss |
|---|---|---|---|---|---|---|---|
| hand | 7822 | 2 | 0 | 1 | 0 | 0 | 1133 |
| scope_control_body | 2 | 2549 | 58 | 0 | 0 | 0 | 1957 |
| scope_mid_section | 0 | 148 | 1498 | 0 | 0 | 0 | 2857 |
| syringe | 0 | 0 | 0 | 288 | 0 | 0 | 498 |
| scope_distal_end | 0 | 0 | 0 | 0 | 131 | 0 | 3139 |
| short_brush | 0 | 0 | 0 | 0 | 0 | 1 | 460 |
| background | 2053 | 1613 | 276 | 443 | 35 | 50 | 0 |
