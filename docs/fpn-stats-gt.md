# FPN 层级证据(GT 侧,2026-12-02 本机跑)

命令:`python 04_fpn_stats.py unified_6cls`(imgsz=640)。论文 Fig.1/§3 数据源;预测侧待 B0 权重后补。
# FPN 层级统计 · unified_6cls  (imgsz=640)

## GT 框的层级分布(本该在哪一层)

| 类别 | P2 | P3 | P4 | P5 | 合计 |
|---|---|---|---|---|---|
| hand | 0 | 41 | 39900 | 10467 | 50408 |
| scope_control_body | 0 | 8 | 16695 | 6416 | 23119 |
| scope_mid_section | 0 | 0 | 18059 | 4904 | 22963 |
| syringe | 0 | 350 | 7781 | 299 | 8430 |
| scope_distal_end | 0 | 13589 | 26 | 0 | 13615 |
| short_brush | 0 | 1743 | 661 | 2 | 2406 |

各类 GT 目标边长(px)分位数:

- hand: P10=81  P50=103  P90=123
- scope_control_body: P10=85  P50=121  P90=173
- scope_mid_section: P10=93  P50=114  P90=138
- syringe: P10=71  P50=71  P90=89
- scope_distal_end: P10=22  P50=29  P90=40
- short_brush: P10=28  P50=39  P90=62
