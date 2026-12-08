# 跨视角样本量统计(2026-12-02,本机跑)

命令:python 09_viewpoint_stats.py;cam1/cam2 各约 2k 帧、7k 框,量级足够分组 AP 对比。
⚠️ 视角标签仅 test 基准轨有(train/val 无),故跨视角定位为“最终模型分组 AP 差异”分析。
# 跨视角样本量(test 基准轨)

| 视角 | 帧 | 框 | hand | scope_control_body | scope_mid_section | syringe | scope_distal_end | short_brush |
|---|---|---|---|---|---|---|---|---|
| cam1 | 2188 | 7466 | 4138 | 1546 | 1268 | 215 | 263 | 36 |
| cam2 | 2060 | 6634 | 3832 | 1003 | 768 | 393 | 611 | 27 |
| 未标记 | 2496 | - | - | - | - | - | - | - |

结论:视角仅 test 轨有标签 → 跨视角只能做“最终模型 cam1 vs cam2 子集 AP 差异”分析,不能做视角条件训练。
