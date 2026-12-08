# 论文骨架

- `main.tex`:CVPR 双栏骨架,已有的硬数字(类别统计、31.2% 关键率)已填入;TODO 处等实验结果。
- ⚠️ 提交前下载官方 **CVPR2027 LaTeX 模板**(LaTeX 模板页 / GitHub Kit),把 `cvpr.sty` 放进本目录,替换 documentclass。
- 编译:`pdflatex main.tex`(本地无 TeX 环境时在 Overleaf 编译)。
- 图表产出脚本:FPN 统计(pipeline/04)、尺度-AP、混淆矩阵/画廊(pipeline/06)、demo 视频(pipeline/07)。
- 数字来源:docs/experiment-registry.md 的已完成实验记录表。
