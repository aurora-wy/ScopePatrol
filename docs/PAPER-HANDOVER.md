# 论文交接(2026-12-19 → 论文组员)

> 论文后续由组员负责。本文档说明:现在是什么状态、数据从哪来、哪些地方已知需改、提交前清单。
> 配套:[HANDOVER.md](HANDOVER.md)(项目总览)、[experiment-registry.md](experiment-registry.md)(所有实验数字的唯一来源)。

## 1. 现状

- `paper/main.tex` → `main.pdf`:**7 页完整初稿**(8 页上限内),本机 pdflatex 编译通过,字体全嵌入,无 `\pending`。
- 结构:摘要 / 引言(含贡献列表)/ 相关工作 / §3 数据与诊断(表1 统计、表2 FPN 层级、图1 数据集、图2 关键帧噪声、图3 尺度差)/ §4 方法(解耦谱系、噪声感知、类不平衡、两阶段)/ §5 实验(表3 主表 14 行 + 7 个小节)/ §6 讨论与局限 / 结论 / 参考文献 10 条。
- 5 张图在 `paper/figs/`,全部由 `pipeline/12_paper_figures.py` 和 `13_charts.py` 生成(可复现、可改)。

## 2. 所有数字的来源与口径(写作时务必对齐)

| 来源 | 口径 | 用在 |
|---|---|---|
| `pipeline/runs/<exp>/acceptance_report.md` | `model.val()` 在 val 上,best.pt,conf 0.001 | **主表全部 14 行**、摘要、§5 各节 |
| `runs/B0/vis/scale_recall.md`、`runs/E1/vis/scale_recall.md` | 自定义脚本:全量 val,conf≥0.25,IoU≥0.5,同类匹配 | §5.8 尺度-召回(63.6/61.3/4.0%) |
| `runs/viewpoint/B0/report.md` | test 轨,自定义 AP | §5.8 跨视角(cam1 0.195 / cam2 0.149) |
| `runs/tiled_eval/B0/report.md` | E3 同脚本对照臂(整图 0.342,非主表 0.377) | 表3 caption 已注明 |
| `docs/fpn-stats-gt.md` | GT 框逐层分布 | 表2 |
| `docs/viewpoint-stats.md`、`cleansight-yolo/tag_metadata.json` | 关键帧率 31.2% 等 | 表1 |

**⚠️ 三个口径陷阱(已在文中标注,改动时别丢)**:
1. E3 行与 B0 主表不是同一次推理 —— caption 里有对照臂数字
2. E2/E12 是 batch=4(B0 为 16)—— caption 脚注 † + §5.4 + §6 都写了
3. C2a 首轮(val/test 被误过滤)已撤回,只在注册表留档 —— §5.5 末尾一句带过,主表用重跑值 0.326

## 3. 已知的写作问题(建议修改)

### 必改

- [ ] **换官方 CVPR2027 模板**:文件头注释有说明。换完检查 7 页是否仍 ≤ 8 页(CVPR 模板行距更紧,可能变 6 页)。
- [ ] **标题/摘要数字复核**:摘要说"14 configurations"—— 核对:表3 有 14 行(B0,B1,D,E1,E2,E12,E3,E4,A3,C-sch1,C-cap1,C2a,E5 共 12 行有数,加 C2b 未跑、级联未做)。建议改为 "twelve configurations" 或 "the configurations in Table 3"。
- [ ] **作者栏**:现为 Anonymous;按课程要求填真实姓名/学号(或按助教要求匿名)。

### 建议改

- [ ] §4.1 列表里 "E2/E12 -- resolution" 和 "E3 -- tiled inference" 写的是方法,但 §5.3 的 E3 分析用了 SAHI 引用 —— 确认 \cite{sahi} 在两处都出现。
- [ ] §5.5 C2a 的解读("降权优于过滤")是推论,C2b 未跑 —— 措辞已用 "we read this as evidence",保持这个强度,别写成结论。
- [ ] §6 "Four things limit" 第 4 条(两阶段塌缩)与 §5.7 重复度高,可合并精简省半栏。
- [ ] 图1(fig1_dataset.jpg)标题条是中文 "(green = ground truth)" 是英文 —— 图由脚本生成,如需纯英文,改 `12_paper_figures.py` 的 `title=` 参数重跑。
- [ ] 参考文献是手写 thebibliography,格式粗糙(作者名缩写不一致)。若时间允许,换成 .bib + IEEEtran。`cleansight` 条目是内部报告,按课程要求决定是否保留或改为脚注。
- [ ] 相关工作只引了 10 篇,CVPR 正文 8 页通常 20-30 篇 —— 可补:YOLO 系列(v8/v11)、小目标综述、noisy-label 在检测上的工作、temporal consistency。

## 4. 可选加强(有时间再做)

- [ ] **cost-accuracy 图**(`paper/figs/fig5_cost_accuracy.png` 已生成)目前只在 PPT 用,论文 §5.9 只有文字 —— 加一张单栏图,把 "三个 regime" 可视化。注意加图后页数。
- [ ] **E1 混淆矩阵**(`runs/E1/vis/confusion.md`):mid_section 有 307 个被误判为 ctrl_body —— 可在 §5.2 加一句 "两个镜体段互相混淆"(部分-整体难点的实证)。
- [ ] D 的实现细节(组员修了 8.4 兼容)值得在 §4.1 补一句:"D 的双头各自独立 assigner,小头在 P2–P4" 已写,可补 loss 如何合并。

## 5. 提交前清单(2027-01-05)

- [ ] 官方模板、页数 ≤ 8(不含参考文献)
- [ ] 所有数字与 `experiment-registry.md` 一致(主表逐格核对一遍)
- [ ] 无 `\pending`、无红色文字、无 TODO
- [ ] 图表全部被正文引用(\\ref)、无孤立图表
- [ ] 编译两遍(pdflatex ×2)消 ?? 引用
- [ ] PDF 字体嵌入(本机已验证;换机器后重新检查)
- [ ] 三件套:代码+权重(外链)、训练日志(`pipeline/runs/*/results.csv+args.yaml`)、论文 PDF

## 6. 我这边(数据/代码侧)还能帮的

- 任何数字对不上、口径有疑问 → 查注册表,或问
- 图表重做(改配色/尺寸/中英文)→ 改脚本参数即可,我可以跑
- 加新实验 → GPU 队列仍有 E4 已跑、C2b 未跑;要加的话一条命令

## 7. PPT 状态(供参考)

`slides/ScopePatrol-defense.pptx` 17 页已全部填实(由 `slides/build_deck.py` 生成)。答辩 12-23。PPT 和论文数字同源,改一处记得同步另一处。
