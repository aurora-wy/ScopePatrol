# 交接文档(2026-12-08 晚,持续更新)

> 新接手的组员从这份文档开始。配套:[TODO.md](../TODO.md)(任务池)、
[experiment-registry.md](experiment-registry.md)(实验编号与命令)、
[task-assignments.md](task-assignments.md)(分工)、
[innovation-plan.md](innovation-plan.md)(创新点设计)。

## 1. 项目一页纸

- 任务:内镜清洗消毒视频的 6 类目标检测(hand / scope_control_body / scope_mid_section / syringe / scope_distal_end / short_brush)
- 数据:ModelScope `cleansight-yolo`(35k 帧统一数据集),视频级 split 无泄漏
- 已证实的核心难点:① 同图 40× 尺度悬殊(distal_end 中位 0.30% 面积);② 68.8% 监督框是线性插值合成(31.2% 关键率);③ 类不平衡 14×
- 三条实验主线:解耦谱系(B0→B1→D→级联)/ 元信息感知训练(keyflags、ec_tags)/ 分层架构(E5 两阶段救援)

## 2. 当前状态(2026-12-18)

**答辩:12-23(周三)。论文提交:2027-01-05。**

| 实验 | 状态 | mAP50 | 一句话 |
|---|---|---|---|
| B0 单模型基线 | ✅ | **0.377** | 部署最优(FPS 1076);小类崩塌 |
| B1 双模型分组 | ✅ | 0.338 | 拆分更差,参数×2 |
| D 单骨干双头 | ✅ 12-18 | 0.325 | 拆 assigner 更差;syringe 未复现 E1 收益 |
| E1 +P2 头 | ✅ | 0.385 | syringe +0.13,distal −0.05,FPS÷13 |
| E2 960 | ✅ ⚠️batch4 | 0.349 | 含混淆,不作结论 |
| E12 P2+960 | ✅ ⚠️batch4 | 0.383 | syringe 0.535 全场最佳 |
| E3 切片推理 | ✅ | 0.198 | 全类下降,尺度要在网络内解 |
| C-sch1 日程包 | ✅ 12-18 | 0.361 | 干净负结果 |
| A3 copy-paste | ✅ 12-18 | 0.348 | 干净负结果(brush 粘贴源仅 229) |
| **C2a 噪声过滤** | ⚠️ **待重跑** | — | 首轮 val/test 被误过滤,数字无效;kf_filter 已修复 |
| **E5 两阶段救援** | ⚠️ **待 thr 扫描** | 救援类 0 | conf 已修;需 --thr 0.3/0.4 + 看逐类 acc |
| E4 mosaic-off / C2b / C-cap1 | 未跑 | — | 时间不够则放弃,论文已注明 |

**核心结论(论文/PPT 已写)**:四种解耦配置(共享 B0 / 共享+P2 E1 / 双头 D / 拆分 B1)**共享胜出**;P2 的收益来自共享头下的额外正样本,不是解耦本身。68.8% 标注为插值(可精确恢复)。日程包与合成增强均无益 —— 诊断出的难点是结构性的,不是调参能解的。

**产出物状态**:论文 paper/main.pdf 7 页(8 页上限内,C2a/E5 两处 pending);答辩 PPT slides/ScopePatrol-defense.pptx 17 页(14 主 + 3 备用,4 处 PENDING);全部图表脚本化(12/13/14/15_*.py)。

## 3. 上手步骤(GPU 机器)

```bash
git clone https://github.com/lhh010/ScopePatrol.git && cd ScopePatrol
# 数据集:ModelScope 申请下载 cleansight-yolo,解压到 ScopePatrol/cleansight-yolo/
cd pipeline
pip install ultralytics==8.3.* pyyaml   # 训练/验证还需 torch(CUDA 版)
python 00_build_unified.py              # 重建 unified_6cls(硬链接,几分钟)
python 03_build_keyflags.py             # 重建 keyflags(需要 ../data/ls_exports/ 见下)
python 01_train.py unified_6cls --exp B0   # 训练入口,--model/--exp/--imgsz/--noise-aware 见 docstring
```

注意:LS 导出 JSON(`data/ls_exports/project-*.json`,含关键帧)不入 git;
需要重建 keyflags 时向项目负责人要文件,或从 LS 重新导出 yolo-train/yolo-test 两个项目。
E5 救援实验的裁片数据(`runs/E5_rescue/crops/`)同在本机不入 git,重建命令:注册表 E5 行。

## 4. 红线(违反=返工)

1. **test 集只在最终报告跑一次**;选模型/调超参一律用 val
2. 训练预算所有实验一致:yolo11s、默认超参、epochs 100 / patience 20;消融一次只开一个开关
3. `runs/<实验名>/` 是提交物(2)训练日志,**不许删**;新例外规则已允许 results.csv/args.yaml/md 入 git——跑完就 commit
4. 实验命名按注册表编号(B0/B1/E1/D/C2a...),别自造名字
5. fps 漂移:任何用 LS 帧号的脚本必须过 lsexport.py 的 fps_scale(cleansight 踩过的坑)
6. 改动走 dev 分支 PR,别直接 push main

## 5. 论文状态 → 详见 [PAPER-HANDOVER.md](PAPER-HANDOVER.md)(论文已交接给组员)

- `paper/main.tex` → `main.pdf`:**7 页完整正文**(本机 pdflatex 编译通过),含 5 张图(数据集样例/关键帧噪声/尺度差/B0 逐类崩塌/cost-accuracy)与 10 行主表;**提交前换官方 CVPR2027 模板**(文件头有说明)
- 剩余 `\pending`:仅 C2a(§5.5,待重跑)与 E5(§5.7,待 thr 扫描)两处;D/E4/C2b 已按"未跑/负结果"写实
- 答辩 PPT:`slides/ScopePatrol-defense.pptx` 17 页,由 `slides/build_deck.py` 生成 —— 改数字改脚本重跑,别手拖
- 截止 2027-01-05,elearning 三件套:代码+权重(外链)、训练日志(runs)、论文 PDF(正文 ≤8 页)

## 6. 脚本速查(pipeline/ 下)

| 脚本 | 用途 | 需 GPU? |
|---|---|---|
| 00_build_unified.py | 两组合并成 6 类数据集 | 否 |
| 01_train.py | 训练(所有实验入口) | 是 |
| 02_validate.py / 02_validate_b1.py | 验收报告 | 是 |
| 03_build_keyflags.py | 关键帧/插值标记(噪声感知数据) | 否 |
| 04_fpn_stats.py | FPN 层级证据图(GT 侧无需 GPU) | 可选 |
| 05_tiled_eval.py | E3 切片推理评测 | 是 |
| 06_visualize.py | 画廊/混淆矩阵/尺度-召回 | 是 |
| 07_stitch_demo.py | 检测回拼 demo 视频 | 是 |
| 08_collect_results.py | 汇总 runs → 论文主表 | 否 |
| 09_viewpoint_stats.py | 跨视角统计/分组 AP | 视角 AP 需 GPU |
| 10_roi_rescue.py | E5 两阶段救援(build 本机可跑) | train/eval 是 |
| 11_paste_aug.py | A3 copy-paste 数据集生成 | 否 |
| 12_paper_figures.py | 论文用图(fig1-3) | 否 |
| 13_charts.py | 论文/PPT 图表(B0 逐类条形、cost-accuracy 散点) | 否 |
| 14_ppt_figures.py | PPT 专用图(尺度/关键帧/分化哑铃/解耦谱系) | 否 |
| 15_class_cards.py | PPT 六类目标卡片 | 否 |
| utils/kf_filter.py | C2a 数据集(12-18 修正:**只过滤 train**) | 否 |

## 7. 待办队列(按截止 12-23 倒排)

### 🔴 必须完成(否则论文/PPT 留空)

- [ ] **C2a 重跑**(组员 GPU,~40 min):`git pull` 后先重建 kf50(val/test 已修正为与 B0 一致)
  ```bash
  cd pipeline
  python utils/kf_filter.py ../cleansight-yolo/unified_6cls ../cleansight-yolo/unified_6cls_kf50 ../cleansight-yolo/keyflags 0.5
  python 01_train.py unified_6cls_kf50 --exp C2a
  ```
  跑完 `git add pipeline/runs/C2a && git push`。注意查 scope_control_body 是否仍崩(首轮 0.089)。
- [ ] **E5 thr 扫描**(组员 GPU,~20 min):
  ```bash
  python 10_roi_rescue.py eval runs/E5_rescue runs/B0/weights/best.pt --thr 0.3 --limit 300
  python 10_roi_rescue.py eval runs/E5_rescue runs/B0/weights/best.pt --thr 0.4 --limit 300
  ```
  先看训练日志逐类 acc:若救援类召回≈0 → 分类器塌缩,记为真负结果,不再扫。
- [ ] **12-20 周日晚:实验截止**,不再等新数字;之后的数字只进论文(1-05)不进 PPT。

### 🟡 本地可做(无 GPU)

- [ ] C2a/E5 数字到达后:填论文 §5.5/§5.7 + 主表;填 PPT P11/P12 + 备用表 B1;删 `\pending`
- [ ] PPT 封面填成员/导师名;在装有 MiSans 的机器上过一遍字体
- [ ] 论文换官方 CVPR2027 模板(documentclass 替换,文件头有说明)
- [ ] 12-22 排练一次(10 分钟计时 + Q&A 预演,预判题见 docs/defense-outline.md §四)

### ⚪ 可选(时间富余)

- [ ] E4 mosaic-off(曦源探针 +0.027):`python 01_train.py unified_6cls --exp E4 --mosaic 0`
- [ ] 方案效果对比图(GT/B0/E1 三列):`06_visualize.py` 在 B0 与 E1 权重上各跑一次
- [ ] 跨视角分组 AP:`09_viewpoint_stats.py runs/B0/weights/best.pt`

## 7.5 Git 历史注意事项(2026-12-15 决策)

- **不要重写历史 / force push**。历史中有 4 个提交包含 64 个训练可视化图(22.4 MB),系早期 gitignore 规则路径写错(`runs/*` 应为 `pipeline/runs/*`)所致,已在 PR#7 修复并 `git rm --cached` 移出跟踪(本地文件保留)。
- **决策:保留历史不改写**——助教可能审阅 git 历史作为过程证据,重写会抹掉真实开发轨迹(含此问题的发现与修复)。代价仅为仓库 +22 MB,可接受。
- 当前 `.gitignore` 规则已验证生效;新增训练产物不会再入库。若未来确需清理,须全分支协调并通知所有克隆者,参考 `git filter-repo`。

## 8. 历史里程碑

- 11-21 仓库建立、管线精简、TODO/注册表
- 12-02 keyflags 全量覆盖、C2a 三阈值数据集、论文骨架、分析工具链 04-09
- 12-03 助教确认可用预训练权重
- 12-08 B0/B1 完成(PotassiumFl);E5 架构实验就绪;曦源调研结论入库
- 12-10 E3 完成(切片负结果)
- 12-13/14 E1/E2/E12 完成(aurora-wy):P2 分化效应发现
- 12-15 gitignore 修复(历史保留);E5 首轮(评测口径有误)
- 12-18 **D 完成 → 解耦谱系四点闭合**;C-sch1/A3 完成(负结果);E5 重跑(conf 修复);**kf_filter bug 修复(val/test 误过滤)**
- 12-18 论文 7 页 + PPT 17 页(尝试全景叙事)

## 9. 经验教训(给后来人)

1. **数据构建脚本的 split 处理要显式写死**:kf_filter 默认过滤了 val/test,一轮实验(40 min GPU)因此作废。任何生成数据集的脚本,重建后第一件事是核对三个 split 的帧数与基线一致。
2. **评测口径必须对齐**:E5 首轮大类掉分是 conf 0.25 vs 0.001;E3 与 B0 主表不同口径也要在 caption 注明。自定义评测脚本优先复用 ultralytics 的 AP 实现。
3. **研究代码先 smoke**:D 解耦头按 8.3 写、环境是 8.4,parse_model 不给自定义头注入通道 —— 组员先跑 1 epoch smoke 才没浪费全量训练。
4. **负结果要带机理**:B1/D/E3/C-sch1/A3 全是负结果,但每个都有解释,合起来支撑了"共享胜出"的主结论 —— 这比一个孤立的正结果更有说服力。

