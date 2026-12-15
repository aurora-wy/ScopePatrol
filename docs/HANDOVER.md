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

## 2. 当前状态(12-08 深夜)

| 实验 | 状态 | 结果 |
|---|---|---|
| B0 单模型 | ✅ | mAP50 0.377;hand 0.802 / distal 0.112 / brush 0.006 / AP_small 0.051 |
| B1 双模型 | ✅ | 0.338 —— **分组输给单模型**,参数×2、FPS÷2;解耦谱系假设被证伪 |
| CPU smoke | ✅ | 全链路验证(透传/数据集/训练/验证);hand mAP50 0.905 @ 2ep/300 图 |
| E1/E12/E4/E3/D | **组员 GPU 队列** | 代码+数据全部就绪(见注册表) |
| C-sch1/A3/C-cap1/C2a | 本人已备好,同样上组员的卡 | 数据集已生成、命令在注册表 |

关键结论:识别率低是**任务固有难度**(曦源生产系统同样不达标,见 [xiyuan-yolo-findings.md](xiyuan-yolo-findings.md)),
不是流程问题;论文卖点 = 针对三个已诊断难点的系统性方法与消融。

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

## 5. 论文状态

- `paper/main.tex`:CVPR 双栏骨架,B0/B1 行已填;**提交前换官方 CVPR2027 模板**
- 已有硬数字:类别统计表、31.2% 关键率、B0/B1 主表、FPN GT 证据([fpn-stats-gt.md](fpn-stats-gt.md))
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

## 7. 待办队列(按优先级)

1. E1(P2 头)→ E12(P2+960)→ E4(mosaic_off):一条命令一个
2. E5:train + eval(裁片已就绪)
3. D 解耦双头(先 1 epoch smoke)、C2a/C2b(噪声感知,数据/代码就绪)
4. 可视化三件套 + demo 视频 + 论文填充

## 9. 剩余工作分工(12-14 更新,本机无 GPU)

### 本地已完成 / 持续可做(负责人:本项目数据侧)

- [x] 结果汇总表:runs/results_summary.md(08,注意=末 epoch 口径,论文以 acceptance_report 为准)
- [x] 论文主表 B0/B1/E1/E2/E12/E3 行已填(含 batch=4 脚注)
- [ ] 论文正文填充(方法/实验分析文字,随时可写)
- [ ] 实验结果解读与注册表维护(每个实验推送后即时更新)

### 需要 GPU 的队列(组员执行,按优先级)

| # | 实验 | 命令(pipeline/ 下) | 预计耗时 |
|---|---|---|---|
| 1 | **E5 两阶段救援 train** | `python 10_roi_rescue.py train runs/E5_rescue` | ~15 min |
| 2 | **E5 两阶段救援 eval** | `python 10_roi_rescue.py eval runs/E5_rescue runs/B0/weights/best.pt` | ~30 min |
| 3 | **D 解耦双头 smoke** | `python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D-smoke --epochs 1 --batch 4` | ~10 min;通过后再跑全量 --exp D |
| 4 | C-sch1 日程包 | `python 01_train.py unified_6cls --exp C-sch1 --cos-lr --label-smoothing 0.1 --close-mosaic 10` | ~1 h |
| 5 | C2a 噪声过滤 | `python 01_train.py unified_6cls_kf50 --exp C2a` | ~40 min(数据集小) |
| 6 | A3 copy-paste | `python 01_train.py unified_6cls_cp --exp A3` | ~1.5 h(数据集大 8k+35k 帧) |
| 7 | C-cap1 容量 | `python 01_train.py unified_6cls --weights yolo11m.pt --exp C-cap1` | ~2 h |
| 8 | E4 mosaic off | `python 01_train.py unified_6cls --exp E4 --mosaic 0` | ~1 h |
| 9 | FPN 预测侧(证据图) | `python 04_fpn_stats.py unified_6cls runs/B0/weights/best.pt` | ~10 min |
| 10 | 跨视角分组 AP | `python 09_viewpoint_stats.py runs/B0/weights/best.pt`(或最终模型) | ~20 min |
| 11 | 可视化三件套 + demo 视频 | `06_visualize.py` / `07_stitch_demo.py`(最终模型定下后) | ~30 min |

注:E2 复跑(batch≥12)与 E12 复跑视卡宽裕程度,优先级最低——负结果+混淆标注已可写入论文。

### 数据资产位置(组员机器需重建时)

- unified_6cls_cp(A3) / unified_6cls_kf*(C2a) / runs/E5_rescue/crops(E5):**不入 git**,重建命令见 experiment-registry 对应行
- keyflags:需 data/ls_exports/(向数据侧负责人索取)后跑 03_build_keyflags.py
- 每个 GPU 实验跑完:`git add pipeline/runs/<exp> && git push`——结果即时可见,也是提交物(2)
## 7.5 Git 历史注意事项(2026-12-15 决策)

- **不要重写历史 / force push**。历史中有 4 个提交包含 64 个训练可视化图(22.4 MB),系早期 gitignore 规则路径写错(`runs/*` 应为 `pipeline/runs/*`)所致,已在 PR#7 修复并 `git rm --cached` 移出跟踪(本地文件保留)。
- **决策:保留历史不改写**——助教可能审阅 git 历史作为过程证据,重写会抹掉真实开发轨迹(含此问题的发现与修复)。代价仅为仓库 +22 MB,可接受。
- 当前 `.gitignore` 规则已验证生效;新增训练产物不会再入库。若未来确需清理,须全分支协调并通知所有克隆者,参考 `git filter-repo`。

## 8. 历史里程碑

- 11-21 仓库建立、管线精简、TODO/注册表
- 12-02 keyflags 全量覆盖、C2a 三阈值数据集、论文骨架、分析工具链 04-09
- 12-03 助教确认可用预训练权重
- 12-08 B0/B1 完成(PotassiumFl);E5 架构实验就绪;曦源调研结论入库
