# TODO · ScopePatrol

> 进度标记:`[ ]` 未开始 / `[~]` 进行中 / `[x]` 完成。长期路线见 [docs/proposal-difficulties-and-design.md](docs/proposal-difficulties-and-design.md)。

## 0. 环境与数据准备(数据侧 12-08 全部完成,CPU smoke 验证通过)

- [x] 训练参数透传(cos_lr/label_smoothing/close_mosaic/mosaic/scale/freeze)已加入 01_train.py
- [x] A3 copy-paste 数据集(8,000 增强帧,三类均衡 ~5,300 实例,粘贴源=keyframe 人工框)
- [x] C2a 三阈值数据集 / keyflags / E5 裁片(见注册表)
- [x] GPU 分工:E 系列组员;C/A 系列命令就绪上组员的卡

- [x] ~~问助教预训练权重~~ → ✅ 已同意允许 COCO 预训练初始化,按原计划执行

- [x] 本机 RTX 4090 已跑通 ultralytics(`.venv`,COCO 权重 `pipeline/yolo11s.pt`)
- [x] 确认 `cleansight-yolo` 数据集完整性(group1 35,090 帧 / group2 24,354 帧)
- [x] 编写合并脚本:两组合并为统一 6 类数据集(类别重映射 + 统一 data.yaml),供单模型实验用
- [x] `utils/stats.py` 跑一遍全量标签统计,把数字固化进报告(现有统计是采样的)

## 1. Baseline(必做,报告的对照基线)

- [x] **B0 主 baseline**:完成(12-08)mAP50 0.377;hand 0.802 但 scope_distal_end 0.112 / short_brush 0.006 / AP_small 0.051 —— 小类崩塌,难度假设被证实
- [x] 工具链就绪:04 FPN 证据图 / 05 切片评测 / 06 可视化套件 / 07 demo 回拼 / 08 结果汇总;论文骨架 paper/main.tex(硬数字已填,官方模板待替换)
- [x] **B1**:双模型分组(曦源现状:group1 + group2 各一套 yolo11s @640)— 命令:01_train.py group1_large group2_small --exp B1
- [x] 汇总两组 baseline 的逐类 AP / AP_small / mAP@0.5 / mAP@0.5:0.95 / FPS / 参数量(论文主表;B0 9,430,114 参数,B1 两模型合计 18,857,906)

## 2. 对比实验(核心:同图 ~40× 尺度悬殊怎么解;实验编号见 docs/experiment-registry.md)

- [x] **E1**:P2 头完成(12-13):0.385;syringe +0.131 稳定收益,distal_end 反降,P2 锚点代价 FPS ÷13
- [x] **E2**:960 完成(12-14,⚠️batch=4 混淆):0.349 低于 B0;batch≥12 复跑为低优先级可选项
- [x] **E3**:单模型 + **切片推理**(SAHI 式 tile + 合并;训练 @640,推理切块)。val 5173、tile 320:切片 mAP50 0.198 / mAP50-95 0.068 / AP_small 0.034 / FPS 23;同脚本整图 0.342 / 0.113 / 0.054 / FPS 125。论文主表 E3 行是切片这一列
- [x] E12(P2+960)完成(12-14,⚠️batch=4):0.383,syr 0.535 全场最佳,distal 仍无救 → 最小类转向 E5 两阶段架构
- [ ] 统一评测协议:val 选型、test 报告;**AP_small(area<32²)单独汇报**,证明提升来自小目标
- [ ] 结论:双模型分组(B1)是工程妥协还是真有优势 → 写进报告讨论

## 2.5 创新点:插值噪声感知训练(优先级见 docs/innovation-plan.md ②)

- [x] 数据考证:LS 原始导出的稀疏 sequence = 关键帧,可恢复(2026-12-02)
- [ ] 从 LS 导出 yolo-train / yolo-test 最新 JSON(进行中)
- [x] 关键帧/插值帧标记生成脚本(03_build_keyflags.py,坐标精确匹配法,无需 fps 换算)
  - 全量统计(含 test 基准轨道,按 LS task id 命名匹配):**31.2% 关键帧框 / 68.8% 插值框**;hand 9.8%、short_brush 20.1% 关键率
- [ ] ⚠️ fps 漂移红线(cleansight 踩过的坑):LS 帧号(标注端 fps,常 24)≠ 数据集帧号(真实解码帧);**任何要用 LS 帧号的脚本必须经 lsexport.py 的 fps_scale 换算**。当前脚本(00/03)均用文件名/坐标匹配,不接触帧号换算,安全;未来 demo 回拼视频输出 fps 按 源fps/stride≈7.5 计算
- [ ] 插值框降权 loss / teacher-student 自精化实验(C2a 数据级零风险;C2b loss 级为研究代码,先 smoke test;代码已写好:utils/noise_aware.py)

## 3. 创新点①的消融矩阵:针对性增强(每个对应一个已诊断的失效模式)

- [ ] **A3 copy-paste**:小类框粘贴增广(brush 3,809 框仅 2.6%)→ 针对 14× 类不平衡;曦源有同名预设
- [ ] **E4 mosaic_off**:mosaic 把小目标再缩 0.5-1×;曦源探针 distal_end +0.027 → 针对小目标尺度
- [ ] **A5 困难条件子集分析**(修订:ec_tags 仅 test 轨有,训练侧条件增强不可行):最终模型在 dark/glare_water/fast_blur 子集上分别算 AP,量化成像困难的代价 → 论文 discussion;与 keyframes 噪声感知同属"利用数据集元信息"脉络
- [ ] **A6 scale 抖动**:--scale 0.9 多尺度 → 针对 40× 尺度悬殊
- [ ] 汇总:一张消融表,每个增强一行(ΔAP 逐类),论文一页讲完——不写成调参

## 4. 创新点二:层级化后处理(部分-整体结构)

- [ ] 利用标注结构:brush_tip ⊂ short_brush 的包含关系,实现 hierarchical NMS / 一致性约束
- [ ] control_body 与 mid_section 的"同镜体"连接先验,减少相邻类混淆
- [ ] 消融:开/关后处理的逐类 precision/recall 对比

## 5. 创新点三:时序一致性评测

- [ ] 接入 ByteTrack 做帧间平滑,减少类别跳变
- [ ] 定义并实现时序一致性指标(相邻帧类别跳变率、ID switch、轨迹级 AP)
- [ ] 对比:纯帧级检测 vs +跟踪平滑,静态 mAP 与时序指标双维度报告

## 6. 报告与交付

- [ ] 实验记录模板(每次 run 记录配置/指标,自动汇总成表)
- [ ] 可视化:困难样例(小目标、遮挡、反光)的检测结果对比图
- [ ] **汇报可视化(最终答辩用)**:
  - [ ] 逐类检测效果画廊(每类挑好/坏各几张,对应论文定性分析)
  - [ ] 方法对比动图/拼图:B0 vs 各设计在同一帧上的检测差异
  - [ ] 混淆矩阵(大目标组内、小目标组内相邻类混淆)
  - [ ] 尺度-精度曲线:box 面积分桶 vs AP,直观展示"40× 尺度鸿沟"
  - [ ] demo 视频:连续洗消片段逐帧检测 + ByteTrack 轨迹叠加(现场演示用)
  - [ ] **检测结果回拼视频**:文件名自带视频 ID + 帧号(`cli_` 后数字),按视频分组、帧号排序还原时间序列,ffmpeg/OpenCV 编码成带框演示视频;优先用 train/val 段(test 画面只进最终报告);注意 stride=4 下成片约 7.5fps 快进效果
  - [ ] 训练过程曲线汇总(loss/mAP,ultralytics results.png 拼版)
- [ ] 撰写最终报告:难点 → 设计 → 实验 → 结论
- [ ] 整理 repo(README 更新进度;runs 按"论文表格编号"命名,不删训练日志)

## 7. 提交物(截止 2027-01-05,elearning)

- [ ] 代码 + checkpoint(权重传外部存储,README 放链接)
- [ ] 训练日志汇总(runs/*/results.csv + curves,对应论文实验编号)
- [ ] 课程论文:CVPR2027 双栏,正文 ≤ 8 页,第 14 周前出初稿框架
- [ ] 确认:test 结果只进最终报告,选型全部用 val(红线)
