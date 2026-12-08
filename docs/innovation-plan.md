# 创新点优先级方案(2026-12-02 定稿)

> 配合 proposal-difficulties-and-design.md 与 TODO.md 使用。排序依据:得分性价比 = 论文价值 / 投入成本。

## 第一梯队(必做,答辩骨架)

### ① 解耦谱系研究 —— 把"大/小目标分组"从做法升级为命题
- 实验矩阵(四点连线):单模型 B0 → 解耦头(单 backbone + 双检测头,大小目标独立 assigner/loss)→ 双模型 B1 → 依附感知级联(大目标框作小目标 ROI)
- 配套低成本分析:B0 的逐 FPN level 正样本分配统计 + loss 梯度占比,把"大目标淹没小目标"做成可见证据图(论文开场图)
- 论文产物:主表(4 方案 × 逐类 AP + AP_small + FPS/参数量)+ 解耦程度-精度-成本曲线
- 成本:解耦头改结构 ~2-3 天,级联推理逻辑 ~1-2 天

### ② 插值噪声感知训练 —— 数据独有的创新点
- 数据考证结论(2026-12-02):关键帧信息可恢复!
  - LS 原始导出(input/labelstudio/id*.json)的 videorectangle.sequence 是稀疏关键帧(标注员手动下框,间隔 5~500 帧不等,origin: manual)
  - Cleansight_models/outputs/annotations-yolo11/*.json 是模型辅助稠密逐帧标注(带 conf),非关键帧来源
  - 待办:从 LS 导出 yolo-train / yolo-test 项目最新 JSON(用户操作中)
- 全量标记结果(2026-12-02,03_build_keyflags.py,含 test 基准轨道 tNN/task-id 命名):**31.2% 关键帧框(45,715)/ 68.8% 插值框(100,973)**;逐类框数(全量口径,与组员修复后的 unified 计数一致):hand 63,032 / scope_control_body 28,122 / scope_mid_section 26,022 / syringe 9,314 / scope_distal_end 16,389 / short_brush 3,809,合计 146,688;逐类关键率:hand 9.8%、scope_control_body 40.9%、scope_mid_section 51.4%、syringe 52.8%、scope_distal_end 54.6%、short_brush 20.1% —— 近 7 成监督信号是线性插值合成,噪声感知训练有充分动机
- 方法:训练时区分关键帧/插值帧标签,插值框降权或噪声容忍 loss;进阶 teacher-student 自精化
- 论文产物:消融表 + 插值框 vs 真实目标偏移可视化
- 成本:主要在数据对齐脚本;确认帧号映射用 lsexport.py 的 fps scale 逻辑(文件名 cli_XXXXXX 即真实帧号)

## 第二梯队(选做)

### ③ 依附先验后处理 —— 并入①的级联讲,不单独立项
- brush_tip ⊂ brush 的显式包含关系已随类别删除弱化;器械依附于镜体/手作为级联 ROI 先验统一叙述

### ④ 时序一致性 —— 评测维度 + 演示,非主创新
- ultralytics 自带 track;配合检测回拼 demo 视频(TODO §6)

### ⑤ 跨视角泛化(cam1/cam2)—— 只做分析不做方法
- tag_metadata.json 有现成双机位标签;一张 cross-view AP 掉点表放 discussion,一页纸成本

## 论文创新点最终表述(三句)
1. 尺度悬殊场景下检测解耦程度的系统研究:提出依附感知级联,给出成本-精度权衡曲线
2. 针对插值生成标签的结构化噪声,提出噪声感知训练策略
3. 视频场景时序一致性评测 + 跨视角泛化分析

## Baseline 协议(公平性红线)
- B0:单模型 6 类,yolo11s@640,ultralytics 全默认超参/增强,训练预算与所有后续实验一致
- B1:双模型分组,同样全默认
- 消融一次只开一个开关,其余保持 B0 配置;选型一律用 val,test 结果只进最终报告