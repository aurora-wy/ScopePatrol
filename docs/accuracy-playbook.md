# 提升准确率的常见操作 · 实验清单(2026-12-08)

> 原则(对应老师「避免调参重点」红线):只收结构性/日程性/推理侧操作,
每项标注证据与成本,消融一次只开一个开关。与 experiment-registry.md 配套,编号 C 系列(容量/日程/推理)。

## C-cap1 模型容量升级(yolo11m / yolo11l)
- 证据:曦源推荐冲刺预设 large_m_960(yolo11m+960+强增强+cos lr+label smoothing);通用规律 +1 容量档约 +2~4 mAP
- 命令:python 01_train.py unified_6cls --weights yolo11m.pt --exp C-cap1
- 成本:显存×2、时间×2;与 B0 比较时声明容量差异,主表 Params 列已有

## C-sch1 训练日程包(cos lr + label smoothing + close_mosaic)
- 证据:曦源冲刺预设同款;close_mosaic(最后 N epoch 关 mosaic)对小目标尤有效——末期见到未被 mosaic 缩小的目标
- 命令:01_train 加透传后 --cos_lr --label_smoothing 0.1 --close_mosaic 10 --exp C-sch1
- 成本:零;可与任一 E 实验叠加,但消融时单独跑

## C-res1 渐进分辨率微调(640 预训练 → 960 微调)
- 证据:小目标检测常用操作;直接 960 训练易不稳、渐进更稳且省时
- 命令:--imgsz 960 + 用 B0 权重热启动(01_train 需加 resume-weights 透传)
- 成本:半程训练;与 E2 对照

## C-tta1 TTA(测试时增强)
- 证据:ultralytics augment=True,推理 2~3 倍成本换 +1~3 mAP,零训练改动
- 命令:02_validate 传 augment=True(需透传);论文作「推理侧无训练提升」基线

## C-ens1 模型集成(B0 + D / B0 + E1)
- 证据:通用;与 B1「双模型」的区别:集成是同任务多模型平均,B1 是任务拆分——B1 输、集成赢的话是很好的 discussion
- 命令:合并预测 NMS(复用 05 的 nms)
- 成本:参数/FPS 翻倍;主要作 discussion

## C-frz1 冻结 backbone 微调(freeze 10)
- 证据:曦源 large_s_freeze 预设;小数据防过拟合;E5 的 ResNet18 阶段同样适用
- 命令:--freeze 10 透传

## C-thr1 逐类 conf 阈值校准(部署侧,不入 AP)
- 证据:曦源 Backend 生产 conf 0.25~0.3;AP 阈值无关,但部署 F1 依赖阈值
- 命令:04/06 脚本按类扫 conf;论文部署讨论段用

## 不做(及原因)

| 操作 | 原因 |
|---|---|
| 超参 grid search / evolution | 老师红线:工作重点放调参 |
| Rotate/大角度几何增强 | 固定机位,朝向稳定,引入分布外样本 |
| MixUp | 小目标检测通常负收益 |
| 在 val/test 上选权重/微调 | 数据泄漏红线 |
| 换检测框架(RT-DETR 等) | 时间不够且偏离主线;future work |

## 推荐优先级

1. C-sch1(零成本先试)→ 2. C-cap1(m 容量)→ 3. C-res1(渐进 960)→ 4. C-tta1(最后加)→ C-ens1/C-frz1 视时间
全部与 E 系列(结构主线)正交,论文呈现为「结构 × 容量/日程」两个维度。
