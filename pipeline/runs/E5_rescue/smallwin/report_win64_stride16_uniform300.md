# E5 小滑窗 64/16

均匀抽样 300 帧，sorted_imgs[i * N // 300]; 分类输入 128; 阈值 0.6; 大类=B0 conf 0.001
AP50 使用修正后的 ap_per_class 包络积分。下表是检测 AP，不是几何覆盖率。
设备 NVIDIA GeForce RTX 4090; 窗口数 299700; 耗时 1471.9s; 每帧 4906 ms
IoU≥0.5 的真实框中，真类概率>0.6: 11/19
救援类命中数 合并前 11 / 外接框后 0 / 同类 NMS 后 9

| 类别 | 外接框 AP50 | 同类 NMS AP50 |
|---|---|---|
| hand | 0.830 | 0.830 |
| scope_control_body | 0.572 | 0.572 |
| scope_mid_section | 0.427 | 0.427 |
| syringe | 0.000 | 0.000 |
| scope_distal_end | 0.000 | 0.000 |
| short_brush | 0.000 | 0.003 |
