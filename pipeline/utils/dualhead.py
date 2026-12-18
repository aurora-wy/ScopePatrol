#!/usr/bin/env python3
"""
解耦双检测头(实验 D):DualDetect 模块 + DecoupledLoss + DecoupledTrainer。

结构:单 backbone/neck 输出 P2-P5 → 两个 ultralytics Detect 头:
  head_large(P3,P4,P5): hand / scope_control_body / scope_mid_section(统一类 0-2)
  head_small(P2,P3,P4): syringe / scope_distal_end / short_brush(统一类 3-5,内部映射 0-2)
两个头各自独立 assigner + v8 loss;推理时拼成 (B, 4+6, anchors) 走标准 NMS。

针对 ultralytics 8.4:parse_model 只给内置 Detect 注入通道;训练输出是
{"boxes","scores","feats"} 字典;loss 第二项是 dict 而不是 3 维向量。

smoke test:
    python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D-smoke --epochs 1 --batch 4
通过标准:能完成 1 epoch、02_validate.py 能出 mAP。
val loss 来自双头拆分,与单头不可直接比;以 mAP 为准。
"""
import inspect
from pathlib import Path

import torch
import torch.nn as nn

import ultralytics.nn.tasks as tasks
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

CLASSES_LARGE = (0, 1, 2)   # hand, scope_control_body, scope_mid_section
CLASSES_SMALL = (3, 4, 5)   # syringe, scope_distal_end, short_brush


class DualDetect(nn.Module):
    """两个 Detect 的组合;输入特征顺序 [P2, P3, P4, P5]。"""

    export = False
    end2end = False
    format = None
    max_det = 300

    def __init__(self, nc=6, reg_max=16, end2end=False, ch=()):
        super().__init__()
        if end2end:
            raise ValueError("DualDetect 不使用 end2end 头")
        if len(ch) != 4:
            raise ValueError(f"DualDetect 期望 4 路输入 [P2,P3,P4,P5],得到 {len(ch)}")
        self.nc = nc
        self.reg_max = reg_max
        self.nl = 4
        self._strides_ready = False
        # 签名与 8.4 Detect 对齐,但两个头都不建 one2one 分支
        self.head_large = Detect(nc=3, reg_max=reg_max, end2end=False, ch=list(ch[1:]))   # P3,P4,P5
        self.head_small = Detect(nc=3, reg_max=reg_max, end2end=False, ch=list(ch[:3]))   # P2,P3,P4

    def forward(self, x):
        if len(x) != 4:
            raise ValueError(f"DualDetect 期望 4 个特征图,得到 {len(x)}")
        small_in = [x[0], x[1], x[2]]
        large_in = [x[1], x[2], x[3]]
        raw_s = self.head_small.forward_head(small_in, **self.head_small.one2many)
        raw_l = self.head_large.forward_head(large_in, **self.head_large.one2many)
        packed = {"feats": x, "small": raw_s, "large": raw_l}
        if self.training:
            return packed
        y_l = self.head_large._inference(raw_l)   # (B, 4+3, A_large)
        y_s = self.head_small._inference(raw_s)   # (B, 4+3, A_small)
        y = torch.cat((self._pad_classes(y_l, 0), self._pad_classes(y_s, 3)), dim=2)
        return y if self.export else (y, packed)

    def _pad_classes(self, y, offset):
        """(B, 4+3, A) → (B, 4+nc, A),3 个类分数写到 offset 处,其余类为 0。"""
        out = y.new_zeros(y.shape[0], 4 + self.nc, y.shape[2])
        out[:, :4] = y[:, :4]
        out[:, 4 + offset:4 + offset + (y.shape[1] - 4)] = y[:, 4:]
        return out


class _LossShim:
    """把单个 Detect 头交给 v8DetectionLoss。不用 nn.Module,避免把头从主模型里挪走。"""

    def __init__(self, hyp, detect):
        self.args = hyp
        self.model = [detect]
        self._detect = detect

    def parameters(self):
        return self._detect.parameters()


class DecoupledLoss:
    """统一 6 类目标拆成大/小两组,分别喂给两个 v8 loss,再取平均。"""

    def __init__(self, model):
        head = model.model[-1]
        if not isinstance(head, DualDetect) or not head._strides_ready:
            raise RuntimeError("DualDetect stride 尚未写入,不能建 loss")
        hyp = model.args
        self.crit_large = v8DetectionLoss(_LossShim(hyp, head.head_large))
        self.crit_small = v8DetectionLoss(_LossShim(hyp, head.head_small))

    def __call__(self, preds, batch):
        if isinstance(preds, tuple):
            preds = preds[1]
        cls = batch["cls"].view(-1)
        m_l = cls < 3
        m_s = ~m_l

        def sub_batch(mask, shift):
            b = {k: v for k, v in batch.items() if torch.is_tensor(v)}
            b["cls"] = (batch["cls"][mask] - shift).reshape(-1, 1)
            b["bboxes"] = batch["bboxes"][mask]
            b["batch_idx"] = batch["batch_idx"][mask]
            return b

        loss_l, items_l = self.crit_large(preds["large"], sub_batch(m_l, 0))
        loss_s, items_s = self.crit_small(preds["small"], sub_batch(m_s, 3))
        items = {k: (items_l[k] + items_s[k]) * 0.5 for k in items_l}
        return (loss_l + loss_s) * 0.5, items


def _bind_stride(detect, stride):
    """Detect.stride 在 8.4 里是普通属性,注册成 buffer 后才会跟着模型 .to(device)。"""
    stride = stride.detach().float().clone()
    if "stride" in detect.__dict__:
        del detect.__dict__["stride"]
    if "stride" in detect._buffers:
        detect.stride = stride
    else:
        detect.register_buffer("stride", stride)
    detect.shape = None


def prepare_dual_head(model):
    """用一次 dummy forward 量出 P2-P5 的 stride,写到两个头上并初始化 bias。"""
    head = model.model[-1]
    if not isinstance(head, DualDetect) or head._strides_ready:
        return
    was = model.training
    model.eval()
    device = next(model.parameters()).device
    feats = None

    def _capture(_module, inputs, _output):
        nonlocal feats
        feats = inputs[0]

    hook = head.register_forward_hook(_capture)
    with torch.no_grad():
        model.predict(torch.zeros(1, 3, 256, 256, device=device))
    hook.remove()
    if not isinstance(feats, list) or len(feats) != 4:
        raise RuntimeError(f"DualDetect 未收到 4 路特征,得到 {type(feats)}")
    strides = torch.tensor([256.0 / f.shape[-2] for f in feats], dtype=torch.float32)
    _bind_stride(head.head_small, strides[:3])
    _bind_stride(head.head_large, strides[1:])
    head.head_small.bias_init()
    head.head_large.bias_init()
    head._strides_ready = True
    model.train(was)


class DecoupledTrainer(DetectionTrainer):
    """训练 D 实验:加载 yolo11s 能对上的权重,并在上卡之后挂上双头 loss。"""

    _weights = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        weights = self._weights if weights is None else weights
        if isinstance(weights, (str, Path)):
            weights, _ = load_checkpoint(weights)
        model = super().get_model(cfg, weights, verbose)
        prepare_dual_head(model)
        return model

    def _setup_train(self):
        super()._setup_train()
        raw = unwrap_model(self.model)
        prepare_dual_head(raw)
        raw.criterion = DecoupledLoss(raw)


def _patch_init_criterion():
    """验证走 EMA 副本,上面没有训练时挂的 criterion,会退回 DetectionModel.init_criterion。"""
    if getattr(DetectionModel.init_criterion, "_dual_detect", False):
        return
    original = DetectionModel.init_criterion

    def init_criterion(self):
        head = self.model[-1]
        if isinstance(head, DualDetect):
            prepare_dual_head(self)
            return DecoupledLoss(self)
        return original(self)

    init_criterion._dual_detect = True
    DetectionModel.init_criterion = init_criterion


def register():
    """把 DualDetect 注册进 parse_model,并让它走 Detect 的通道注入分支。"""
    tasks.DualDetect = DualDetect
    _patch_init_criterion()
    if getattr(tasks.parse_model, "_dual_detect", False):
        return DualDetect
    src = inspect.getsource(tasks.parse_model)
    needle = "Detect,\n                WorldDetect,"
    if needle not in src:
        raise RuntimeError("ultralytics parse_model 布局变了,DualDetect 通道注入没有挂上")
    src = src.replace(needle, "Detect,\n                DualDetect,\n                WorldDetect,", 1)
    exec(src, tasks.__dict__)
    tasks.parse_model._dual_detect = True
    return DualDetect


register()
