#!/usr/bin/env python3
"""
噪声感知训练(创新点②,实验 C2):利用 keyflags 的关键帧/插值帧标记。

路径 A(数据级,零风险,先跑):build_filtered_dataset() 只保留关键帧框
占比 ≥ 阈值(或无框)的图像,生成 unified_6cls_kf 系列数据集。纯标准库,
任何 ultralytics 版本可用。

路径 B(loss 级,实验性,需 GPU smoke test):KeyflagDataset 提供每图关键帧占比,
NoiseAwareLoss 对插值帧图像的三项损失乘 w = fk*1 + (1-fk)*lambda。
⚠️ 按 ultralytics 8.3.x 的 v8DetectionLoss / BboxLoss 转写;上卡先跑:
    python 01_train.py unified_6cls --noise-aware --exp C2b-smoke --epochs 1 --batch 4
  报错则退回路径 A,并对照安装版 site-packages/ultralytics/utils/loss.py 核对签名。
"""
import shutil
from pathlib import Path

import torch

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.loss import v8DetectionLoss, BboxLoss, make_anchors
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

# 路径 A(数据级过滤)抽出到纯标准库模块,本地无需 torch 即可运行:
from utils.kf_filter import keyframe_fraction, build_filtered_dataset


# ---------------------------------------------------------------- 路径 B

class KeyflagDataset(YOLODataset):
    """训练集用:扫描每图关键帧占比,存入类级 kfw_map 供 loss 查询。"""

    kfw_map = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for lb in self.labels:
            if not isinstance(lb, dict):
                continue
            im = lb.get("im_file")
            if not im:
                continue
            p = Path(str(im))
            lbl = p.parent.parent / "labels" / p.parent.name / (p.stem + ".txt")
            if not lbl.exists():
                continue
            flags_root = p.parent.parent.parent / "keyflags"
            self.kfw_map[str(im)] = keyframe_fraction(lbl, flags_root)
        KeyflagDataset.kfw_map.update(self.kfw_map)


class NoiseAwareBboxLoss(BboxLoss):
    """BboxLoss 的噪声感知版:每图权重乘进 box/dfl 的 weight。"""

    img_w = None            # (bs,) 每图权重,由 NoiseAwareLoss 每批注入

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        if self.img_w is not None and fg_mask.any():
            idx = torch.nonzero(fg_mask)[:, 0]           # 选中锚点所属图像
            weight = weight * self.img_w[idx].to(weight.dtype).unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
        if self.dfl_loss is not None:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max),
                target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_bboxes.device)
        return loss_iou, loss_dfl


class NoiseAwareLoss(v8DetectionLoss):
    """路径 B 主 loss:v8DetectionLoss 转写,注入每图噪声权重。"""

    lam = 0.5                # 插值帧权重 λ

    def __init__(self, model):
        super().__init__(model)
        try:                                          # 把 bbox_loss 换成噪声感知版
            self.bbox_loss = NoiseAwareBboxLoss(self.bbox_loss.dfl_loss, self.bbox_loss.stride)
        except AttributeError:
            pass                                       # 结构不符则 box/dfl 不加权(仅 cls),
                                                        # 训练仍可进行
    def _img_weights(self, batch, bs, dtype):
        w = torch.ones(bs, device=self.device, dtype=dtype)
        files = batch.get("im_file") if isinstance(batch, dict) else None
        if files:
            for i, f in enumerate(files):
                fk = KeyflagDataset.kfw_map.get(str(f), 1.0)
                w[i] = fk + (1.0 - fk) * self.lam
        return w

    def __call__(self, preds, batch):
        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat(
            [xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2
        ).split((self.reg_max * 16, self.nc), 1)
        pred_scores = pred_scores.permute(0, 2, 1)
        pred_distri = pred_distri.permute(0, 2, 1)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, -1, 0.5)

        w = self._img_weights(batch, batch_size, dtype)     # ← 噪声权重
        self.bbox_loss.img_w = w                            # ← 注入 box/dfl

        batch_idx = batch["batch_idx"].view(-1, 1)
        targets = torch.cat((batch_idx, batch["cls"], batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)
        target_scores_sum = max(target_scores.sum(), 1)

        loss[1] = self.bce(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        if fg_mask.sum():
            target_bboxes /= stride_tensor
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask)

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return loss.sum() * batch_size, loss.detach()


class NoiseAwareTrainer(DetectionTrainer):
    """路径 B 的 trainer:训练集换 KeyflagDataset,criterion 换 NoiseAwareLoss。"""

    lam = 0.5

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        crit = NoiseAwareLoss(model)
        crit.lam = self.lam
        model.criterion = crit
        model.init_criterion = lambda: crit
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":                              # val/test 走默认
            return super().build_dataset(img_path, mode, batch)
        return KeyflagDataset(
            data=self.data,
            img_path=img_path,
            batch_size=batch or self.args.batch,
            augment=True,
            hyp=self.args,
            rect=False,
            cache=None,
            stride=32,
            pad=0.0,
            prefix="train: ",
            task="detect",
            classes=self.args.classes,
        )
