#!/usr/bin/env python3
"""
数据集生成后的样本分布统计(训练帧粒度)。

纯扫描落盘的 label 文件(datasets/<组>/labels/{train,val}/*.txt),不解码视频、不需 torch,
因此统计是"生成完毕的数据集"的纯函数:可信、可随时独立重算(不必重建)。

  - 帧数 = label 文件数(一帧一文件);框数 = 所有文件的行数之和;class_id = 每行首列。
  - 逐类给出 train/val 帧数、框数与 val 帧占比,并对空 split / 某类 val 无样本给出提示
    (与 04_validate 的验收口径呼应)。

用法:
    python -c "from utils import stats; stats.main()"
"""
from collections import defaultdict

import yaml

from utils.common import DATASETS, load_config

SPLITS = ("train", "val", "test")


def class_names_of(group_dir, fallback):
    """类别名以该组 data.yaml 的 id 为准。config 里的短名单只在没有 data.yaml 时使用。"""
    path = group_dir / "data.yaml"
    if path.exists():
        names = yaml.safe_load(path.read_text(encoding="utf-8")).get("names")
        if isinstance(names, dict):
            return [names[k] for k in sorted(names, key=lambda x: int(x))]
        if isinstance(names, list):
            return list(names)
    return list(fallback)


def scan_group(group_dir):
    """扫描一个组的 labels/,返回 {split: {frames, boxes, cls_frames{cid}, cls_boxes{cid}}}。"""
    out = {}
    for split in SPLITS:
        d = group_dir / "labels" / split
        frames = boxes = 0
        cls_frames = defaultdict(int)
        cls_boxes = defaultdict(int)
        cls_areas = defaultdict(list)   # 归一化 w*h,全量,不抽样
        for txt in sorted(d.glob("*.txt")) if d.exists() else []:
            frames += 1
            seen = set()
            for line in txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                cid = int(parts[0])
                boxes += 1
                cls_boxes[cid] += 1
                if len(parts) >= 5:
                    cls_areas[cid].append(float(parts[3]) * float(parts[4]))
                seen.add(cid)
            for cid in seen:
                cls_frames[cid] += 1
        out[split] = {"frames": frames, "boxes": boxes,
                      "cls_frames": cls_frames, "cls_boxes": cls_boxes,
                      "cls_areas": cls_areas}
    return out


def print_distribution(group, class_names, group_dir=None):
    """打印一个组的逐类 train/val 帧/框分布 + 提示。返回扫描结果 dict。"""
    group_dir = group_dir or (DATASETS / group)
    st = scan_group(group_dir)
    tr, va = st["train"], st["val"]

    def _median(xs):
        if not xs:
            return None
        s = sorted(xs)
        n = len(s)
        m = n // 2
        return s[m] if n % 2 else (s[m - 1] + s[m]) / 2

    print(f"\n=== 样本分布 · {group}  (训练帧粒度,扫描 {group_dir}/labels) ===")
    print(f"{'类别':<22} {'train帧':>8} {'val帧':>7} {'train框':>8} {'val框':>7} {'val帧占比':>9} {'面积中位':>8}")
    print("-" * 76)
    medians = []
    for cid, name in enumerate(class_names):
        tf, vf = tr["cls_frames"].get(cid, 0), va["cls_frames"].get(cid, 0)
        tb, vb = tr["cls_boxes"].get(cid, 0), va["cls_boxes"].get(cid, 0)
        ratio = (vf / (tf + vf)) if (tf + vf) else 0.0
        areas = []
        for split in SPLITS:
            areas.extend(st[split]["cls_areas"].get(cid, []))
        med = _median(areas)
        if med is not None:
            medians.append(med)
        med_s = "—" if med is None else f"{med * 100:.2f}%"
        print(f"{name:<22} {tf:>8} {vf:>7} {tb:>8} {vb:>7} {ratio:>8.0%} {med_s:>8}")
    known = set(range(len(class_names)))
    extra = sorted(set().union(*(st[s]["cls_boxes"] for s in SPLITS)) - known)
    for cid in extra:
        print(f"{'(id ' + str(cid) + ')':<22} 标签里有这个 id,但 data.yaml 没有对应名字")
    tf_all, vf_all = tr["frames"], va["frames"]
    tb_all, vb_all = tr["boxes"], va["boxes"]
    ratio_all = (vf_all / (tf_all + vf_all)) if (tf_all + vf_all) else 0.0
    print("-" * 76)
    print(f"{'合计(帧/框)':<22} {tf_all:>8} {vf_all:>7} {tb_all:>8} {vb_all:>7} {ratio_all:>8.0%}")
    if len(medians) >= 2 and min(medians) > 0:
        print(f"  全量框面积中位数最大/最小 = {max(medians) / min(medians):.1f}×")

    # 提示:与验收口径呼应
    warns = []
    if tf_all == 0:
        warns.append("train 为空 —— 无法训练")
    if vf_all == 0:
        warns.append("val 为空 —— 无法验证/验收(04 会判 FAIL)")
    for cid, name in enumerate(class_names):
        tf, vf = tr["cls_frames"].get(cid, 0), va["cls_frames"].get(cid, 0)
        if tf + vf == 0:
            warns.append(f"类别 {name} 训练/验证都无样本")
        elif vf == 0:
            warns.append(f"类别 {name} val 无样本 —— 该类无法评估(04 会判 FAIL)")
    for w in warns:
        print(f"  ⚠️ {w}")
    return st


def main():
    cfg = load_config()
    groups = cfg["groups"]
    if not DATASETS.exists():
        raise SystemExit(f"未找到 {DATASETS},先跑 02_build_dataset.py")
    for g, class_names in groups.items():
        gdir = DATASETS / g
        if not gdir.exists():
            print(f"\n[skip] {g}: 无 {gdir}(尚未生成)")
            continue
        print_distribution(g, class_names_of(gdir, class_names), gdir)


if __name__ == "__main__":
    main()
