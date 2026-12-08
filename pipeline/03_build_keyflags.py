#!/usr/bin/env python3
"""
为 unified_6cls 的每个标签框打关键帧/插值帧标记(创新点②:插值噪声感知训练的数据基础)。

原理(无需 fps 换算,规避漂移):
  LS 导出的 videorectangle.sequence 只存关键帧;建数据集时关键帧处的框是
  关键帧值的逐字拷贝,中间帧为线性插值合成值。因此把数据集框换回 LS 百分比
  坐标后,与该视频该类所有关键帧框比对:完全一致(容差内)= 关键帧框(1),
  否则 = 插值框(0)。

输出:cleansight-yolo/keyflags/<split>/<同名>.txt,与标签文件逐行对应,每行 1/0。

用法(在 pipeline/ 下执行,仅标准库):
    python 03_build_keyflags.py                # 默认读 ../data/ls_exports/project-*.json
    python 03_build_keyflags.py <导出目录>
"""
import json
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent          # pipeline/
REPO_ROOT = PKG_ROOT.parent                        # ScopePatrol/
DATASETS = REPO_ROOT / 'cleansight-yolo'

EXPORT_DIR = REPO_ROOT / 'data' / 'ls_exports'
UNIFIED = DATASETS / 'unified_6cls'
OUT = DATASETS / 'keyflags'
NAMES = ['hand', 'scope_control_body', 'scope_mid_section',
         'syringe', 'scope_distal_end', 'short_brush']
SPLITS = ('train', 'val', 'test')
EPS = 0.03          # 百分比容差:框坐标一致判定(0.03% ≈ 像素级)


def load_keyframes():
    """返回 ({视频前缀: {类: 框}}, {task_id: 视频前缀})。

    文件名两种约定:
      train/val 轨道: {seq}_{8位hash}-cli_{帧号}     → 按 hash 前缀索引
      test 基准轨道: t{task_id}_{帧号}               → 按 LS task id 索引
    """
    index, task2prefix = {}, {}
    for p in sorted(EXPORT_DIR.glob('project-*.json')):
        for task in json.load(open(p, encoding='utf-8')):
            video = (task.get('data') or {}).get('video', '')
            if not video:
                continue
            prefix = Path(video).name.split('-')[0]
            task2prefix[task.get('id')] = prefix
            by_cls = index.setdefault(prefix, {})
            for ann in task.get('annotations') or []:
                for res in ann.get('result') or []:
                    if res.get('type') != 'videorectangle':
                        continue
                    v = res['value']
                    labs = v.get('labels') or []
                    if not labs:
                        continue
                    boxes = by_cls.setdefault(labs[0], [])
                    for k in v.get('sequence', []):
                        boxes.append((k['x'], k['y'], k['width'], k['height']))
    return index, task2prefix


def to_ls_percent(cx, cy, w, h):
    return ((cx - w / 2) * 100, (cy - h / 2) * 100, w * 100, h * 100)


def is_keyframe(kfs, x, y, w, h):
    for kx, ky, kw, kh in kfs:
        if (abs(x - kx) < EPS and abs(y - ky) < EPS
                and abs(w - kw) < EPS and abs(h - kh) < EPS):
            return True
    return False


def main():
    global EXPORT_DIR
    if len(sys.argv) > 1:
        EXPORT_DIR = Path(sys.argv[1])
    kfx, task2prefix = load_keyframes()
    print('关键帧索引: %d 个视频(含 %d 个 task id 映射)' % (len(kfx), len(task2prefix)))

    stats = {n: [0, 0] for n in NAMES}
    for split in SPLITS:
        lbl_dir = UNIFIED / 'labels' / split
        out_dir = OUT / split
        out_dir.mkdir(parents=True, exist_ok=True)
        files = 0
        for lbl in sorted(lbl_dir.glob('*.txt')):
            stem = lbl.stem
            if stem.startswith('t') and stem.split('_', 1)[0][1:].isdigit():
                prefix = task2prefix.get(int(stem.split('_', 1)[0][1:]))   # t{task_id}_{frame}
            else:
                prefix = stem.split('-')[0].split('_', 1)[-1]              # {seq}_{hash}-cli_{frame}
            by_cls = kfx.get(prefix)
            if by_cls is None:
                print('  [warn] %s: 视频前缀 %s 不在导出中' % (lbl.name, prefix))
                continue
            flags = []
            for line in lbl.read_text(encoding='utf-8').splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                name = NAMES[int(p[0])]
                kfs = by_cls.get(name, [])
                x, y, w, h = to_ls_percent(*(float(v) for v in p[1:5]))
                hit = is_keyframe(kfs, x, y, w, h) if kfs else False
                flags.append('1' if hit else '0')
                stats[name][0 if hit else 1] += 1
            (out_dir / lbl.name).write_text('\n'.join(flags) + '\n' if flags else '', encoding='utf-8')
            files += 1
        print('  %s: %d 个标签文件 -> %s' % (split, files, out_dir))

    print('\n=== 关键帧/插值框统计(论文用)===')
    tot_k = tot_i = 0
    for n, (k, i) in stats.items():
        tot_k += k; tot_i += i
        frac = k / (k + i) if (k + i) else 0
        print('  %-20s keyframe=%6d interp=%6d  key率=%.1f%%' % (n, k, i, frac * 100))
    print('  %-20s keyframe=%6d interp=%6d  key率=%.1f%%' % ('TOTAL', tot_k, tot_i, tot_k / max(1, tot_k + tot_i) * 100))


if __name__ == '__main__':
    main()