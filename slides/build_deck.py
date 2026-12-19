#!/usr/bin/env python3
"""
答辩 PPT 生成器(基于曦源中期答辩母版的版式;python-pptx)。
设计规范(从母版探测):13.33x7.5in;MiSans;章节标签 C00000 16pt 粗;标题 262626 28pt 粗;
正文 20pt 粗(结论句)+ 常规解读;页脚 66666 12pt;校徽右上 0.68in。
用法:python build_deck.py  →  ../slides/ScopePatrol-defense.pptx
数字口径:paper/main.tex 主表。[PENDING] 等实验补齐后替换。
"""
import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

HERE = Path(__file__).resolve().parent
TPL = HERE / "xiyuan-template.pptx"
OUT = HERE / "ScopePatrol-defense.pptx"
FIGS = HERE / "figs"

RED = RGBColor(0xC0, 0x00, 0x00)
DARKRED = RGBColor(0x7F, 0x16, 0x16)
INK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x66, 0x66, 0x66)
LGREY = RGBColor(0xBF, 0xBF, 0xBF)
FONT = "MiSans"


# ------------------------------------------------------------------ primitives
def _font(run, size, bold=False, color=INK):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    # east-asian font
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    if ea is None:
        from lxml import etree
        ea = etree.SubElement(rPr, "{http://schemas.openxmlformats.org/drawingml/2006/main}ea")
    ea.set("typeface", FONT)


def textbox(slide, x, y, w, h, text, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, line_spacing=1.1):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        _font(r, size, bold, color)
    return tb


def rich(slide, x, y, w, h, parts, size=18, align=PP_ALIGN.LEFT, line_spacing=1.15):
    """parts: [[(text, bold, color), ...], ...] 每个内层列表是一段。"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, para in enumerate(parts):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(4)
        for text, bold, color in para:
            r = p.add_run()
            r.text = text
            _font(r, size, bold, color)
    return tb


def hline(slide, x, y, w, color=RGBColor(0xD9, 0xD9, 0xD9), weight=0.75):
    ln = slide.shapes.add_connector(1, Inches(x), Inches(y), Inches(x + w), Inches(y))
    ln.line.color.rgb = color
    ln.line.width = Pt(weight)


LOGO_PATH = HERE / "_fudan_logo.png"
def _extract_logo(prs):
    """从模板第一张幻灯片取校徽(宽 < 0.8in 的小图),存为文件供 add_picture 使用。"""
    if LOGO_PATH.exists():
        return
    for s in prs.slides:
        for sh in s.shapes:
            if sh.shape_type == 13 and sh.width < Inches(0.8):
                LOGO_PATH.write_bytes(sh.image.blob)
                return
    raise SystemExit("template logo not found")


def content_slide(prs, sec, title, page, footnote=None, backup=False):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    hline(s, 0, 0.78, 13.33, color=RGBColor(0xC0, 0, 0), weight=0.75)
    s.shapes.add_picture(str(LOGO_PATH), Inches(12.57), Inches(0.05), Inches(0.68), Inches(0.68))
    textbox(s, 0.75, 0.36, 9.5, 0.32, sec, size=16, bold=True, color=RED)
    textbox(s, 0.75, 0.98, 11.83, 0.75, title, size=28, bold=True)
    textbox(s, 11.81, 7.05, 0.78, 0.25, page, size=12, color=GREY, align=PP_ALIGN.RIGHT)
    if footnote:
        textbox(s, 0.75, 7.02, 10.6, 0.3, footnote, size=12, color=GREY)
    return s


def big_number(s, x, y, label, value, sub, w=4.0):
    textbox(s, x, y, w, 0.3, label, size=14, bold=True, color=RED)
    textbox(s, x, y + 0.3, w, 0.7, value, size=36, bold=True, color=RED)
    textbox(s, x, y + 1.0, w, 0.5, sub, size=14, color=GREY)


def table(slide, x, y, w, rows, col_widths=None, header_fill=RED, font_size=13, row_h=0.34):
    nrows, ncols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(row_h * nrows))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for r in range(nrows):
        tbl.rows[r].height = Inches(row_h)
        for c in range(ncols):
            cell = tbl.cell(r, c)
            cell.text = ""
            tf = cell.text_frame
            tf.margin_left = tf.margin_right = Inches(0.06)
            p = tf.paragraphs[0]
            run = p.add_run()
            run.text = str(rows[r][c])
            if r == 0:
                _font(run, font_size, True, RGBColor(0xFF, 0xFF, 0xFF))
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
            else:
                _font(run, font_size, False, INK)
                cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r % 2 else RGBColor(0xF7, 0xF7, 0xF7)
    return tbl


# ------------------------------------------------------------------ deck
def build():
    prs = Presentation(str(TPL))
    _extract_logo(prs)
    # remove all template slides, keep slide master + layouts
    sldIdLst = prs.slides._sldIdLst
    for sldId in list(sldIdLst):
        prs.part.drop_rel(sldId.rId)
        sldIdLst.remove(sldId)

    slides = []
    # ---- 1 cover
    s = prs.slides.add_slide(prs.slide_layouts[0])
    for (x, w) in ((0.0, 1.53), (3.65, 9.68)):
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(0.71), Inches(w), Inches(0.32))
        bar.fill.solid(); bar.fill.fore_color.rgb = RED; bar.line.fill.background()
    s.shapes.add_picture(str(LOGO_PATH), Inches(1.67), Inches(0.48), Inches(1.54), Inches(0.66))
    textbox(s, 2.15, 1.29, 9.03, 0.39, "计算机视觉 课程项目答辩", size=24, color=GREY)
    textbox(s, 1.67, 2.05, 10.5, 1.9, "ScopePatrol\n内镜洗消检测的尺度悬殊与标签噪声诊断", size=40, bold=True, line_spacing=1.12)
    hline(s, 3.61, 4.45, 6.11, color=RGBColor(0xC0, 0, 0), weight=1.5)
    textbox(s, 2.08, 4.8, 9.17, 1.5, "成员:____________\n导师:____________\n2026 年 12 月 23 日", size=20, bold=True, line_spacing=1.3)
    slides.append(s)

    # ---- 2 PJ 由来
    s = content_slide(prs, "01 / 项目由来", "从曦源巡检系统的一个痛点出发:清洗台的器械与手,检测不准", "02")
    s.shapes.add_picture(str(FIGS / "ls_annotation.png"), Inches(0.75), Inches(1.8), width=Inches(7.9))
    rich(s, 9.0, 1.85, 4.0, 5.0, [
        [("背景", True, RED)],
        [("曦源「面向内镜洗消的 AI 巡检后端」:用台旁监控自动审查洗消流程是否合规。", False, INK)],
        [("第一步是检测", True, RED)],
        [("每帧识别操作者的手、内镜各段、清洗器械 —— 看似标准的 6 类检测。", False, INK)],
        [("但生产系统不达标", True, RED)],
        [("小目标 P/R 远低于阈值,最终多个类被「淘汰」出检测器。", False, INK)],
        [("我们的问题", True, RED)],
        [("为什么不达标?哪些设计真的有用? —— 不调参,先诊断。", True, INK)],
    ], size=14)
    textbox(s, 0.75, 6.7, 7.9, 0.3, "Label Studio 标注界面:视频抽帧后逐框标注(截图来自项目申请材料)", size=11, color=GREY)
    slides.append(s)

    # ---- 3 数据来源
    s = content_slide(prs, "01 / 数据来源", "自建数据集已开源:34 段视频,每 4 帧抽 1 帧,按视频划分", "03")
    s.shapes.add_picture(str(FIGS / "modelscope_page.png"), Inches(0.75), Inches(1.8), width=Inches(7.9))
    table(s, 9.0, 1.85, 3.8, [
        ["", "帧数"],
        ["train(29 段)", "23,196"],
        ["val(5 段)", "5,173"],
        ["test(benchmark)", "6,786"],
        ["合计", "35,155"],
    ], col_widths=[2.3, 1.5], font_size=14, row_h=0.5)
    rich(s, 9.0, 4.65, 3.8, 2.3, [
        [("标注", True, RED)],
        [("Label Studio,视频关键帧打框 + 线性插值;发布于 ModelScope(Apache 2.0)。", False, INK)],
        [("划分", True, RED)],
        [("按整段视频分 train/val/test,同一段视频绝不跨 split —— 无泄漏。", False, INK)],
    ], size=13)
    slides.append(s)

    # ---- 4 六类目标
    s = content_slide(prs, "01 / 检测目标", "六个类:三个大目标,三个小目标 —— 同一画面、同一模型", "04")
    cards = ["hand", "scope_control_body", "scope_mid_section", "syringe", "scope_distal_end", "short_brush"]
    for k, name in enumerate(cards):
        x = 0.55 + k * 2.05
        s.shapes.add_picture(str(FIGS / f"cls_{name}.jpg"), Inches(x), Inches(1.8), height=Inches(4.55))
    textbox(s, 0.75, 6.5, 11.83, 0.4, "左三:手、操控部、中段(大目标)。右三:注射器、内镜头端、短毛刷(小目标)—— 后面所有难点都围绕「同一模型同时服务这六类」展开。", size=12, color=GREY)
    slides.append(s)

    # ---- 5 现状(曦源对照)
    s = content_slide(prs, "01 / 现状与问题", "生产系统小目标不达标,曦源选择「淘汰转分类」", "05")
    table(s, 0.75, 1.85, 7.2, [
        ["类别", "曦源生产 P / R", "本工作 B0 AP@0.5"],
        ["hand", "0.89 / 0.84", "0.802"],
        ["scope_control_body", "0.55 / 0.57", "0.577"],
        ["scope_mid_section", "0.57 / 0.57", "0.415"],
        ["syringe", "0.46 / 0.32", "0.352"],
        ["scope_distal_end", "暂无可用指标", "0.112"],
        ["short_brush / brush_tip", "暂无可用指标", "0.006"],
    ], col_widths=[2.6, 2.4, 2.2], font_size=15, row_h=0.5)
    rich(s, 8.3, 1.95, 4.7, 4.8, [
        [("行业现状", True, RED)],
        [("曦源中期答辩:手部基本达标,内镜主体次之,清洗器械仍需补采。", False, INK)],
        [("工程决策", True, RED)],
        [("P/R < 0.3 的类从 YOLO 淘汰,转 ROI 裁片 + 分类骨干(DINOv2)做存在性判断。", False, INK)],
        [("我们的切入点", True, RED)],
        [("「为什么不达标、哪些设计真的有用」 —— 不调参,做诊断。", True, INK)],
    ], size=16)
    textbox(s, 0.75, 7.02, 10.6, 0.3, "注:曦源数据来自其 registry 评估报告与中期答辩 PPT;本工作 B0 为 val 集 best.pt。", size=12, color=GREY)
    slides.append(s)

    # ---- 6 难点一:尺度
    s = content_slide(prs, "02 / 难点诊断", "同一帧内,手与内镜头端面积相差 16 倍", "06")
    s.shapes.add_picture(str(FIGS / "ppt_scale.jpg"), Inches(0.75), Inches(1.8), height=Inches(4.95))
    rich(s, 6.1, 1.9, 6.6, 4.9, [
        [("hand 153×123 px  vs  内镜头端 34×33 px", True, RED)],
        [("同一帧、同一模型、同一次前向。训练分辨率 640 下,头端中位仅 29 px。", False, INK)],
        [("", False, INK)],
        [("逐层分布(GT 框 @640):", True, INK)],
        [("手 / 操控部 / 中段  →  P4–P5(92% 的框在大目标主导层)", False, INK)],
        [("注射器  →  P3/P4 边界(中-小目标)", False, INK)],
        [("内镜头端  →  99.8% 在 P3,尾部触 P2", True, INK)],
        [("", False, INK)],
        [("关键:类别不是简单的「大 vs 小」,而是跨三层分布 —— 帮一个不一定帮另一个。", True, RED)],
    ], size=15)
    slides.append(s)

    # ---- 7 难点二:标签噪声
    s = content_slide(prs, "02 / 难点诊断", "68.8% 的标注是插值出来的,hand 仅 9.8% 为人工", "07")
    s.shapes.add_picture(str(FIGS / "ppt_keyframe.jpg"), Inches(0.75), Inches(1.8), width=Inches(8.3))
    rich(s, 9.3, 1.9, 3.7, 4.9, [
        [("怎么来的", True, RED)],
        [("标注员只在关键帧下框(间隔 5–500 帧),导出时线性插值。", False, INK)],
        [("右图", True, RED)],
        [("4 帧之后,快速移动的手:插值框漂到了手腕;慢速的镜体几乎无偏。", True, INK)],
        [("为什么重要", True, RED)],
        [("噪声是运动相关、结构化的,不是随机噪声 —— 标准训练却把它当真值。", False, INK)],
    ], size=14)
    slides.append(s)

    # ---- 8 难点三:baseline 崩塌
    s = content_slide(prs, "02 / 难点诊断", "baseline 恰好在诊断预测的位置崩塌", "08")
    s.shapes.add_picture(str(FIGS / "fig4_b0_perclass.png"), Inches(0.75), Inches(1.85), width=Inches(8.6))
    rich(s, 9.6, 1.9, 3.4, 4.9, [
        [("协议", True, RED)],
        [("YOLO11s,全默认超参,100 ep / patience 20;选型只用 val。", False, INK)],
        [("整体", True, RED)],
        [("mAP@0.5 0.377", True, INK)],
        [("AP_small 0.051", True, INK)],
        [("读法", True, RED)],
        [("手 0.80 → 头端 0.11 → 短毛刷 0.006:小 + 少人工标注的类崩得最狠。后面每个设计都对着这张图。", False, INK)],
    ], size=14)
    slides.append(s)

    # ---- 7 尝试全景(两栏)
    s = content_slide(prs, "03 / 我们做了什么", "14 种方案逐一验证:大多数没成功,但每一个都有结论", "09")
    left = [
        ["难点① 尺度悬殊", "尝试", "结果", "结论"],
        ["", "拆成大小两个模型(曦源做法)", "✗ 0.377→0.338", "共享 > 拆分"],
        ["", "单骨干双检测头(D)", "✗ 0.325,低于 B1", "拆 assigner 削弱信号"],
        ["", "P2 高分辨率检测头", "△ +0.008;syr +0.13", "救中-小,不救最小"],
        ["", "输入分辨率 640→960", "✗ 0.349(batch=4 混淆)", "inconclusive"],
        ["", "P2 + 960 组合", "△ syr 0.535 全场最佳", "syringe 收益跨分辨率一致"],
        ["", "切片推理(SAHI 式,不重训)", "✗ 0.342→0.198 全类降", "尺度要在网络内解"],
    ]
    right = [
        ["难点②③ 与通用", "尝试", "结果", "结论"],
        ["标签噪声", "关键帧溯源(坐标精确匹配)", "✓ 68.8% 可量化", "无需 fps 换算"],
        ["", "噪声感知:过滤插值帧(C2a)", "✗ 0.326,数据量损失更大", "应降权而非丢弃"],
        ["类不平衡", "copy-paste(仅人工框做源,A3)", "✗ 0.348", "合成增强无效"],
        ["", "关闭 mosaic(E4)", "✗ 0.337,探针未复现", "mosaic 仍是正则主力"],
        ["架构", "两阶段救援:滑窗→聚类出框(E5)", "✗ 救援类 0,分类器塌缩", "盲滑窗在此场景不成立"],
        ["通用", "容量翻倍 yolo11m(C-cap1)", "≈ 0.375,≈ 基线", "容量不是瓶颈"],
        ["", "训练日程包 cos lr/label smooth", "✗ 0.361", "难点是结构性的"],
    ]
    table(s, 0.6, 1.8, 6.0, left, col_widths=[1.25, 2.35, 1.35, 1.05], font_size=11, row_h=0.5)
    table(s, 6.75, 1.8, 6.0, right, col_widths=[0.95, 2.3, 1.45, 1.3], font_size=11, row_h=0.5)
    textbox(s, 0.6, 5.65, 12.1, 0.4, "✓ 成功  △ 部分有效  ✗ 失败但可解释  … 进行中", size=12, color=GREY)
    textbox(s, 0.6, 6.05, 12.1, 0.9, "失败同样给出机理:拆分丢上下文;双头削弱训练信号;切片与训练分布错配;合成增强源太少;容量只是重新分配。\n这就是本工作的方法 —— 先诊断三个难点,再逐一验证,不调参。14 个里只有 P2 带来可解释的局部收益,而它也救不了最小的类。", size=14, bold=True, color=INK)
    slides.append(s)

    # ---- 8 尺度:五次尝试
    s = content_slide(prs, "03 / 难点① 尺度悬殊", "六种解法逐一验证:只有共享头 + P2 对中-小目标有效", "10")
    table(s, 0.75, 1.8, 6.9, [
        ["方案", "mAP@0.5", "syringe", "distal", "FPS"],
        ["B0 基线", "0.377", "0.352", "0.112", "1076"],
        ["B1 拆双模型", "0.338 ✗", "0.180", "0.138", "540"],
        ["D 单骨干双头", "0.325 ✗", "0.373", "0.031", "625"],
        ["E1 +P2 头", "0.385 △", "0.483", "0.066", "80"],
        ["E2 960 分辨率†", "0.349 ✗", "0.230", "0.061", "95"],
        ["E12 P2+960†", "0.383 △", "0.535", "0.050", "76"],
        ["E3 切片推理", "0.198 ✗", "0.086", "0.052", "23"],
    ], col_widths=[1.7, 1.1, 1.0, 1.0, 0.9], font_size=13, row_h=0.5)
    rich(s, 6.3, 4.95, 6.8, 1.9, [
        [("拆分模型", True, RED), (":小目标模型只拿到 1/4 数据、1/2 类别,丢失大目标上下文。", False, INK)],
        [("双头也不行", True, RED), (":D 同骨干拆成两个 assigner,syringe 未复现 E1 的收益 —— P2 的增益来自共享头下的额外正样本,不是解耦本身。", False, INK)],
        [("P2 分化", True, RED), (":逐层分布早已预测 —— 注射器在 P3/P4 边界受益;头端在 640 下是 P3 对象,P2 锚点带来分配竞争。", False, INK)],
        [("切片", True, RED), (":整图训练→切片内目标大 2 倍,须配合重训(SAHI 作者结论一致)。", False, INK)],
    ], size=12)
    s.shapes.add_picture(str(FIGS / "ppt_divergence.png"), Inches(6.3), Inches(1.75), width=Inches(6.2))
    textbox(s, 0.75, 6.75, 11.83, 0.3, "† E2/E12 受显存限制 batch=4(基线 16),含混淆,仅作参考不作分辨率结论。", size=11, color=GREY)
    slides.append(s)

    # ---- 9 噪声:溯源 + 感知训练
    s = content_slide(prs, "03 / 难点② 标签噪声", "噪声可精确量化,但「丢弃」是错的用法", "11")
    rich(s, 0.75, 1.85, 5.9, 5.0, [
        [("第一步:恢复溯源信息", True, RED)],
        [("数据集框 → 换回 LS 百分比坐标 → 与该视频该类关键帧框精确匹配(容差 0.03%)。", False, INK)],
        [("刻意绕开帧号:标注端 fps(常 24)≠ 真实 fps,帧号对齐会漂移 —— cleansight 踩过的坑。", False, INK)],
        [("全量结果:146,688 框中仅 31.2% 为人工放置;hand 9.8%、short_brush 20.1%。", True, INK)],
    ], size=14)
    hline(s, 0.75, 3.95, 5.9)
    rich(s, 0.75, 4.15, 5.9, 2.8, [
        [("第二步:噪声感知训练", True, RED)],
        [("数据级 C2a:过滤关键帧占比 < 0.5 的图(三档阈值数据集已备好)。", False, INK)],
        [("损失级 C2b:w = f_k + (1 − f_k)·λ,逐图降权三项损失。", False, INK)],
        [("结果(C2a 重跑,干净口径):", True, INK), ("mAP 0.326 < B0 0.377。训练集 23k→6.7k,覆盖损失盖过噪声收益。", False, INK)],
        [("有趣的细节", True, RED), (":hand(关键率最低 9.8%)是唯一提升的类(+0.03);丢数据最多的 ctrl / syringe 跌最狠。", False, INK)],
        [("解读", True, RED), (":插值框虽不精确,信息量仍为正 → 应「降权」而非「丢弃」(C2b 为 future work)。", True, INK)],
    ], size=13)
    rich(s, 7.0, 1.9, 5.6, 5.0, [
        [("为什么这是创新点", True, RED)],
        [("标准训练把所有框当真值。我们利用「标注过程本身的元信息」区分监督质量 —— 这类噪声是确定性、可恢复、运动相关的,与随机标注噪声不同。", False, INK)],
        [("诚实的边界", True, RED)],
        [("静止目标的插值框会被标为关键帧,但它们本身正确;真实插值率 ≥ 68.8%。", False, INK)],
    ], size=14)
    slides.append(s)

    # ---- 10 架构 + 类不平衡
    s = content_slide(prs, "03 / 难点③ 与架构级", "换了两条路都不通:两阶段救援与合成增强", "12")
    rich(s, 0.75, 1.85, 5.9, 3.6, [
        [("两阶段救援(E5)", True, RED)],
        [("动机:曦源生产把 P/R<0.3 的类「淘汰」出 YOLO,转 ROI 分类做存在性判断 —— 但那不可评测。", False, INK)],
        [("做法:大类 → B0;小类 → 192px 滑窗 + ResNet18 → 同类窗口 8 连通聚类 → 并集出框。", False, INK)],
        [("把它做成能算 AP 的检测,与单阶段同表对比。", True, INK)],
        [("结果:阈值 0.3 / 0.4 / 0.6 下救援类全为 0;0.3 与 0.4 输出完全相同 → 分类器塌缩到背景类(24:1 比例),不是阈值问题。", True, INK)],
        [("副作用:低阈值滑窗产生大量假阳性,压过了 B0 的大类框(ctrl 0.58→0.10)。", False, INK)],
        [("结论:盲滑窗两阶段在此场景不成立;改进方向是类加权训练 + 把 ROI 锚定到 B0 的镜体框。", True, RED)],
    ], size=12)
    hline(s, 0.75, 5.15, 5.9)
    rich(s, 0.75, 5.25, 5.9, 1.7, [
        [("类不平衡与正则(16.5×)", True, RED)],
        [("A3 copy-paste(仅人工框做源):0.348 ✗ —— brush 只有 229 个源,合成样本重复且不像真实。", False, INK)],
        [("E4 关 mosaic:0.337 ✗ —— 曦源探针结论在全量下未复现。", False, INK)],
    ], size=12)
    s.shapes.add_picture(str(FIGS / "fig5_cost_accuracy.png"), Inches(7.3), Inches(1.85), width=Inches(5.3))
    textbox(s, 7.3, 5.45, 5.3, 0.6, "成本—精度全景:B0 部署最优;E1 买中-小精度付 13× 推理;B1/E3 被支配。", size=12, color=GREY)
    slides.append(s)

    # ---- 11 结论
    s = content_slide(prs, "04 / 结论与展望", "三个可带走的发现,和诚实的边界", "13")
    for i, (n, t, d) in enumerate([
        ("01", "任何形式的解耦都不如共享", "B1 0.338、D 0.325 均劣于 B0 0.377;P2 的收益来自共享头下的额外正样本,不是解耦本身。"),
        ("02", "P2 是中-小目标的药,不是最小目标的药", "syringe +0.13 跨分辨率一致;distal_end 在所有结构变体下未救回。"),
        ("03", "标注溯源是免费的监督质量信号", "68.8% 插值框可精确识别,不需 fps 换算;噪声感知训练以此为输入。"),
    ]):
        y = 1.85 + i * 1.5
        textbox(s, 0.69, y, 0.97, 0.72, n, size=40, bold=True, color=RED)
        textbox(s, 1.88, y - 0.05, 10.6, 0.5, t, size=20, bold=True)
        textbox(s, 1.88, y + 0.45, 10.6, 0.5, d, size=14, color=GREY)
        if i < 2:
            hline(s, 0.75, y + 1.25, 11.83)
    rich(s, 0.75, 6.25, 11.83, 0.7, [
        [("Limitations:", True, RED), ("  E2/E12 的 batch=4 混淆;short_brush 在所有单阶段配置下 ≈0,无法区分方法失败 vs 类不可学;C2a 过滤无益(应降权);E5 两阶段塌缩;A3/E4/日程包/容量均无益 —— 14 种方案中仅 P2 有可解释的局部收益。", False, GREY)],
    ], size=13)
    slides.append(s)

    # ---- 12 Q&A
    s = content_slide(prs, "", "谢谢,欢迎提问", "14")
    textbox(s, 0.75, 1.9, 11.8, 1.0, "代码、数据构建脚本与全部实验日志:github.com/lhh010/ScopePatrol", size=20, bold=True)
    rich(s, 0.75, 3.0, 11.8, 3.5, [
        [("备查页", True, RED)],
        [("B1 完整主表(含 E2/E12 注脚)  ·  B2 数据与层级统计  ·  B3 曦源对照", False, INK)],
    ], size=16)
    slides.append(s)

    # ---- B1 完整主表
    s = content_slide(prs, "备用 / 完整结果", "主表:val,best.pt 口径", "B1", backup=True)
    table(s, 0.75, 1.85, 11.83, [
        ["Exp", "mAP50", "mAP", "AP_small", "hand", "ctrl", "mid", "syr", "distal", "brush", "FPS", "Params"],
        ["B0 single", "0.377", "0.120", "0.051", "0.802", "0.577", "0.415", "0.352", "0.112", "0.006", "1076", "9.43"],
        ["B1 dual-model", "0.338", "0.119", "0.031", "0.817", "0.537", "0.356", "0.180", "0.138", "0.000", "540", "18.86"],
        ["D dual-head", "0.325", "0.110", "0.043", "0.783", "0.444", "0.319", "0.373", "0.031", "0.000", "625", "9.36"],
        ["E1 +P2", "0.385", "0.133", "0.046", "0.805", "0.488", "0.462", "0.483", "0.066", "0.004", "80", "8.92"],
        ["E2 960\u2020", "0.349", "0.136", "0.016", "0.718", "0.559", "0.522", "0.230", "0.061", "0.003", "95", "9.43"],
        ["E12 P2+960\u2020", "0.383", "0.135", "0.027", "0.751", "0.526", "0.429", "0.535", "0.050", "0.008", "76", "8.92"],
        ["E3 tiled", "0.198", "0.068", "0.034", "0.521", "0.271", "0.245", "0.086", "0.052", "0.011", "23", "9.43"],
        ["A3 copy-paste", "0.348", "0.127", "0.014", "0.812", "0.685", "0.324", "0.250", "0.017", "0.000", "1076", "9.43"],
        ["C-sch1 schedule", "0.361", "0.120", "0.015", "0.787", "0.589", "0.384", "0.361", "0.037", "0.000", "1076", "9.43"],
        ["C-cap1 yolo11m", "0.375", "0.127", "0.026", "0.810", "0.449", "0.627", "0.194", "0.159", "0.000", "520", "20.1"],
        ["E4 mosaic off", "0.337", "0.116", "0.012", "0.803", "0.375", "0.384", "0.389", "0.059", "0.000", "1076", "9.43"],
        ["C2a filter", "0.326", "0.109", "0.028", "0.828", "0.283", "0.555", "0.148", "0.000", "0.000", "1005", "9.43"],
        ["E5 two-stage", "救援类=0", "—", "—", "0.814", "0.105", "0.054", "0", "0", "0", "—", "9.4+18"],
    ], col_widths=[1.75, 0.78, 0.78, 1.0, 0.72, 0.72, 0.72, 0.72, 0.78, 0.78, 0.6, 0.78], font_size=11, row_h=0.33)
    textbox(s, 0.75, 6.75, 11.8, 0.3, "\u2020 batch=4(B0 为 16),含混淆。E3 为同脚本切片臂,整图臂 0.342/0.113/0.054/125 FPS。", size=12, color=GREY)
    slides.append(s)

    # ---- B2 数据与层级
    s = content_slide(prs, "备用 / 数据", "数据统计与关键帧恢复", "B2", backup=True)
    table(s, 0.75, 1.85, 5.9, [
        ["Class", "boxes", "median area", "keyframe"],
        ["hand", "63,032", "2.74%", "9.8%"],
        ["scope_control_body", "28,122", "3.42%", "40.9%"],
        ["scope_mid_section", "26,022", "3.18%", "51.4%"],
        ["syringe", "9,314", "1.22%", "52.8%"],
        ["scope_distal_end", "16,389", "0.34%", "54.6%"],
        ["short_brush", "3,809", "0.39%", "20.1%"],
        ["total", "146,688", "—", "31.2%"],
    ], col_widths=[2.3, 1.2, 1.2, 1.2], font_size=13)
    table(s, 7.0, 1.85, 5.6, [
        ["GT 框 @640", "P2", "P3", "P4", "P5"],
        ["hand", "0", "41", "39,900", "10,467"],
        ["ctrl_body", "0", "8", "16,695", "6,416"],
        ["mid_section", "0", "0", "18,059", "4,904"],
        ["syringe", "0", "350", "7,781", "299"],
        ["distal_end", "0", "13,589", "26", "0"],
        ["short_brush", "0", "1,743", "661", "2"],
    ], col_widths=[1.6, 1.0, 1.0, 1.0, 1.0], font_size=13)
    textbox(s, 0.75, 5.3, 11.8, 1.5, "关键帧恢复:数据集框 → LS 百分比坐标 → 与该视频该类关键帧框精确匹配(容差 0.03%)。不使用帧号,规避标注端 fps 与真实 fps 的漂移(cleansight 踩过的坑)。静态目标的插值框会被标为关键帧,但这类框本身正确,不影响结论方向。", size=13, color=GREY)
    slides.append(s)

    # ---- B3 曦源对照
    s = content_slide(prs, "备用 / 外部对照", "曦源对照 与 跨视角分析", "B3", backup=True)
    table(s, 0.75, 1.85, 11.83, [
        ["口径", "hand", "ctrl", "mid", "syr", "distal", "brush"],
        ["曦源生产 v1(registry)", "0.773", "0.125", "0.668", "—", "—", "—"],
        ["曦源探针最优(2000 图 @8 ep)", "0.860", "0.617", "0.501", "0.483", "0.180", "0.002"],
        ["本工作 B0(全量 100 ep)", "0.802", "0.577", "0.415", "0.352", "0.112", "0.006"],
    ], col_widths=[3.5, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], font_size=13)
    table(s, 0.75, 3.45, 5.6, [
        ["跨视角(test 轨,B0)", "cam1", "cam2"],
        ["mAP@0.5", "0.195", "0.149"],
        ["syringe", "0.000", "0.028"],
        ["scope_distal_end", "0.000", "0.068"],
    ], col_widths=[2.6, 1.5, 1.5], font_size=13, row_h=0.4)
    textbox(s, 0.75, 5.55, 5.6, 0.6, "右前机位(cam2)小目标近乎全灭;视角是未建模的额外难度来源。", size=12, color=GREY)
    rich(s, 6.75, 3.5, 5.9, 3.2, [
        [("读法", True, RED)],
        [("同一量级;曦源生产版 ctrl 仅 0.125。小目标低是任务固有难度,不是流程问题 —— 这正是我们做诊断的前提。", False, INK)],
        [("借鉴", True, RED)],
        [("曦源探针:mosaic_off 对 distal_end 有利(0.180 vs 0.153)→ 本工作 E4;其 small_s_1280_p2 预设从未跑出正式结果 → 本工作 E12 补上。", False, INK)],
    ], size=14)
    slides.append(s)

    prs.save(str(OUT))
    print("saved:", OUT, "slides:", len(prs.slides))


if __name__ == "__main__":
    build()