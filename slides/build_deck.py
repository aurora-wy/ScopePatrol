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
FIGS = HERE.parent / "paper" / "figs"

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

    # ---- 2 背景与任务
    s = content_slide(prs, "01 / 背景与任务", "来自真实巡检系统的 6 类检测,35k 帧视频级 split", "02")
    s.shapes.add_picture(str(FIGS / "fig1_dataset.jpg"), Inches(0.75), Inches(1.85), width=Inches(7.6))
    rich(s, 8.7, 1.9, 4.3, 4.8, [
        [("数据", True, RED)],
        [("ModelScope cleansight-yolo,内镜洗消台旁监控视频,每 4 帧抽 1 帧;", False, INK)],
        [("23,196 / 5,173 / 6,786", True, INK), (" 帧(train/val/test),按整段视频划分,无泄漏。", False, INK)],
        [("任务", True, RED)],
        [("6 类目标检测:手、内镜操控部、内镜中段(大目标);注射器、内镜头端、短毛刷(小目标)。输出框 + 置信度。", False, INK)],
        [("为什么要研究", True, RED)],
        [("曦源生产系统的 YOLO 在小目标上不达标,最终把 4 个小类「淘汰」出检测器。我们把这个问题当研究问题做。", False, INK)],
    ], size=15)
    slides.append(s)

    # ---- 3 现状(曦源对照)
    s = content_slide(prs, "01 / 现状与问题", "生产系统小目标不达标,曦源选择「淘汰转分类」", "03")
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

    # ---- 4 难点一:尺度
    s = content_slide(prs, "02 / 难点诊断", "同图 33 倍尺度差,跨三个 FPN stride", "04")
    s.shapes.add_picture(str(FIGS / "fig3_scale.jpg"), Inches(0.75), Inches(1.85), width=Inches(5.3))
    rich(s, 6.4, 1.9, 6.5, 4.9, [
        [("hand 102×181 px  vs  distal_end 34×26 px", True, RED)],
        [("同一帧、同一模型、同一次前向。", False, INK)],
        [("", False, INK)],
        [("逐层分布(GT 框 @640):", True, INK)],
        [("hand / ctrl / mid  →  P4–P5(92% 的框在大目标主导层)", False, INK)],
        [("syringe  →  P3/P4 边界(中-小目标)", False, INK)],
        [("distal_end  →  99.8% 在 P3,尾部触 P2", True, INK)],
        [("", False, INK)],
        [("关键:类别不是简单的「大 vs 小」,而是跨三层分布 —— 帮一个不一定帮另一个。", True, RED)],
    ], size=15)
    slides.append(s)

    # ---- 5 难点二:标签噪声
    s = content_slide(prs, "02 / 难点诊断", "68.8% 的标注是插值出来的,hand 仅 9.8% 为人工", "05")
    s.shapes.add_picture(str(FIGS / "fig2_keyframe.jpg"), Inches(0.75), Inches(1.85), width=Inches(8.4))
    rich(s, 9.4, 1.9, 3.6, 4.9, [
        [("怎么来的", True, RED)],
        [("标注员只在关键帧下框(间隔 5–500 帧),导出时线性插值。", False, INK)],
        [("怎么恢复", True, RED)],
        [("数据集框换回 LS 百分比坐标,与该视频该类的关键帧精确匹配(容差 0.03%)。不碰帧号,规避 fps 漂移。", False, INK)],
        [("为什么重要", True, RED)],
        [("右图:快速移动的手,插值框漂到手腕;慢速镜体几乎无偏 —— 噪声是运动相关的、结构化的。", False, INK)],
    ], size=14)
    slides.append(s)

    # ---- 6 难点三:baseline 崩塌
    s = content_slide(prs, "02 / 难点诊断", "baseline 恰好在诊断预测的位置崩塌", "06")
    s.shapes.add_picture(str(FIGS / "fig4_b0_perclass.png"), Inches(0.75), Inches(1.85), width=Inches(8.6))
    rich(s, 9.6, 1.9, 3.4, 4.9, [
        [("协议", True, RED)],
        [("YOLO11s,全默认超参,100 ep / patience 20;选型只用 val。", False, INK)],
        [("整体", True, RED)],
        [("mAP@0.5 0.377", True, INK)],
        [("AP_small 0.051", True, INK)],
        [("读法", True, RED)],
        [("hand 0.80 → distal 0.11 → brush 0.006:小 + 少人工标注的类崩得最狠。预测与结果一致 —— 后面每个设计都对着这张图。", False, INK)],
    ], size=14)
    slides.append(s)

    # ---- 7 解耦谱系:B1
    s = content_slide(prs, "03 / 方法与实验", "分组训练反而更差:共享特征 > 拆分模型", "07")
    table(s, 0.75, 1.85, 6.4, [
        ["", "B0 单模型", "B1 双模型分组"],
        ["mAP@0.5", "0.377", "0.338"],
        ["AP_small", "0.051", "0.031"],
        ["syringe AP", "0.352", "0.180"],
        ["distal_end AP", "0.112", "0.138"],
        ["参数量", "9.43 M", "18.86 M"],
        ["FPS", "1076", "540"],
    ], col_widths=[2.2, 2.1, 2.1], font_size=16, row_h=0.55)
    rich(s, 7.6, 1.95, 5.4, 4.9, [
        [("结论", True, RED)],
        [("生产系统的大小目标分组是工程妥协,不是精度最优。", True, INK)],
        [("为什么", True, RED)],
        [("小目标模型只拿到 1/4 数据、1/2 类别,且丢失大目标提供的场景上下文;唯一受益类 distal +0.026 不足以补偿。", False, INK)],
        [("推论", True, RED)],
        [("解耦必须保留共享特征 → 单 backbone 双检测头(D 实验)。", False, INK)],
    ], size=16)
    slides.append(s)

    # ---- 8 P2 分化
    s = content_slide(prs, "03 / 方法与实验", "P2 头救回 syringe(+0.13),救不了最小类", "08")
    table(s, 0.75, 1.85, 6.4, [
        ["AP@0.5", "B0", "E1 +P2", "E12 P2+960\u2020"],
        ["hand", "0.802", "0.805", "0.751"],
        ["scope_mid_section", "0.415", "0.462", "0.429"],
        ["syringe", "0.352", "0.483", "0.535"],
        ["scope_distal_end", "0.112", "0.066", "0.050"],
        ["short_brush", "0.006", "0.004", "0.008"],
        ["mAP@0.5 / FPS", "0.377 / 1076", "0.385 / 80", "0.383 / 76"],
    ], col_widths=[2.2, 1.4, 1.4, 1.4], font_size=15, row_h=0.5)
    rich(s, 7.6, 1.95, 5.4, 4.9, [
        [("分化效应", True, RED)],
        [("syringe 跨分辨率一致提升(+0.13 / +0.18);distal_end 反而下降。", True, INK)],
        [("机理", True, RED)],
        [("正是逐层分布预测的:syringe 在 P3/P4 边界,stride-4 给了它正样本;distal 在 640 下是 P3 对象,P2 的 4 倍锚点带来的是分配竞争。", False, INK)],
        [("代价", True, RED)],
        [("FPS 1076 → 80。P2 是中-小目标的药,不是最小目标的药。", False, INK)],
    ], size=15)
    textbox(s, 0.75, 7.02, 10.6, 0.3, "\u2020 E12 受显存限制 batch=4(B0 为 16),含 batch 混淆,不作分辨率结论。", size=12, color=GREY)
    slides.append(s)

    # ---- 9 切片
    s = content_slide(prs, "03 / 方法与实验", "切片推理全线下降:尺度要在网络内解决", "09")
    table(s, 0.75, 1.85, 6.4, [
        ["同脚本 val", "整图", "320 px 切片", "Δ"],
        ["mAP@0.5", "0.342", "0.198", "-0.144"],
        ["AP_small", "0.054", "0.034", "-0.020"],
        ["hand", "0.820", "0.521", "-0.299"],
        ["syringe", "0.173", "0.086", "-0.086"],
        ["FPS", "125", "23", "-102"],
    ], col_widths=[2.2, 1.4, 1.4, 1.4], font_size=16, row_h=0.55)
    rich(s, 7.6, 1.95, 5.4, 4.9, [
        [("结论", True, RED)],
        [("不重训练的切片(SAHI 式)在每个类上都掉,还慢 5 倍。", True, INK)],
        [("为什么", True, RED)],
        [("检测器在整图上训练;切片里每个目标比训练时见过的任何尺度都大 2 倍,mosaic 增强覆盖不了这个 gap。", False, INK)],
        [("与文献一致", True, RED)],
        [("SAHI 作者自己也要求在切片分布上微调。尺度要在网络内处理(E1),不在输入端。", False, INK)],
    ], size=16)
    slides.append(s)

    # ---- 10 噪声感知 + 两阶段(含 PENDING)
    s = content_slide(prs, "03 / 方法与实验", "标注溯源做噪声感知训练;两阶段救援最小类", "10")
    textbox(s, 0.75, 1.85, 5.6, 0.9, "w = f_k + (1 − f_k) · λ", size=30, bold=True, color=RED)
    rich(s, 0.75, 2.7, 5.6, 3.9, [
        [("噪声感知训练(创新点②)", True, INK)],
        [("f_k = 该图关键帧框占比;λ = 插值帧梯度上限。", False, INK)],
        [("C2a 数据级:过滤关键帧占比 < 0.5 的图。", False, INK)],
        [("C2b 损失级:逐图加权三项损失。", False, INK)],
        [("[PENDING: C2a / C2b 逐类 AP]", True, RGBColor(0xC8, 0x50, 0x50))],
    ], size=16)
    hline(s, 6.6, 1.85, 0.0)
    rich(s, 6.9, 1.9, 5.9, 4.9, [
        [("两阶段救援(E5)", True, INK)],
        [("大类 → B0;小类 → 192px 滑窗 + ResNet18 → 同类窗口 8 连通聚类 → 并集出框。", False, INK)],
        [("把曦源的「淘汰转分类」做成可算 AP 的检测。", False, INK)],
        [("[PENDING: E5 重跑结果(评测口径已修复)]", True, RGBColor(0xC8, 0x50, 0x50))],
        [("", False, INK)],
        [("类不平衡", True, INK)],
        [("A3 copy-paste(粘贴源仅人工框)/ E4 mosaic-off", False, INK)],
        [("[PENDING]", True, RGBColor(0xC8, 0x50, 0x50))],
    ], size=16)
    slides.append(s)

    # ---- 11 cost-accuracy
    s = content_slide(prs, "03 / 方法与实验", "成本—精度全景:三个 regime", "11")
    s.shapes.add_picture(str(FIGS / "fig5_cost_accuracy.png"), Inches(0.75), Inches(1.85), height=Inches(4.9))
    rich(s, 8.2, 1.95, 4.8, 4.8, [
        [("① 共享且便宜", True, RED)],
        [("B0:mAP/FPS 最优点,部署首选。", False, INK)],
        [("② 共享 + P2", True, RED)],
        [("E1:买中-小目标精度(syr +0.13),付 13× 推理代价,最小类反降。", False, INK)],
        [("③ 按模型拆分", True, RED)],
        [("B1:每个轴都被支配。", False, INK)],
        [("④ 输入端切片", True, RED)],
        [("E3:全线下降。", False, INK)],
        [("留下的空位", True, RED)],
        [("distal_end / short_brush —— 转向噪声感知与两阶段。", False, INK)],
    ], size=14)
    slides.append(s)

    # ---- 12 结论
    s = content_slide(prs, "04 / 结论与展望", "三个可带走的发现,和诚实的边界", "12")
    for i, (n, t, d) in enumerate([
        ("01", "共享特征 > 拆分模型", "B1 在每个轴上劣于 B0;解耦应保留共享 backbone(D 实验)。"),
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
        [("Limitations:", True, RED), ("  E2/E12 的 batch=4 混淆;short_brush 在所有单阶段配置下 ≈0,无法区分方法失败 vs 类不可学;C2/E5 实验进行中。", False, GREY)],
    ], size=13)
    slides.append(s)

    # ---- 13 Q&A
    s = content_slide(prs, "", "谢谢,欢迎提问", "13")
    textbox(s, 0.75, 1.9, 11.8, 1.0, "代码、数据构建脚本与全部实验日志:github.com/lhh010/ScopePatrol", size=20, bold=True)
    rich(s, 0.75, 3.0, 11.8, 3.5, [
        [("备查页", True, RED)],
        [("B1 完整主表(含 E2/E12 注脚)  ·  B2 数据与层级统计  ·  B3 曦源对照与 cost-accuracy", False, INK)],
    ], size=16)
    slides.append(s)

    # ---- B1 完整主表
    s = content_slide(prs, "备用 / 完整结果", "主表:val,best.pt 口径", "B1", backup=True)
    table(s, 0.75, 1.85, 11.83, [
        ["Exp", "mAP50", "mAP", "AP_small", "hand", "ctrl", "mid", "syr", "distal", "brush", "FPS", "Params"],
        ["B0 single", "0.377", "0.120", "0.051", "0.802", "0.577", "0.415", "0.352", "0.112", "0.006", "1076", "9.43"],
        ["B1 dual-model", "0.338", "0.119", "0.031", "0.817", "0.537", "0.356", "0.180", "0.138", "0.000", "540", "18.86"],
        ["D dual-head", "—", "", "", "", "", "", "", "", "", "", ""],
        ["E1 +P2", "0.385", "0.133", "0.046", "0.805", "0.488", "0.462", "0.483", "0.066", "0.004", "80", "8.92"],
        ["E2 960\u2020", "0.349", "0.136", "0.016", "0.718", "0.559", "0.522", "0.230", "0.061", "0.003", "95", "9.43"],
        ["E12 P2+960\u2020", "0.383", "0.135", "0.027", "0.751", "0.526", "0.429", "0.535", "0.050", "0.008", "76", "8.92"],
        ["E3 tiled", "0.198", "0.068", "0.034", "0.521", "0.271", "0.245", "0.086", "0.052", "0.011", "23", "9.43"],
        ["A3 copy-paste", "—", "", "", "", "", "", "", "", "", "", ""],
        ["C2a filter", "—", "", "", "", "", "", "", "", "", "", ""],
        ["E5 two-stage", "—", "", "", "", "", "", "", "", "", "", ""],
    ], col_widths=[1.75, 0.78, 0.78, 1.0, 0.72, 0.72, 0.72, 0.72, 0.78, 0.78, 0.6, 0.78], font_size=12, row_h=0.4)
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
    s = content_slide(prs, "备用 / 外部对照", "曦源 YOLO 优化实测对照", "B3", backup=True)
    table(s, 0.75, 1.85, 11.83, [
        ["口径", "hand", "ctrl", "mid", "syr", "distal", "brush"],
        ["曦源生产 v1(registry)", "0.773", "0.125", "0.668", "—", "—", "—"],
        ["曦源探针最优(2000 图 @8 ep)", "0.860", "0.617", "0.501", "0.483", "0.180", "0.002"],
        ["本工作 B0(全量 100 ep)", "0.802", "0.577", "0.415", "0.352", "0.112", "0.006"],
    ], col_widths=[3.5, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], font_size=13)
    rich(s, 0.75, 3.5, 11.83, 3.2, [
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