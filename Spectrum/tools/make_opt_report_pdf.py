#!/usr/bin/env python3
"""Generate Chinese PDF summary of Spectrum waterfall optimization work."""
from __future__ import annotations

import os
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, ListFlowable, ListItem, HRFlowable,
)

OUT = r"C:\Users\admin\Desktop\Spectrum_瀑布图检测优化报告.pdf"

# Prefer YaHei; fall back to SimSun / SimHei
FONT_CANDIDATES = [
    (r"C:\Windows\Fonts\msyh.ttc", "YaHei", 0),
    (r"C:\Windows\Fonts\msyh.ttf", "YaHei", None),
    (r"C:\Windows\Fonts\simhei.ttf", "SimHei", None),
    (r"C:\Windows\Fonts\simsun.ttc", "SimSun", 0),
]


def register_font():
    for path, name, sub in FONT_CANDIDATES:
        if not os.path.isfile(path):
            continue
        try:
            if path.lower().endswith(".ttc") and sub is not None:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=sub))
            else:
                pdfmetrics.registerFont(TTFont(name, path))
            return name
        except Exception:
            continue
    raise SystemExit("No Chinese TrueType font found under C:\\Windows\\Fonts")


FONT = register_font()


def styles():
    base = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle(
        "TitleCN", parent=base["Title"], fontName=FONT, fontSize=18,
        leading=26, alignment=TA_CENTER, spaceAfter=8,
    )
    s["subtitle"] = ParagraphStyle(
        "SubCN", parent=base["Normal"], fontName=FONT, fontSize=10.5,
        leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#333333"),
        spaceAfter=4,
    )
    s["h1"] = ParagraphStyle(
        "H1CN", parent=base["Heading1"], fontName=FONT, fontSize=14,
        leading=20, spaceBefore=14, spaceAfter=8, textColor=colors.HexColor("#1a1a1a"),
    )
    s["h2"] = ParagraphStyle(
        "H2CN", parent=base["Heading2"], fontName=FONT, fontSize=12,
        leading=17, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#222222"),
    )
    s["body"] = ParagraphStyle(
        "BodyCN", parent=base["Normal"], fontName=FONT, fontSize=10,
        leading=15, alignment=TA_JUSTIFY, spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "BulletCN", parent=base["Normal"], fontName=FONT, fontSize=10,
        leading=14.5, leftIndent=12, spaceAfter=3,
    )
    s["mono"] = ParagraphStyle(
        "MonoCN", parent=base["Code"], fontName=FONT, fontSize=8.5,
        leading=12, backColor=colors.HexColor("#f4f4f4"),
        leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=6,
    )
    s["caption"] = ParagraphStyle(
        "CapCN", parent=base["Normal"], fontName=FONT, fontSize=9,
        leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#444444"),
        spaceBefore=2, spaceAfter=8,
    )
    s["footer"] = ParagraphStyle(
        "FootCN", parent=base["Normal"], fontName=FONT, fontSize=8,
        textColor=colors.grey,
    )
    return s


def p(text, style):
    return Paragraph(text.replace("\n", "<br/>"), style)


def bullet_list(items, style):
    flows = []
    for it in items:
        flows.append(Paragraph("• " + it, style))
    return flows


def make_table(headers, rows, col_widths):
    data = [[Paragraph(str(c), ParagraphStyle(
        "th", fontName=FONT, fontSize=9, leading=12, textColor=colors.white,
        alignment=TA_CENTER,
    )) for c in headers]]
    cell = ParagraphStyle("td", fontName=FONT, fontSize=8.5, leading=12)
    for r in rows:
        data.append([Paragraph(str(c), cell) for c in r])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#fafafa")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#ffffff"), colors.HexColor("#f2f5f8")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def add_header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2.2 * cm, A4[1] - 1.2 * cm, "Spectrum 实时瀑布图优化报告")
    canvas.drawRightString(A4[0] - 2.2 * cm, A4[1] - 1.2 * cm, "X310 / Spectrum")
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))
    canvas.setStrokeColor(colors.HexColor("#cccccc"))
    canvas.line(2.2 * cm, A4[1] - 1.4 * cm, A4[0] - 2.2 * cm, A4[1] - 1.4 * cm)
    canvas.line(2.2 * cm, 1.6 * cm, A4[0] - 2.2 * cm, 1.6 * cm)
    canvas.restoreState()


def build():
    s = styles()
    story = []

    story.append(p("Spectrum 实时瀑布图显示与无人机信号标注<br/>优化工作总结报告", s["title"]))
    story.append(Spacer(1, 6))
    story.append(p("射频可视化 / 实时检测工程组", s["subtitle"]))
    story.append(p("本地仓库：c:\\Users\\admin\\Desktop\\X310\\Spectrum", s["subtitle"]))
    story.append(p("2026年8月10日", s["subtitle"]))
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#2c3e50")))
    story.append(Spacer(1, 8))
    story.append(p(
        "<b>说明：</b>本文由同目录 LaTeX 源文件 "
        "<font face='%s'>Spectrum_瀑布图检测优化报告.tex</font> 对应内容排版生成，"
        "总结本轮 Spectrum 仓库内瀑布显示与框选/标注优化的工作流程、改动与前后对比。"
        % FONT, s["body"]))

    # 1
    story.append(p("1. 工作背景与目标", s["h1"]))
    story.append(p(
        "本工作在本地 Spectrum 仓库内完成，目标是优化「实时瀑布图滚动显示 + 无人机信号框选 / "
        "机型标注」的体验与性能。硬约束包括：仅修改 Spectrum 相关代码、不依赖 X410/ 目录、"
        "保持 stdout 协议字段兼容、CPU-only 可运行、默认继续使用现有 HF 五类权重。", s["body"]))
    story.append(p("1.1 验收目标（摘要）", s["h2"]))
    story.extend(bullet_list([
        "Headless 冒烟：约 40 帧内出现 DETECT，path= 含 hybrid / yolo / energy，无明显长时间卡死；",
        "UI（start_spectrum_console.bat）：开启 detection 后瀑布连续滚动，框贴合信号，机型标签合理出现；",
        "流畅度：CPU 下稳定约 11 FPS，帧间隔抖动显著下降；",
        "框选语义：无信号时不画框；单信号单框；框跟随滚动并在滚出屏幕后消失。",
    ], s["bullet"]))

    # 2
    story.append(p("2. 系统工作流程分析", s["h1"]))
    story.append(p(
        "系统采用<b>三轨架构</b>：Python bridge 生成瀑布与检测结果，经 stdout 协议送给 C++/PyQt UI。"
        "三条轨必须解耦——显示环绝不能被 YOLO / ResNet 阻塞。", s["body"]))
    story.append(p("2.1 总体数据流", s["h2"]))
    story.extend(bullet_list([
        "<b>IQ 读取</b>：离线 IQ 文件（Windows offline，无 UHD/Live SDR）。",
        "<b>Display 轨</b>：StreamingWaterfall 做 STFT / 滚动渲染，输出 COL_BIN（增量列 JPEG）与周期性 FRAME_BIN（关键帧）。",
        "<b>Box 轨</b>：能量 / 域 YOLO / hybrid 提议框 → MultiBboxTracker 跨帧关联与滚动外推 → 主瀑布叠加。",
        "<b>Identity 轨</b>：约 0.1 s IQ 快照 → 可选 YOLO refine → ResNet50（5 类）→ 按 track_id 绑定标签（TTL + SNR/能量门控）。",
        "<b>UI 消费</b>：C++ waterfall_worker 解析协议，拼 COL_BIN，刷新主瀑布与侧栏 SIGIMG/CAPTURE。",
    ], s["bullet"]))
    story.append(p(
        "协议字段（保持兼容）：LOG:/STATUS:/ERROR:/FRAME:/FRAME_BIN:/COL_BIN:/DETECT:/SIGIMG:/SNAP:/EXIT:；"
        "stdin：pause / resume / stop / snapshot。", s["body"]))

    story.append(p("表 1　三轨职责与关键模块", s["caption"]))
    story.append(make_table(
        ["轨道", "关键模块", "职责"],
        [
            ["Display", "waterfall_live_bridge.py\nStreamingWaterfall.py",
             "读 IQ → STFT/着色 → COL_BIN/FRAME_BIN；scroll profile：smooth≈11fps / demo≈12fps / legacy≈8fps"],
            ["Box", "hybrid / energy / yolo\nMultiBboxTracker",
             "异步 domain YOLO + live energy coast；显示环只消费最新 cache 并 predict_scroll"],
            ["Identity", "RecognitionWorker\nResNet50 + stage1 YOLO",
             "快照分类；标签跟 track_id；SNR / hot_frac 门控防虚警"],
        ],
        [2.4 * cm, 5.2 * cm, 9.0 * cm],
    ))
    story.append(Spacer(1, 6))
    story.append(p(
        "<b>显示环正确形态（P0 原则）</b>：读 IQ → 更新瀑布 → 编码增量帧 → 消费最新 box cache。"
        "重活必须异步；队列积压时<b>丢旧保新</b>。", s["body"]))

    # 3
    story.append(p("3. 改动前的主要问题", s["h1"]))
    story.append(p("3.1 P0：流畅度与参数错位", s["h2"]))
    story.extend(bullet_list([
        "C++ UI 硬编码 --recog-mode drone_capture：检测只进侧栏，主瀑布不画框。",
        "Identity 对每个 crop 串行跑 ResNet50（最多约 10 次），单次快照约 3.5 s，抢占 CPU 导致 hitch。",
        "每帧重复计算 spectrogram_log_spec / rf_energy_db；颜色百分位周期性尖峰。",
        "time.sleep 相对睡眠造成 FPS 漂移。",
    ], s["bullet"]))
    story.append(p("3.2 P1：框选与标注质量", s["h2"]))
    story.append(p(
        "用户反馈与截图一致：噪声区长期存在框，而真实能量带上没有贴合框。"
        "量化诊断（tools/diag_box_quality.py）表明：纯噪声探测框 SNR 稳定在 3.6–5.9 dB，"
        "真实信号框为 7.3–26.9 dB。但改动前各门槛全部低于噪声地板（提议 3.5、画框 3.0、硬杀 1.5 dB），"
        "仅机型标签门槛约 12 dB，故出现「有框、有 track 编号、却无文字」。", s["body"]))
    story.append(p("表 2　框级 SNR 实测（DJIMINI4PRO IQ）", s["caption"]))
    story.append(make_table(
        ["类别", "典型 SNR", "说明"],
        [
            ["纯噪声探测框", "3.6–5.9 dB", "几乎不随全局能量变化"],
            ["真实信号框", "7.3–26.9 dB", "与噪声可分"],
        ],
        [5 * cm, 4 * cm, 7.6 * cm],
    ))
    story.append(Spacer(1, 6))
    story.extend(bullet_list([
        "<b>轨迹劫持</b>：hop_mode 允许检测框相对轨迹大幅向右跳，旧轨迹被新突发吸走；",
        "<b>一信号多框</b>：嵌套框 IoU≈0.02，IoU-only 去重失效；",
        "<b>框不贴合</b>：单调包络只涨不缩 + 过大显示膨胀 + 宽度硬帽 0.45 裁切宽带突发；",
        "<b>过早消失</b>：max_miss=5 小于滚出屏幕所需帧数；",
        "<b>DC/Nyquist 伪影</b>：边缘频点在安静帧反而最强，造成底部幽灵框。",
    ], s["bullet"]))

    # 4
    story.append(p("4. 改动内容与工作流程闭环", s["h1"]))
    story.append(p("4.1 阶段一：参数对齐与去阻塞（P0）", s["h2"]))
    story.extend(bullet_list([
        "console/waterfall_worker.cpp：改为 three_track + hybrid，暴露 box / domain / identity 参数；",
        "mainwindow.cpp：Balanced / Fast 正确映射 scroll profile、fps、frame_gap、time_scale；",
        "Identity：物理预门控 → top-K → 单次批量 ResNet；共享 log_spec / hot 阈值；",
        "显示环：每帧只算一次 log_spec/energy；domain IQ 窗去重；绝对 deadline 节拍；",
        "百分位子采样消除 hitch；SPECTRUM_PROFILE_STAGES / profiled 启动脚本输出帧率日志。",
    ], s["bullet"]))
    story.append(p("4.2 阶段二：框选语义修正（P1）", s["h2"]))
    story.extend(bullet_list([
        "出生/存活滞回：--box-min-snr-db=8.0，--coast-snr=6.5；硬杀抬到噪声地板之上；",
        "频谱保护带：bbox_signal_db 跳过 DC/Nyquist，并要求峰值超过全帧噪声地板；",
        "反劫持关联：检测相对轨迹向右偏移不得超过约一个滚动步长；",
        "几何寿命：max_miss 按 ⌈W/scroll_px⌉+3 推导（本配置约 11）；",
        "同信号合并：嵌套 / 侧带 / 时间相接同频突发合并为单 track_id；",
        "能量贴合：半功率轮廓拟合时间范围（按轨迹位置 seed）；",
        "显示膨胀收紧；--box-max-width-frac 0.45→0.85。",
    ], s["bullet"]))
    story.append(p("4.3 改动后显示环流程", s["h2"]))
    story.append(p(
        "读 IQ → STFT/着色 → 一次 log_spec/energy →（异步）domain/Identity → "
        "能量/域提议 + 出生门控 → tracker 关联（禁右跳）→ 能量贴合 + 合并 → SNR 剪枝 → "
        "COL_BIN/FRAME_BIN + DETECT", s["mono"]))

    # 5
    story.append(p("5. 改动前后对比", s["h1"]))
    story.append(p("5.1 性能与流畅度", s["h2"]))
    story.append(p("表 3　关键性能指标对比（CPU，smooth ≈11 FPS）", s["caption"]))
    story.append(make_table(
        ["指标", "改动前", "改动后"],
        [
            ["UI recog-mode", "drone_capture（主瀑布无框）", "three_track（主瀑布有框）"],
            ["Identity 快照耗时", "~3500 ms", "~380–400 ms"],
            ["稳态 avg_fps", "易漂移至 10.6–10.8", "稳定 11.0"],
            ["jitter / worst_dt", "周期性 >160 ms hitch", "~3–4 ms / ~96–98 ms"],
            ["box_track 阶段", "—", "~3–4 ms（百分位优化后）"],
        ],
        [5.2 * cm, 5.8 * cm, 5.6 * cm],
    ))
    story.append(Spacer(1, 8))
    story.append(p("5.2 框选质量", s["h2"]))
    story.append(p("表 4　框选行为对比", s["caption"]))
    story.append(make_table(
        ["维度", "改动前", "改动后"],
        [
            ["安静帧 / 噪声区", "长期残留幽灵框", "多数安静帧 0 框"],
            ["一信号多框", "常见（嵌套/侧带/拆段）", "合并为单轨"],
            ["贴合度", "偏大、只涨不缩、宽带被裁", "半功率贴合，宽带可完整包住"],
            ["跟随滚动", "可被右侧新突发劫持", "单调左移，滚出后消失"],
            ["机型标签", "高 SNR 才出字，但框已虚警", "框与标签门控均抬到噪声地板之上"],
        ],
        [3.4 * cm, 6.6 * cm, 6.6 * cm],
    ))
    story.append(Spacer(1, 8))
    story.append(p("5.3 优劣总结", s["h2"]))
    story.append(p(
        "<b>改动前优势</b>：侧栏 drone_capture 路径完整；hop 关联对 FHSS 跳频较激进（召回优先）。",
        s["body"]))
    story.append(p(
        "<b>改动前劣势</b>：UI 参数与 bridge 推荐路径不一致；Identity 阻塞 CPU；框门控低于噪声地板；"
        "关联允许非物理右跳；一信号多框；框寿命与滚动几何脱节。", s["body"]))
    story.append(p(
        "<b>改动后优势</b>：主瀑布真正启用 three_track；流畅度达标；框语义更接近「一信号一框、贴合、"
        "跟滚、出屏消失」；诊断工具可复现。", s["body"]))
    story.append(p("<b>改动后代价 / 风险</b>：", s["body"]))
    story.extend(bullet_list([
        "出生门控抬高后，极弱信号可能漏检；",
        "同频段近邻突发可能被合并成一框；",
        "宽度上限放宽到 0.85 后，真正的宽带干扰框会变大（但仍要求真实能量）；",
        "首次 domain YOLO 冷启动仍可能有一次性 ~160 ms 离群帧。",
    ], s["bullet"]))

    # 6
    story.append(p("6. 涉及文件与工具", s["h1"]))
    story.append(p("6.1 主要修改文件", s["h2"]))
    story.extend(bullet_list([
        "bridge/waterfall_live_bridge.py：显示环、门控、能量贴合、节拍、profile；",
        "bridge/rfuav_snapshot_recog.py：Identity 批量推理与预门控；",
        "RFUAV/utils/TwoStagesDetector.py：MultiBboxTracker 关联 / 合并 / 包络；",
        "RFUAV/graphic/RawDataProcessor.py：百分位子采样、bbox_signal_db、频谱保护带；",
        "console/waterfall_worker.cpp/.h、console/mainwindow.cpp：启动参数与 preset；",
        "spectrum_console/bridge_worker.py：PyQt 备用路径参数对齐。",
    ], s["bullet"]))
    story.append(p("6.2 新增诊断工具", s["h2"]))
    story.extend(bullet_list([
        "tools/profile_display_loop.py：无检测模型的显示环分段计时；",
        "tools/diag_box_quality.py：真信号 vs 噪声框指标对比；",
        "tools/dump_box_frames.py：导出带框帧图与逐帧轨迹状态；",
        "scripts/start_spectrum_console_profiled.bat：UI 打开 FRAME pace 日志。",
    ], s["bullet"]))

    # 7
    story.append(p("7. 验证结果", s["h1"]))
    story.extend(bullet_list([
        "scripts\\run_yolo_box_demo.bat：约 40 帧内有 DETECT，stage1 覆盖 energy / hybrid / yolo；",
        "160 帧长跑：avg_fps=11.0，jitter≈3–4 ms，worst_dt≈96–98 ms；",
        "框 dump：120 帧平均约 1.8 框/帧，安静帧可达 0 框；轨迹严格左移直至出屏；",
        "侧栏 drone_capture 回归：CAPTURE 正常，未破坏侧栏路径。",
    ], s["bullet"]))
    story.append(p("7.1 推荐回归步骤", s["h2"]))
    story.append(p(
        "cd Spectrum<br/>"
        "scripts\\run_yolo_box_demo.bat<br/>"
        "python tools\\dump_box_frames.py --iq \"&lt;iq&gt;\" --frames 120 --every 12 --out results\\boxdump --verbose<br/>"
        "scripts\\start_spectrum_console_profiled.bat<br/><br/>"
        "UI 中确认 Enable detection、Loop IQ、Detect preset=Balanced；"
        "日志出现 detect mode: three_track 与 FRAME pace。",
        s["mono"]))

    # 8
    story.append(p("8. 结论", s["h1"]))
    story.append(p(
        "本次工作先纠正了「UI 实际未走 three_track」的系统性问题，再通过 Identity 批量化与显示环"
        "去重/节拍把流畅度拉到稳定 11 FPS；随后针对用户截图暴露的框选问题，用实测噪声地板重设门控，"
        "并修复关联劫持、嵌套重复、寿命不足与边缘伪影。整体上，系统从「侧栏检测 + 主瀑布幽灵框」"
        "收敛为「主瀑布单信号单框、贴合跟随、安静帧干净」的可用形态，同时保持协议兼容与 Spectrum 自包含。",
        s["body"]))

    doc = SimpleDocTemplate(
        OUT, pagesize=A4,
        leftMargin=2.2 * cm, rightMargin=2.2 * cm,
        topMargin=2.2 * cm, bottomMargin=2.0 * cm,
        title="Spectrum 实时瀑布图检测优化报告",
        author="Spectrum RF Engineering",
    )
    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print("PDF written:", OUT)
    print("size_bytes:", os.path.getsize(OUT))


if __name__ == "__main__":
    build()
