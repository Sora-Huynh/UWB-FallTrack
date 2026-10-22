"""Render the step 02-03 narrative into Markdown, LaTeX and a reading PDF.

Same layout as fall_likeness_render.py (step 01) so the two sections read alike in report_vi.tex.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

TITLE = "Chỗ nối giữa các bản ghi và so sánh trực quan"


def render_markdown(sections, path):
    lines = ["# " + TITLE, ""]
    for s in sections:
        if s.get("appendix") and not any(x.get("appendix") for x in sections[:sections.index(s)]):
            lines += ["## Phụ lục", ""]
        if s.get("part"):
            lines += ["## " + s["part"], ""]
        lines += ["### " + s["title"], ""]
        for p in s.get("paragraphs", []):
            lines += [p, ""]
        for _, equation in s.get("equations", []):
            lines += ["$$", equation, "$$", ""]
        for question, method, expected, result in s.get("checks", []):
            lines += ["#### " + question, "", "**Cách làm.** " + method, "",
                      "**Kỳ vọng.** " + expected, "", "**Kết quả.** " + result, ""]
        for headers, rows in s.get("tables", []):
            lines += ["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |"]
            lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
            lines += [""]
        for figure, caption in s.get("figures", []):
            lines += [f"![{caption}]({figure.relative_to(path.parent).as_posix()})", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def tex_escape(value):
    text = str(value).replace("x̂", "XHATSYMBOL")
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "τ": r"\(\tau\)", "Δ": r"\(\Delta\)", "²": r"\({}^2\)",
        "≥": r"\(\geq\)", "≤": r"\(\leq\)", "−": r"\(-\)",
        "×": r"\(\times\)", "→": r"\(\rightarrow\)", "Σ": r"\(\sum\)",
        "–": "--", "—": "---", "±": r"\(\pm\)", "₀": r"\({}_0\)",
        "⁻": "-", "⁶": "6", "“": r"\emph{", "”": "}",
        "≈": r"\(\approx\)", "\u202f": r"\,", "‖": r"\(\|\)", "√": r"\(\surd\)", "…": r"\ldots{}", "·": r"\(\cdot\)", "↔": r"\(\leftrightarrow\)", "α": r"\(\alpha\)",
    }
    return "".join(mapping.get(c, c) for c in text).replace("XHATSYMBOL", r"\(\hat{x}\)")


def render_latex(sections, main_path, appendix_path):
    main = [r"% Phân tích nhầm lẫn, bước 02-03 (chỗ nối, so sánh trực quan); dùng trong report_vi.tex.",
            r"\section{" + TITLE + r"}\label{sec:joins-visual}",
            r"Chi tiết các phân tích nằm ở Phụ lục~\ref{app:joins-visual}.", ""]
    appendix = [
        r"% Phụ lục bước 02-03; dùng sau appendix_vi.tex.",
        r"\providecommand{\testq}[2]{\par\medskip\noindent\textbf{Phân tích #1: #2}\par\nopagebreak}",
        r"\providecommand{\testpart}[2]{\par\noindent\hangindent=1.5em\hangafter=0\textit{#1.}~#2\par}",
        r"\section{Chi tiết chỗ nối và so sánh trực quan}\label{app:joins-visual}", ""]
    in_appendix, fig_index = False, 0
    for s in sections:
        if s.get("appendix"):
            in_appendix = True
        dest = appendix if in_appendix else main
        heading_text = re.sub(r"^[\d.]+\s+", "", s["title"])
        if s.get("part"):
            dest += [r"\subsection{" + tex_escape(s["part"]) + "}", ""]
        level = r"\subsection{" if in_appendix else r"\subsubsection{"
        dest += [level + tex_escape(heading_text) + "}", ""]
        for p in s.get("paragraphs", []):
            prefix, separator, body = p.partition(". ")
            if separator and prefix in {"Phương pháp", "Phạm vi", "Bằng chứng chính", "Phát hiện",
                                       "Hàm ý", "Lựa chọn", "Độ độc lập của dữ liệu", "Phạm vi suy luận",
                                       "Chế độ xử lý", "Trường hợp báo động nhầm", "Trường hợp phát hiện đúng",
                                       "Đề xuất", "Giới hạn", "Ví dụ tính tay", "Cách đọc hình"}:
                dest += [r"\paragraph{" + tex_escape(prefix) + ".} " + tex_escape(body), ""]
            else:
                dest += [tex_escape(p), ""]
        for _, equation in s.get("equations", []):
            dest += [r"\[", equation, r"\]", ""]
        for i, (question, method, expected, result) in enumerate(s.get("checks", []), 1):
            dest += [r"\testq{J." + str(i) + "}{" + tex_escape(question) + "}"]
            for name, text in [("Cách làm", method), ("Kỳ vọng", expected), ("Kết quả", result)]:
                dest += [r"\testpart{" + name + "}{" + tex_escape(text) + "}"]
            dest += [""]
        for headers, rows in s.get("tables", []):
            spec = "Y" + "r" * (len(headers) - 1)
            dest += [r"\begin{table}[htbp]", r"\centering\small",
                     r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule",
                     " & ".join(tex_escape(x) for x in headers) + r" \\", r"\midrule"]
            dest += [" & ".join(tex_escape(x) for x in row) + r" \\" for row in rows]
            dest += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
        for figure, caption in s.get("figures", []):
            fig_index += 1
            relative = figure.relative_to(main_path.parent).as_posix()
            dest += [r"\begin{figure}[htbp]", r"\centering",
                     r"\includegraphics[width=\linewidth]{" + relative + "}",
                     r"\caption{" + tex_escape(caption) + "}",
                     r"\label{fig:joins-visual-" + str(fig_index) + "}", r"\end{figure}", ""]
    main_path.write_text("\n".join(main), encoding="utf-8")
    appendix_path.write_text("\n".join(appendix), encoding="utf-8")


def render_pdf(sections, path):
    from io import BytesIO
    from matplotlib.mathtext import math_to_image
    from matplotlib import font_manager
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                    Image, PageBreak, KeepTogether, CondPageBreak)
    for key, weight in (("UWB", "normal"), ("UWB-Bold", "bold")):
        if key not in pdfmetrics.getRegisteredFontNames():
            p = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))
            pdfmetrics.registerFont(TTFont(key, p))
    pdfmetrics.registerFontFamily("UWB", normal="UWB", bold="UWB-Bold",
                                  italic="UWB", boldItalic="UWB-Bold")
    body = ParagraphStyle("body", fontName="UWB", fontSize=10, leading=14.4, spaceAfter=8,
                          allowWidows=0, allowOrphans=0)
    heading = ParagraphStyle("heading", parent=body, fontName="UWB-Bold", fontSize=12.5,
                             leading=17, spaceBefore=10, spaceAfter=9, keepWithNext=True)
    title = ParagraphStyle("title", parent=heading, fontSize=18, leading=24, spaceAfter=13)
    part_style = ParagraphStyle("part", parent=heading, fontSize=15, leading=20, spaceBefore=14,
                                spaceAfter=10, textColor=colors.HexColor("#235e91"))
    caption_style = ParagraphStyle("caption", parent=body, fontSize=8.4, leading=11.5,
                                    textColor=colors.HexColor("#4a5360"))
    cell_style = ParagraphStyle("cell", parent=body, fontSize=8.2, leading=11, spaceAfter=0)
    width = A4[0] - 40 * mm
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=18*mm, bottomMargin=18*mm, title=TITLE, author="UWB-FallTrack")
    def p(text, style=body):
        return Paragraph(html.escape(str(text)), style)
    story = [p(TITLE, title)]
    for index, s in enumerate(sections):
        if s.get("appendix"):
            story += [PageBreak(), p("Phụ lục", title)]
        if s.get("part"):
            story += [CondPageBreak(90*mm), p(s["part"], part_style)]
        story += [p(s["title"], heading)]
        for paragraph in s.get("paragraphs", []):
            prefix, separator, text = paragraph.partition(". ")
            if separator and len(prefix) < 34:
                rendered = "<b>" + html.escape(prefix) + ".</b> " + html.escape(text)
                story.append(Paragraph(rendered, body))
            else:
                story.append(p(paragraph))
        for _, equation in s.get("equations", []):
            buffer = BytesIO()
            math_to_image("$" + equation + "$", buffer, dpi=220, format="png",
                          prop=font_manager.FontProperties(size=12))
            buffer.seek(0)
            with PILImage.open(buffer) as im:
                iw, ih = im.size
            buffer.seek(0)
            story += [Image(buffer, width=iw*72/220, height=ih*72/220),
                      Spacer(1, 3*mm)]
        for question, method, expected, result in s.get("checks", []):
            story.append(p(question, heading))
            for name, text in [("Cách làm", method), ("Kỳ vọng", expected), ("Kết quả", result)]:
                story.append(Paragraph("<b>" + name + ".</b> " + html.escape(text), body))
        for headers, rows in s.get("tables", []):
            count = len(headers)
            proportions = {2: [.66, .34], 3: [.46, .27, .27], 4: [.43, .17, .20, .20],
                           5: [.25, .22, .18, .15, .20]}.get(count, [.34] + [.66 / (count - 1)] * (count - 1))
            data = [[p(h, cell_style) for h in headers]]
            data += [[p(value, cell_style) for value in row] for row in rows]
            table = Table(data, colWidths=[width*v for v in proportions], repeatRows=1)
            table.setStyle(TableStyle([
                ("LINEABOVE", (0,0), (-1,0), .8, colors.black),
                ("LINEBELOW", (0,0), (-1,0), .5, colors.grey),
                ("LINEBELOW", (0,-1), (-1,-1), .8, colors.black),
                ("VALIGN", (0,0), (-1,-1), "TOP"),
                ("LEFTPADDING", (0,0), (-1,-1), 4), ("RIGHTPADDING", (0,0), (-1,-1), 4),
                ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3),
            ]))
            story += [CondPageBreak(35*mm), table, Spacer(1, 4*mm)]
        for figure, caption in s.get("figures", []):
            with PILImage.open(figure) as im:
                iw, ih = im.size
            scale = min(width/iw, 136*mm/ih)
            story.append(KeepTogether([Image(str(figure), width=iw*scale, height=ih*scale),
                                      Spacer(1, 2*mm), p(caption, caption_style), Spacer(1, 4*mm)]))
    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("UWB", 7)
        canvas.setFillColor(colors.HexColor("#5c6470"))
        canvas.drawString(20*mm, 10*mm, "UWB-FallTrack | Phân tích nhầm lẫn: chỗ nối và so sánh trực quan")
        canvas.drawRightString(A4[0]-20*mm, 10*mm, str(document.page))
        canvas.restoreState()
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
