"""PDF report builder -- ReportLab-based DEMO renderer.

Why ReportLab and not WeasyPrint: docs/02_implementation_plan.md recommends
WeasyPrint+Jinja2 (HTML/CSS) for the production report because it's far
easier to make visually rich. Confirmed while building this: WeasyPrint
requires system-level GTK/Pango/gobject libraries that are not installed
on this Windows dev machine and don't ship via pip (`pip install weasyprint`
succeeds but importing it fails with an OSError trying to dlopen
libgobject-2.0-0). That's a well-known Windows-specific WeasyPrint pain
point; production deployment targets a Linux VPS where these libraries are
a one-line apt-get install, so this is a LOCAL DEV WORKAROUND, not a
reversal of the production plan.

FONT NOTE: ReportLab's built-in fonts (Helvetica etc.) have no Cyrillic
glyphs -- Cyrillic text rendered as black tofu squares until DejaVu Sans
(bundled here in report/fonts/, sourced from matplotlib's own bundled copy,
which ships it for the same reason) was registered explicitly below.

CLICKABLE MARKERS: numbered markers drawn on the photo (report/annotate.py)
are wired to real internal PDF links pointing at the matching table row,
verified working via a standalone pypdf-based proof-of-concept before being
built here (canv.linkRect from a custom Flowable -> Paragraph `<a name=.../>`
anchor). Falls back gracefully to just the visible number match if a given
marker has no corresponding row (harmless, not an error).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Flowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from report.annotate import Marker

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_REGULAR = "DejaVuSans"
FONT_BOLD = "DejaVuSans-Bold"
FONT_ITALIC = "DejaVuSans-Oblique"
FONT_BOLD_ITALIC = "DejaVuSans-BoldOblique"

_fonts_registered = False


def _ensure_fonts_registered() -> None:
    global _fonts_registered
    if _fonts_registered:
        return
    pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(FONT_DIR / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_ITALIC, str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD_ITALIC, str(FONT_DIR / "DejaVuSans-BoldOblique.ttf")))
    pdfmetrics.registerFontFamily(
        FONT_REGULAR, normal=FONT_REGULAR, bold=FONT_BOLD, italic=FONT_ITALIC, boldItalic=FONT_BOLD_ITALIC
    )
    _fonts_registered = True


DISCLAIMER_RU = (
    "Не медицинская консультация — оценка по фото, не диагноз и не мера твоей ценности. "
    "Если что-то тревожит — это повод поговорить с психологом, а не искать радикальные меры."
)

EVIDENCE_LABELS = {"strong": "наука", "moderate": "умеренно", "weak": "слабо", "folklore": "тренд"}
EVIDENCE_COLORS = {
    "strong": colors.HexColor("#15803d"),
    "moderate": colors.HexColor("#1d4ed8"),
    "weak": colors.HexColor("#6b7280"),
    "folklore": colors.HexColor("#c026d3"),
}
EVIDENCE_TINTS = {
    "strong": colors.HexColor("#f0fdf4"),
    "moderate": colors.HexColor("#eff6ff"),
    "weak": colors.HexColor("#f9fafb"),
    "folklore": colors.HexColor("#fdf4ff"),
}
SCORE_BAND_COLORS = [
    (75, colors.HexColor("#15803d")),
    (55, colors.HexColor("#1d4ed8")),
    (35, colors.HexColor("#c2650a")),
    (0, colors.HexColor("#b91c1c")),
]


def _score_color(value: float):
    for threshold, color in SCORE_BAND_COLORS:
        if value >= threshold:
            return color
    return SCORE_BAND_COLORS[-1][1]


@dataclass
class MetricRow:
    name: str
    value: str
    evidence: str  # one of EVIDENCE_LABELS keys
    note: str = ""
    marker_number: Optional[int] = None  # links this row to a numbered marker on the section photo


@dataclass
class ReportSection:
    title: str
    image_bgr: Optional[np.ndarray] = None  # already annotated with numbered markers, if any
    markers: list[Marker] = field(default_factory=list)
    rows: list[MetricRow] = field(default_factory=list)
    free_text: list[str] = field(default_factory=list)
    headline_score: Optional[float] = None
    headline_verdict: str = ""


def _score_header_table(score: float, verdict: str, styles) -> Table:
    color = _score_color(score)
    number_style = ParagraphStyle(
        "ScoreNumber", parent=styles["Title"], fontName=FONT_BOLD, fontSize=40, textColor=colors.white, leading=44
    )
    verdict_style = ParagraphStyle(
        "ScoreVerdict", parent=styles["Normal"], fontName=FONT_REGULAR, fontSize=11, textColor=colors.white
    )
    data = [[Paragraph(f"{score:.0f}<font size=16>/100</font>", number_style), Paragraph(verdict, verdict_style)]]
    table = Table(data, colWidths=[5.8 * cm, 10.6 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), color),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 16),
                ("RIGHTPADDING", (0, 0), (0, 0), 4),
                ("RIGHTPADDING", (1, 0), (1, 0), 16),
                ("TOPPADDING", (0, 0), (-1, -1), 14),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    return table


class ClickableImage(Flowable):
    """Draws an already-annotated image and makes each numbered marker on it
    a real clickable link to the matching table row (`metric-{number}`)."""

    # Embedded-bitmap cap, independent of the printed size on the page: we
    # display at ~9cm tall, so >1400px on the long edge only bloats the PDF
    # (first version of this embedded full ~1900x2560 source photos raw via
    # ImageReader, which doesn't reuse JPEG compression the way the old
    # `Image(path)` flowable did -- that alone produced a 21MB PDF for 3
    # photos; downscale + re-encode as JPEG here to fix it).
    MAX_EMBEDDED_DIMENSION = 1400
    JPEG_QUALITY = 85

    def __init__(self, image_bgr: np.ndarray, markers: list[Marker], max_height_pt: float, dest_prefix: str = ""):
        super().__init__()
        self.markers = markers
        self.dest_prefix = dest_prefix
        h, w = image_bgr.shape[:2]
        self.orig_w, self.orig_h = w, h  # marker coords stay in ORIGINAL pixel space
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = PILImage.fromarray(rgb)
        long_edge = max(w, h)
        if long_edge > self.MAX_EMBEDDED_DIMENSION:
            scale = self.MAX_EMBEDDED_DIMENSION / long_edge
            pil_image = pil_image.resize((max(1, int(w * scale)), max(1, int(h * scale))), PILImage.LANCZOS)
        buf = BytesIO()
        pil_image.save(buf, format="JPEG", quality=self.JPEG_QUALITY)
        buf.seek(0)
        self._reader = ImageReader(buf)
        self.draw_height = max_height_pt
        self.draw_width = max_height_pt * (w / h)

    def wrap(self, availWidth, availHeight):
        if self.draw_width > availWidth:
            scale = availWidth / self.draw_width
            self.draw_width *= scale
            self.draw_height *= scale
        return self.draw_width, self.draw_height

    def draw(self):
        self.canv.drawImage(
            self._reader, 0, 0, width=self.draw_width, height=self.draw_height, preserveAspectRatio=True
        )
        scale_x = self.draw_width / self.orig_w
        scale_y = self.draw_height / self.orig_h
        hit_radius = 13
        for m in self.markers:
            px, py = m.anchor_px
            x = px * scale_x
            y = self.draw_height - (py * scale_y)  # image y is top-down, PDF flowable y is bottom-up
            dest = f"metric-{self.dest_prefix}-{m.number}"
            self.canv.linkRect("", dest, (x - hit_radius, y - hit_radius, x + hit_radius, y + hit_radius), relative=0)


def _styles():
    _ensure_fonts_registered()
    styles = getSampleStyleSheet()
    for name in ("Normal", "Title", "Heading1", "Heading2", "BodyText"):
        styles[name].fontName = FONT_REGULAR
    styles["Title"].fontName = FONT_BOLD
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading1"],
            fontName=FONT_BOLD,
            spaceBefore=12,
            spaceAfter=8,
            textColor=colors.HexColor("#1a1a2e"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallNote",
            parent=styles["Normal"],
            fontName=FONT_REGULAR,
            fontSize=8,
            textColor=colors.HexColor("#555555"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Disclaimer",
            parent=styles["Normal"],
            fontName=FONT_ITALIC,
            fontSize=8,
            textColor=colors.HexColor("#777777"),
            spaceBefore=10,
        )
    )
    return styles


def _row_name_markup(row: MetricRow, dest_prefix: str) -> str:
    prefix = ""
    if row.marker_number is not None:
        prefix = f'<a name="metric-{dest_prefix}-{row.marker_number}"/><b>[{row.marker_number}]</b> '
    return prefix + row.name


def _evidence_chip(evidence: str, styles) -> Paragraph:
    color = EVIDENCE_COLORS.get(evidence, colors.grey)
    label = EVIDENCE_LABELS.get(evidence, evidence)
    style = ParagraphStyle(
        f"chip_{evidence}", parent=styles["SmallNote"], textColor=color, fontName=FONT_BOLD, fontSize=8
    )
    return Paragraph(f"● {label}", style)


def _metrics_table(rows: list[MetricRow], styles, dest_prefix: str) -> Table:
    header = ["Параметр", "Значение", "", "Примечание"]
    data = [header]
    for row in rows:
        data.append(
            [
                Paragraph(_row_name_markup(row, dest_prefix), styles["Normal"]),
                Paragraph(row.value, styles["Normal"]),
                _evidence_chip(row.evidence, styles),
                Paragraph(row.note, styles["SmallNote"]),
            ]
        )
    table = Table(data, colWidths=[4.3 * cm, 2.6 * cm, 2.3 * cm, 6.2 * cm])
    style_commands = [
        ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
        ("FONTNAME", (0, 1), (-1, -1), FONT_REGULAR),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e5e7eb")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for i, row in enumerate(rows, start=1):
        style_commands.append(("BACKGROUND", (0, i), (-1, i), EVIDENCE_TINTS.get(row.evidence, colors.white)))
    table.setStyle(TableStyle(style_commands))
    return table


def build_pdf_report(sections: list[ReportSection], output_path: Path, title: str = "Отчёт по внешности") -> None:
    styles = _styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )
    story = []

    story.append(Paragraph(title, styles["Title"]))
    story.append(Paragraph(DISCLAIMER_RU, styles["Disclaimer"]))
    story.append(Spacer(1, 0.5 * cm))

    for i, section in enumerate(sections):
        story.append(Paragraph(section.title, styles["SectionHeading"]))
        if section.headline_score is not None:
            story.append(_score_header_table(section.headline_score, section.headline_verdict, styles))
            story.append(Spacer(1, 0.4 * cm))
        dest_prefix = str(i)
        if section.image_bgr is not None:
            if section.markers:
                story.append(
                    Paragraph(
                        "Цифры на фото кликабельны — ведут к строке с объяснением ниже.", styles["SmallNote"]
                    )
                )
            story.append(ClickableImage(section.image_bgr, section.markers, max_height_pt=9 * cm, dest_prefix=dest_prefix))
            story.append(Spacer(1, 0.3 * cm))
        if section.rows:
            story.append(_metrics_table(section.rows, styles, dest_prefix))
            story.append(Spacer(1, 0.3 * cm))
        for text in section.free_text:
            story.append(Paragraph(text, styles["Normal"]))
            story.append(Spacer(1, 0.2 * cm))
        if i < len(sections) - 1:
            story.append(PageBreak())

    story.append(Spacer(1, 0.5 * cm))
    story.append(Paragraph(DISCLAIMER_RU, styles["Disclaimer"]))

    doc.build(story)
