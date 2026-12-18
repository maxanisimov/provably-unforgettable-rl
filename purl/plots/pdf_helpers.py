"""Shared figure and table styles for PURL certificate reports."""

from __future__ import annotations
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Flowable, Paragraph, Table,
    TableStyle)
from svglib.svglib import svg2rlg  # noqa: E402
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"

# Reference categorical palette, slots 1-3 in order (validated all-pairs on white; aqua needs the table as relief).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, RULE, GRID = "#0b0b0b", "#52514e", "#8a8984", "#d6d5d0", "#e8e7e3"
PALE = "#f3f6fa"

TEXT_WIDTH = A4[0] - 4.2 * cm


# ---------------------------------------------------------------------------
# Fonts and styles


def register_fonts() -> None:
    for name, file in (("STIX", "STIXGeneral.ttf"), ("STIX-Bold", "STIXGeneralBol.ttf"),
                       ("STIX-Italic", "STIXGeneralItalic.ttf"), ("STIX-BoldItalic", "STIXGeneralBolIta.ttf"),
                       ("Sans", "DejaVuSans.ttf"), ("Sans-Bold", "DejaVuSans-Bold.ttf"),
                       ("Sans-Oblique", "DejaVuSans-Oblique.ttf"), ("Sans-BoldOblique", "DejaVuSans-BoldOblique.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(TTF / file)))
    pdfmetrics.registerFontFamily("STIX", normal="STIX", bold="STIX-Bold", italic="STIX-Italic",
                                  boldItalic="STIX-BoldItalic")
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Oblique",
                                  boldItalic="Sans-BoldOblique")


def styles() -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("body", fontName="STIX", fontSize=10.5, leading=14.2, textColor=INK, spaceAfter=5,
                          alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=17, leading=21, textColor=INK, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", fontName="STIX", fontSize=11.5, leading=15, textColor=INK2,
                                   spaceAfter=3),
        "meta": ParagraphStyle("meta", fontName="Sans", fontSize=8, leading=11, textColor=MUTED, spaceAfter=10),
        "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=12.5, leading=16, textColor=INK, spaceBefore=12,
                             spaceAfter=5),
        "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=10, leading=13, textColor=INK, spaceBefore=7,
                             spaceAfter=3),
        "body": body,
        "bullet": ParagraphStyle("bullet", parent=body, spaceAfter=2.5),
        "box": ParagraphStyle("box", parent=body, fontSize=10, leading=13.4, spaceAfter=3),
        "boxhead": ParagraphStyle("boxhead", fontName="Sans-Bold", fontSize=9, leading=12, textColor=INK,
                                  spaceAfter=4),
        "caption": ParagraphStyle("caption", fontName="Sans", fontSize=8, leading=10.6, textColor=INK2,
                                  spaceBefore=3, spaceAfter=10),
        "cell": ParagraphStyle("cell", fontName="Sans", fontSize=7.6, leading=9.6, textColor=INK, splitLongWords=0),
        "cellhead": ParagraphStyle("cellhead", fontName="Sans-Bold", fontSize=7.6, leading=9.6, textColor=INK,
                                   splitLongWords=0),
        "small": ParagraphStyle("small", fontName="Sans", fontSize=8, leading=10.6, textColor=INK2, spaceAfter=3),
    }


# ---------------------------------------------------------------------------
# Vector equations and figures via matplotlib -> SVG -> reportlab drawing


class Scaled(Flowable):
    """An svglib drawing scaled to a target width (or its natural size, if narrower), centred."""

    def __init__(self, drawing, width: float | None = None, max_width: float = TEXT_WIDTH, space: float = 4,
                 align: str = "centre"):
        super().__init__()
        scale = (width / drawing.width) if width else min(1.0, max_width / drawing.width)
        self.drawing, self.scale, self.space, self.align = drawing, scale, space, align
        self.w, self.h = drawing.width * scale, drawing.height * scale

    def wrap(self, avail_width, avail_height):
        self.avail_width = avail_width
        return avail_width, self.h + 2 * self.space

    def draw(self):
        self.canv.saveState()
        x = 0 if self.align == "left" else max((self.avail_width - self.w) / 2, 0)
        self.canv.translate(x, self.space)
        self.canv.scale(self.scale, self.scale)
        self.drawing.drawOn(self.canv, 0, 0)
        self.canv.restoreState()


def svg_flowable(fig, tmp: Path, name: str, width: float | None = None, **kwargs) -> Scaled:
    path = tmp / f"{name}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    return Scaled(svg2rlg(str(path)), width=width, **kwargs)


def equation(tex: str, tmp: Path, name: str, size: float = 11.0, **kwargs) -> Scaled:
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=size, color=INK)
    return svg_flowable(fig, tmp, name, **kwargs)


def labelled_equations(rows: list[tuple[str, str]], tmp: Path, name: str, S: dict, size: float = 10.5) -> Table:
    """Display lines with a label column, left-aligned, e.g. (C1)-(C3)."""
    label_w = 0.09 * TEXT_WIDTH
    cells = [[Paragraph(label, S["body"]),
              equation(tex, tmp, f"{name}_{i}", size=size, max_width=TEXT_WIDTH - label_w - 8, space=1, align="left")]
             for i, (label, tex) in enumerate(rows)]
    t = Table(cells, colWidths=[label_w, TEXT_WIDTH - label_w])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 1),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    return t


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3, width=0.6)
    ax.grid(axis="y", color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Tables


def table(rows: list[list], S: dict, widths: list[float], header_rows: int = 1, zebra: bool = True) -> Table:
    data = [[c if isinstance(c, Flowable) else Paragraph(str(c), S["cellhead"] if i < header_rows else S["cell"])
             for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * TEXT_WIDTH for w in widths], repeatRows=header_rows)
    cmds = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.HexColor(INK2)),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, colors.HexColor(INK2)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.HexColor(INK2)),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]
    if zebra:
        for r in range(header_rows, len(rows)):
            if (r - header_rows) % 2 == 1:
                cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f6f6f4")))
    t.setStyle(TableStyle(cmds))
    return t


def box(paragraphs: list, S: dict) -> Table:
    t = Table([[paragraphs]], colWidths=[TEXT_WIDTH])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(PALE)),
        ("LINEBEFORE", (0, 0), (0, -1), 2.2, colors.HexColor(BLUE)),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def bar(text: str) -> str:
    """STIX's '|' is thin enough to read as 'l' in conditionals; use U+2223 (divides) in serif text."""
    return text.replace("|", "\u2223")
