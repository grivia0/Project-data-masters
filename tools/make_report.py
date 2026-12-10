"""Render report.html as report.pdf - A4, flowed text, tables and figures - with matplotlib.

LibreOffice drops <img> when it imports HTML and mangles the floats, so the report is laid out here
directly: the HTML is only used for its *content* (see tools/html_to_docx.Blocks), the typography and the
pagination are done by this file.  usage:  python tools/make_report.py
"""
import pathlib
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from html_to_docx import Blocks                                        # noqa: E402  the same HTML walker

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "report.pdf"

PW, PH = 8.27, 11.69                    # A4 portrait, inches
ML, MR, MT, MB = 0.95, 0.85, 0.85, 0.8
CW = PW - ML - MR                       # content width
INK, MUTED, ACCENT = "#111111", "#444444", "#8a3b0a"


def cpl(size, width=CW):
    """Characters per line at `size` points in a column `width` inches wide (approximate, generous)."""
    return max(20, int(width * 72.0 / (0.47 * size)))


class Doc:
    def __init__(self, pdf):
        self.pdf, self.page, self.fig, self.y, self.n = pdf, None, None, 0.0, 0

    # ------------------------------------------------------------------ pages
    def new_page(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
        self.n += 1
        self.fig = plt.figure(figsize=(PW, PH))
        self.fig.patch.set_facecolor("white")
        self.fig.text((PW - MR) / PW, 0.42 / PH, str(self.n), fontsize=9, color=MUTED, ha="right")
        self.y = PH - MT

    def space(self, h):
        if self.y - h < MB:
            self.new_page()
        else:
            self.y -= h

    def room(self, h):
        """True when `h` inches still fit on the current page."""
        return self.fig is not None and self.y - h >= MB

    # ------------------------------------------------------------------ blocks
    def h1(self, text):
        if self.fig is None:
            self.new_page()
        self.y -= 0.10
        self.fig.text(ML / PW, self.y / PH, text, fontsize=19, weight="bold", color=INK, va="top")
        self.y -= 0.40
        self.fig.add_artist(plt.Line2D([ML / PW, (PW - MR) / PW], [self.y / PH, self.y / PH],
                                       color=INK, lw=1.6))
        self.y -= 0.16

    def h2(self, text):
        self.space(0.52)
        self.y -= 0.08
        self.fig.text(ML / PW, self.y / PH, text, fontsize=13, weight="bold", color=INK, va="top")
        self.y -= 0.25
        self.fig.add_artist(plt.Line2D([ML / PW, (PW - MR) / PW], [self.y / PH, self.y / PH],
                                       color="#999999", lw=0.9))
        self.y -= 0.13

    def h3(self, text):
        self.space(0.34)
        self.y -= 0.06
        self.fig.text(ML / PW, self.y / PH, text, fontsize=10.8, weight="bold", color=INK, va="top")
        self.y -= 0.25

    def p(self, segs, size=10.4, indent=0.0, bullet=False, caption=False):
        """A paragraph: `segs` is [(text, bold, italic, sup)] - they are joined, wrapped and drawn."""
        text = " ".join("".join(s[0] for s in segs).split())
        if not text:
            return
        indent_x = ML + indent + (0.22 if bullet else 0.0)
        width = CW - (indent_x - ML) - (0.05 if caption else 0.0)
        lines = textwrap.wrap(text, width=cpl(size, width)) or [""]
        lh = size * 1.42 / 72.0
        block_h = len(lines) * lh + (0.05 if not caption else 0.03)
        if not self.room(block_h):
            self.new_page()
        if bullet:
            self.fig.text((ML + indent) / PW, self.y / PH, "•", fontsize=size, color=ACCENT, va="top")
        for i, line in enumerate(lines):
            self.fig.text(indent_x / PW, (self.y - i * lh) / PH, line, fontsize=size,
                          color=MUTED if caption else INK, va="top", style="italic" if caption else "normal")
        self.y -= block_h
        if caption:
            self.y -= 0.06

    def table(self, rows):
        head, body = rows[0], rows[1:]
        ncol = len(head)
        widths = {2: [0.34, 0.66], 3: [0.16, 0.50, 0.34], 4: [0.07, 0.25, 0.20, 0.48]}.get(
            ncol, [1.0 / ncol] * ncol)
        size = 8.6
        lh = size * 1.35 / 72.0
        ch = [CW * w for w in widths]
        wrapped = [[textwrap.wrap(" ".join(str(c).split()), width=max(8, int(cpl(size, ch[i] - 0.12))))
                    for i, c in enumerate(row)] for row in rows]
        heights = [max(len(c) for c in row) * lh + 0.075 for row in wrapped]
        if not self.room(min(sum(heights), 2.0)):
            self.new_page()
        y = self.y
        for r_i, cells in enumerate(wrapped):
            h = heights[r_i]
            if y - h < MB:
                self.new_page()
                y = self.y
            xx = ML
            for c_i, lines in enumerate(cells):
                self.fig.patches.append(plt.Rectangle((xx / PW, (y - h) / PH), ch[c_i] / PW, h / PH,
                                                      transform=self.fig.transFigure,
                                                      facecolor="#eef1f6" if r_i == 0 else "white",
                                                      edgecolor="#8892a2", lw=0.6, zorder=0))
                for l_i, line in enumerate(lines):
                    self.fig.text((xx + 0.05) / PW, (y - 0.035 - l_i * lh) / PH, line, fontsize=size,
                                  va="top", weight="bold" if r_i == 0 else "normal", color=INK, zorder=2)
                xx += ch[c_i]
            y -= h
        self.y = y - 0.14

    def img(self, src, width=0.86):
        path = ROOT / src
        if not path.exists():
            return
        img = plt.imread(path)
        h_px, w_px = img.shape[:2]
        w = CW * width
        h = w * h_px / w_px
        if h > 4.3:
            h, w = 4.3, 4.3 * w_px / h_px
        if not self.room(h + 0.15):
            self.new_page()
        ax = self.fig.add_axes([(ML + (CW - w) / 2) / PW, (self.y - h) / PH, w / PW, h / PH])
        ax.imshow(img)
        ax.axis("off")
        self.y -= h + 0.10


def is_caption(text):
    t = " ".join(text.split())
    return t.startswith("Figure ") or t.startswith("Table ")


def render(blocks, out):
    with PdfPages(out) as pdf:
        doc = Doc(pdf)
        for kind, val in blocks:
            if kind == "h1":
                doc.h1(val)
            elif kind == "h2":
                doc.h2(val)
            elif kind == "h3":
                doc.h3(val)
            elif kind == "li":
                doc.p([(val, False, False, False)], bullet=True, size=10.2)
            elif kind == "p":
                text = " ".join("".join(s[0] for s in val).split())
                if is_caption(text):
                    doc.p(val, size=8.8, caption=True)
                else:
                    doc.p(val)
            elif kind == "img":
                doc.img(val)
            elif kind == "table":
                doc.table(val)
        if doc.fig is not None:
            pdf.savefig(doc.fig)
            plt.close(doc.fig)
    print(f"wrote {out} with {doc.n} pages, {len(blocks)} blocks")


if __name__ == "__main__":
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report.html"
    dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    parser = Blocks()
    parser.feed(src.read_text(encoding="utf-8"))
    render(parser.blocks, dst)
