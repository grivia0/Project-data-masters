"""The HTML block parser behind report.pdf, plus an optional report.docx writer.

`Blocks` walks report.html and returns its content in document order - headings, paragraphs with inline
<b>/<i> runs, bullets, tables and figures - which is what tools/make_report.py sets in type and paginates
into report.pdf.  The module can also write the same blocks as a Word file, which is handy for editing.

    python tools/html_to_docx.py [report.html] [report.docx]
"""
import html
import pathlib
import sys
from html.parser import HTMLParser

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

ROOT = pathlib.Path(__file__).resolve().parent.parent
INLINE = {"b", "i", "code", "sup", "em", "strong"}


class Blocks(HTMLParser):
    """Collect the body of the report as a flat list of blocks in document order.

    Every character is stored as a (text, bold, italic, superscript) segment, so inline <b>/<i> runs keep
    their order inside the paragraph instead of being spliced out of it."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks = []
        self.mode = None            # current block tag
        self.segs = []              # [(text, bold, italic, sup)] of the current block
        self.bold = self.italic = self.sup = 0
        self.table = self.row = self.cell = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("h1", "h2", "h3", "p", "li"):
            self.mode, self.segs = tag, []
        elif tag == "div":
            self.mode, self.segs = None, []           # a bare <div> (the rule) carries no text
        elif tag in INLINE:
            if tag in ("b", "strong"):
                self.bold += 1
            elif tag in ("i", "em"):
                self.italic += 1
            elif tag == "sup":
                self.sup += 1
        elif tag == "img":
            self.blocks.append(("img", a.get("src", "")))
        elif tag == "table":
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag):
        if tag in ("h1", "h2", "h3", "p", "li") and self.mode == tag:
            text = " ".join("".join(s[0] for s in self.segs).split())
            if text:
                if tag in ("h1", "h2", "h3", "li"):
                    self.blocks.append((tag, text))
                else:
                    self.blocks.append(("p", [(t, b, i, s) for t, b, i, s in self.segs if t.strip()]))
            self.mode, self.segs = None, []
        elif tag in INLINE:
            if tag in ("b", "strong"):
                self.bold = max(0, self.bold - 1)
            elif tag in ("i", "em"):
                self.italic = max(0, self.italic - 1)
            elif tag == "sup":
                self.sup = max(0, self.sup - 1)
        elif tag in ("td", "th") and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = []
        elif tag == "tr" and self.row is not None:
            self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.blocks.append(("table", self.table))
            self.table = self.row = self.cell = None       # nothing may leak into the next block

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        elif self.mode:
            self.segs.append((data, bool(self.bold), bool(self.italic), bool(self.sup)))



def write_docx(blocks, out):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)          # A4
    sec.left_margin = sec.right_margin = Inches(0.8)
    sec.top_margin = sec.bottom_margin = Inches(0.75)
    base = doc.styles["Normal"]
    base.font.name = "DejaVu Serif"
    base.font.size = Pt(10)
    base.paragraph_format.space_after = Pt(5)
    base.paragraph_format.line_spacing = 1.12

    for kind, val in blocks:
        if kind in ("h1", "h2", "h3"):
            p = doc.add_paragraph()
            run = p.add_run(val)
            run.bold = True
            run.font.name = "DejaVu Sans"
            run.font.size = Pt({"h1": 19, "h2": 13, "h3": 11}[kind])
            p.paragraph_format.space_before = Pt({"h1": 0, "h2": 13, "h3": 9}[kind])
            p.paragraph_format.space_after = Pt(4)
            if kind == "h2":
                pPr = p._p.get_or_add_pPr()
                bdr = pPr.makeelement("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pBdr", {})
                bottom = pPr.makeelement(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}bottom",
                    {"val": "single", "sz": "6", "space": "1", "color": "999999"})
                bdr.append(bottom)
                pPr.append(bdr)
        elif kind == "p":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            runs = val if isinstance(val, list) else [(val, False, False, False)]
            for text, bold, italic, sup in runs:
                r = p.add_run(text)
                r.bold, r.italic = bold, italic
                if sup:
                    r.font.superscript = True
        elif kind == "li":
            p = doc.add_paragraph(style="List Bullet")
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.add_run(val)
            p.paragraph_format.space_after = Pt(2)
        elif kind == "img":
            path = ROOT / val
            if path.exists():
                doc.add_picture(str(path), width=Inches(6.2))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "table":
            head, *body = val
            tbl = doc.add_table(rows=1, cols=len(head))
            tbl.style = "Table Grid"
            for i, cell in enumerate(head):
                par = tbl.rows[0].cells[i].paragraphs[0]
                run = par.add_run(cell)
                run.bold = True
                run.font.size = Pt(8.5)
            for row in body:
                cells = tbl.add_row().cells
                for i, cell in enumerate(row[:len(head)]):
                    par = cells[i].paragraphs[0]
                    par.add_run(cell).font.size = Pt(8.5)
            widths = {2: [2.4, 4.3], 3: [1.1, 3.5, 2.1], 4: [0.5, 1.7, 1.3, 3.2]}.get(
                len(head), [6.6 / len(head)] * len(head))
            for i, w in enumerate(widths):
                for cell in tbl.columns[i].cells:
                    cell.width = Inches(w)
    doc.save(str(out))
    print(f"wrote {out} with {len(blocks)} blocks")


if __name__ == "__main__":
    src = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "report.html"
    dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "report.docx"
    parser = Blocks()
    parser.feed(src.read_text(encoding="utf-8"))
    write_docx(parser.blocks, dst)
