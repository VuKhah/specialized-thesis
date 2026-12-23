"""Dựng quyển khóa luận .docx theo Mẫu 5 từ các tệp Markdown trong docs/khoa_luan/.

Bản nháp để ước lượng khối lượng: ghép md → pandoc → chỉnh định dạng bằng python-docx → Word COM
cập nhật trường (mục lục, danh mục hình/bảng), xuất PDF, đếm trang từng phần.

Chạy từ gốc repo:  python scripts/build_thesis_docx.py [--no-word]
Đầu ra: docs/khoa_luan/build/ (thư mục đã gitignore).

Thông tin cá nhân (bìa, phiếu nhận xét, tên GVHD ở lời cam đoan/cảm ơn) đọc từ docs/khoa_luan/bia.json, không nằm
trong repo public. Trường để trống thì in ô tô vàng và cuối lần chạy liệt kê mọi chỗ còn chờ điền.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
KL = ROOT / "docs" / "khoa_luan"
OUT = KL / "build"

TEXT_WIDTH_CM = 16.0  # A4 21 cm − lề trái 3 − lề phải 2
MAX_FIG_HEIGHT_CM = 19.0

FRONT = [
    ("cam_doan", KL / "ket_luan" / "loi_cam_doan.md"),
    ("cam_on", KL / "ket_luan" / "loi_cam_on.md"),
]
BODY = [
    KL / "mo_dau" / "mo_dau.md",
    KL / "ch1" / "ch1.md",
    KL / "ch2" / "ch2.md",
    KL / "ch3" / "ch3.md",
    KL / "ch4" / "ch4.md",
    KL / "ket_luan" / "ket_luan.md",
]
BACK = [
    KL / "danh_muc_tai_lieu_tham_khao.md",
    KL / "phu_luc" / "phu_luc.md",
]

EQ_MARK = "EQNUM"
# Dấu đánh dấu phải là chữ trơn: pandoc nuốt "<<...>>" như thẻ HTML
FIELD_MARK = {"TOC": "FIELDTOCMARK", "LOF": "FIELDLOFMARK", "LOT": "FIELDLOTMARK"}
SECTION_MARK = "SECTIONBREAKMARK"
COVER_MARK = "COVERPAGEMARK"
REVIEW_MARK = {"hd": "REVIEWHDMARK", "pb": "REVIEWPBMARK"}

# Giá trị mặc định lấy từ Mẫu 5 và đề cương cập nhật 31/10; bia.json ghi đè. Rỗng = chờ điền.
BIA_DEFAULT = {
    "truong": "TRƯỜNG ĐẠI HỌC CÔNG NGHỆ KỸ THUẬT TP.HCM",
    "truong_ngan": "ĐH CÔNG NGHỆ KỸ THUẬT TP.HCM",
    "khoa": "KHOA CÔNG NGHỆ THÔNG TIN",
    "khoa_ngan": "KHOA CNTT",
    "bo_mon": "",
    "logo": "",
    "sinh_vien": [{"ho_ten": "", "mssv": ""}],
    "nganh": "Trí tuệ Nhân tạo",
    "ten_de_tai": "",
    "loai": "KHÓA LUẬN TỐT NGHIỆP KỸ SƯ CNTT",
    "gvhd": "",
    "gvpb": "",
    "nien_khoa": "",
}
PENDING: list[str] = []  # chỗ còn chờ điền, in ra cuối lần chạy
BIA: dict = {}


def load_bia() -> dict:
    info = dict(BIA_DEFAULT)
    p = KL / "bia.json"
    if p.exists():
        info.update({k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if not k.startswith("_")})
    return info


def load_cite_map() -> dict[str, int]:
    """Bảng đổi khóa nháp → số nằm sau dấu `---` của danh mục TLTK."""
    text = (KL / "danh_muc_tai_lieu_tham_khao.md").read_text(encoding="utf-8")
    table = text.split("## Bảng đổi khóa nháp sang số", 1)[1].split("\n## ", 1)[0]
    pairs = re.findall(r"\|\s*([^|\s]+)\s*\|\s*(\d+)\s*\|", table)
    return {k: int(n) for k, n in pairs}


def convert_citations(text: str, cmap: dict[str, int], missing: set) -> str:
    def repl(m):
        inner = m.group(1)
        # nhiều khóa viết "[A; B]" hoặc "[A, B]"; CI kiểu "[−3,6; −1,7]" không khớp khóa nên giữ nguyên
        parts = [p.strip() for p in re.split(r"[;,]", inner)]
        if parts[0] not in cmap:
            if re.fullmatch(r"[A-Z][\wÀ-ỹ]*\d{4}\w*", parts[0]):
                missing.add(parts[0])
            return m.group(0)
        keys = [p for p in parts if p in cmap]
        rest = [p for p in parts if p not in cmap]
        nums = sorted(cmap[k] for k in keys)
        if rest:  # có vị trí trích (", Bảng 1", ", mục 3.3") → giữ trong ngoặc của số cuối
            head = [f"[{n}]" for n in nums[:-1]]
            return ", ".join(head + [f"[{nums[-1]}, {', '.join(rest)}]"])
        return ", ".join(f"[{n}]" for n in nums)

    # không đụng link markdown [..](..) và ảnh ![..]
    return re.sub(r"(?<!!)\[([^\[\]\n]+)\](?!\()", repl, text)


def fig_width_cm(path: Path) -> float:
    with Image.open(path) as im:
        w, h = im.size
    width = TEXT_WIDTH_CM
    if width * h / w > MAX_FIG_HEIGHT_CM:
        width = MAX_FIG_HEIGHT_CM * w / h
    return round(width, 2)


def preprocess(path: Path, cmap, missing) -> str:
    text = path.read_text(encoding="utf-8")
    base = path.parent

    if path.name == "danh_muc_tai_lieu_tham_khao.md":
        text = text.split("\n---\n", 1)[0]
    text = re.sub(
        r'<p align="right">(.*?)</p>',
        lambda m: "::: {custom-style=\"KyTen\"}\n"
        + "\\\n".join(s for s in m.group(1).split("<br>"))
        + "\n:::",
        text,
        flags=re.S,
    )
    if BIA.get("gvhd"):
        text = text.replace("[học hàm, học vị, họ tên giảng viên hướng dẫn]", BIA["gvhd"])

    # Ảnh: đường dẫn tuyệt đối, bỏ alt để pandoc không tự sinh chú thích (tên hình là dòng in đậm kế tiếp)
    def img(m):
        p = (base / m.group(1)).resolve()
        return f"![]({p.as_posix()}){{width={fig_width_cm(p)}cm}}"

    text = re.sub(r"!\[[^\]]*\]\(([^)]+)\)", img, text)

    # Tên hình / tên bảng thành kiểu đoạn riêng để Word dựng danh mục hình, bảng
    def cap(m):
        style = "TenHinh" if m.group(1) == "Hình" else "TenBang"
        caption = " ".join(m.group(2).split())
        out = f"::: {{custom-style=\"{style}\"}}\n{m.group(1)} {caption}\n:::"
        note = " ".join(m.group(3).split())
        if note:  # chú giải viết liền sau tên → đoạn riêng, không lọt vào danh mục hình/bảng
            out += f"\n\n::: {{custom-style=\"ChuGiai\"}}\n{note}\n:::"
        return out

    # tên hình có thể xuống dòng trong md (ngắt 120 ký tự) nhưng không qua dòng trống
    text = re.sub(r"^\*\*(Hình|Bảng)( (?:\d+|[A-G])\.\d+\.(?:(?!\n\s*\n).)*?)\*\*((?:(?!\n\s*\n).)*)$", cap,
                  text, flags=re.M | re.S)

    # Chú thích bảng (Mẫu 5: cỡ 10, nghiêng, giữa, dưới bảng) = đoạn in nghiêng ngay sau bảng
    def tnote(m):
        return f"{m.group(1)}\n::: {{custom-style=\"ChuGiai\"}}\n{m.group(2)}\n:::\n"

    text = re.sub(r"((?:^\|[^\n]*\n)+\n)\*([^*\n](?:(?!\n\s*\n).)*?)\*[ \t]*\n(?=\s*\n|\Z)", tnote,
                  text, flags=re.M | re.S)

    # Công thức có nhãn: pandoc bỏ \tag → tách số ra đoạn đánh dấu, hậu xử lý dựng bảng 2 cột
    def eq(m):
        body = m.group(1)
        t = re.search(r"\\tag\{([^}]*)\}", body)
        if not t:
            return m.group(0)
        body = (body[: t.start()] + body[t.end() :]).strip()
        return f"\n\n$${body}$$\n\n{EQ_MARK}({t.group(1)})\n\n"

    text = re.sub(r"\$\$(.+?)\$\$", eq, text, flags=re.S)

    # Chỗ treo cần người dùng/GVHD → tô vàng
    text = re.sub(r"\[(GVHD[^\]]*|CHỜ[^\]]*|người dùng điền|điền [^\]]*|học hàm[^\]]*)\]",
                  lambda m: f"[[{m.group(1)}]]{{.mark}}", text)

    return convert_citations(text, cmap, missing)


def placeholder_page(title: str, note: str) -> str:
    return f"# {title}\n\n[[{note}]]{{.mark}}\n"


def assemble(cmap, missing) -> str:
    parts = [COVER_MARK, REVIEW_MARK["hd"], REVIEW_MARK["pb"]]
    for _, p in FRONT:
        parts.append(preprocess(p, cmap, missing) if p.exists() else placeholder_page(p.stem.upper(), "Chưa có tệp"))
    de_cuong = KL / "de_cuong" / "de_cuong.md"  # đề cương in thẳng vào quyển, GVHD ký trên bản in (Mẫu 5)
    parts.append(preprocess(de_cuong, cmap, missing) if de_cuong.exists() else placeholder_page(
        "ĐỀ CƯƠNG KHÓA LUẬN",
        "Thay trang này bằng bản photo đề cương chi tiết có chữ ký của GVHD và sinh viên (Mẫu 5)"))
    parts.append(f"# MỤC LỤC\n\n{FIELD_MARK['TOC']}\n")
    parts.append(f"# DANH MỤC HÌNH\n\n{FIELD_MARK['LOF']}\n")
    parts.append(f"# DANH MỤC BẢNG\n\n{FIELD_MARK['LOT']}\n")
    parts.append(preprocess(KL / "danh_muc_ky_hieu.md", cmap, missing))
    parts.append(preprocess(KL / "ket_luan" / "tom_tat.md", cmap, missing))
    parts.append(SECTION_MARK)
    for p in BODY + BACK:
        parts.append(preprocess(p, cmap, missing))
    return "\n\n".join(parts)


# ---------------------------------------------------------------- định dạng sau pandoc

def set_font(style, size, bold=None, italic=None, color_black=True):
    style.font.name = "Times New Roman"
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        rfonts.attrib.pop(qn(a), None)
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color_black:
        style.font.color.rgb = RGBColor(0, 0, 0)


def para_fmt(style, align=None, first_indent=None, before=0, after=6, line=1.5, keep_next=False):
    pf = style.paragraph_format
    if align is not None:
        pf.alignment = align
    pf.first_line_indent = Cm(first_indent) if first_indent is not None else None
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.keep_with_next = keep_next


def get_style(doc, name, base="Normal"):
    try:
        return doc.styles[name]
    except KeyError:
        from docx.enum.style import WD_STYLE_TYPE
        st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = doc.styles[base]
        return st


def style_document(doc):
    J, C = WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER
    for name in ("Normal", "Body Text", "First Paragraph"):
        st = get_style(doc, name)
        set_font(st, 13)
        para_fmt(st, J, first_indent=1.0 if name != "Normal" else None, after=6)
    compact = get_style(doc, "Compact")
    set_font(compact, 12)
    para_fmt(compact, WD_ALIGN_PARAGRAPH.LEFT, 0, after=0, line=1.0)
    h1 = doc.styles["Heading 1"]
    set_font(h1, 14, bold=True, italic=False)
    para_fmt(h1, C, None, before=0, after=18, keep_next=True)
    h1.paragraph_format.page_break_before = True
    h2 = doc.styles["Heading 2"]
    set_font(h2, 13, bold=True, italic=False)
    para_fmt(h2, WD_ALIGN_PARAGRAPH.LEFT, None, before=12, after=6, keep_next=True)
    # Cỡ chữ theo bảng "Kích thước Font chữ" của Mẫu 5: mục 1.1.1 chữ thường đậm (nghiêng là mức 3, không dùng),
    # tên hình/bảng 11 đậm, chú thích bảng 10 nghiêng giữa, tài liệu tham khảo 11 trái
    h3 = doc.styles["Heading 3"]
    set_font(h3, 13, bold=True, italic=False)
    para_fmt(h3, WD_ALIGN_PARAGRAPH.LEFT, None, before=6, after=6, keep_next=True)
    for name, kn in (("TenHinh", False), ("TenBang", True)):
        st = get_style(doc, name)
        set_font(st, 11, bold=True, italic=False)
        para_fmt(st, C, None, before=3, after=9, line=1.15, keep_next=kn)
    note = get_style(doc, "ChuGiai")
    set_font(note, 10, bold=False, italic=True)
    para_fmt(note, C, None, before=3, after=9, line=1.15)
    ref = get_style(doc, "TaiLieu")
    set_font(ref, 11)
    para_fmt(ref, WD_ALIGN_PARAGRAPH.LEFT, None, after=6)
    ref.paragraph_format.left_indent = Cm(0.9)
    ref.paragraph_format.first_line_indent = Cm(-0.9)
    ky = get_style(doc, "KyTen")
    set_font(ky, 13)
    para_fmt(ky, WD_ALIGN_PARAGRAPH.RIGHT, None, before=12)
    bia = get_style(doc, "Bia")
    set_font(bia, 16, bold=True)
    para_fmt(bia, C, None, before=200, after=12)
    for name in ("Captioned Figure", "Figure"):
        try:
            para_fmt(doc.styles[name], C, None, after=3, line=1.0, keep_next=True)
        except KeyError:
            pass
    for sec in doc.sections:
        sec.page_width, sec.page_height = Cm(21), Cm(29.7)
        sec.top_margin = sec.bottom_margin = Cm(2)
        sec.left_margin, sec.right_margin = Cm(3), Cm(2)


def table_borders(tbl, on=True):
    tblPr = tbl._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "single" if on else "nil")
        if on:
            e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "000000")
        b.append(e)
    tblPr.append(b)


def make_field(paragraph, instr):
    """Thay nội dung đoạn bằng một trường Word; nội dung được Word COM điền lúc cập nhật."""
    for r in list(paragraph.runs):
        r._r.getparent().remove(r._r)
    def run_with(child):
        r = OxmlElement("w:r")
        r.append(child)
        paragraph._p.append(r)
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "begin"); run_with(fc)
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr; run_with(it)
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "separate"); run_with(fc)
    t = OxmlElement("w:t"); t.text = "(cập nhật trường để hiện)"; run_with(t)
    fc = OxmlElement("w:fldChar"); fc.set(qn("w:fldCharType"), "end"); run_with(fc)


def equation_tables(doc):
    """Đoạn chứa oMathPara + đoạn EQNUM(x) kế sau → bảng 2 cột không viền: công thức | (x)."""
    body = doc.element.body
    paras = doc.paragraphs
    n = 0
    for i, p in enumerate(paras):
        m = re.fullmatch(rf"{EQ_MARK}\((.+)\)", p.text.strip())
        if not m or i == 0:
            continue
        prev = paras[i - 1]
        omp = prev._p.find(qn("m:oMathPara"))
        if omp is None:
            print(f"  ! không thấy công thức trước nhãn ({m.group(1)})")
            continue
        # _plain_table ghi cả lưới cột (thiếu thì Word chia đôi trang, ô công thức chỉ ~8 cm nên công thức bị bẻ dòng)
        # và bỏ kiểu "Table" (kẻ đường dưới hàng đầu)
        tbl = _plain_table(doc, 1, 2, widths_cm=(14.5, 1.5))
        table_borders(tbl, on=False)
        for c in tbl.rows[0].cells:
            tcPr = c._tc.get_or_add_tcPr()
            for old in tcPr.findall(qn("w:vAlign")):
                tcPr.remove(old)
            va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "center"); tcPr.append(va)
        c0, c1 = tbl.rows[0].cells
        c0.paragraphs[0]._p.append(omp)
        c0.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c1.paragraphs[0].text = f"({m.group(1)})"
        c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for c in (c0, c1):
            c.paragraphs[0].paragraph_format.first_line_indent = Cm(0)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
        prev._p.addprevious(tbl._tbl)
        if not prev.text.strip() and prev._p.find(qn("m:oMath")) is None:
            body.remove(prev._p)
        body.remove(p._p)
        n += 1
    return n


def add_page_number(section, fmt):
    sectPr = section._sectPr
    pg = sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        sectPr.append(pg)
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), "1")
    section.footer.is_linked_to_previous = False
    fp = section.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    make_field(fp, "PAGE")


# ---------------------------------------------------------------- bìa, phiếu nhận xét (Mẫu 5, Mẫu 6)

def _value(v: str, label: str) -> tuple[str, bool]:
    if v:
        return v, False
    PENDING.append(label)
    return f"[{label}]", True


def _write(p, parts, size=13, align=None, before=0, after=0, line=1.15, left_cm=None, tab=None):
    """parts: list (text, bold, italic, pending). tab: (cm, alignment, leader) cho dòng chấm."""
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.line_spacing = line
    pf.first_line_indent = Cm(0)
    if left_cm is not None:
        pf.left_indent = Cm(left_cm)
    if tab:
        pf.tab_stops.add_tab_stop(Cm(tab[0]), tab[1], tab[2])
    for text, bold, italic, pending in parts:
        r = p.add_run(text)
        r.font.name, r.font.size, r.bold, r.italic = "Times New Roman", Pt(size), bold, italic
        if pending:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def _new_para(doc, anchor):
    p = doc.add_paragraph()
    anchor._p.addprevious(p._p)
    return p


def _tiny_para(doc, anchor, page_break=False, sect=False):
    """Đoạn gần như không cao: dùng để ngắt trang/ngắt section quanh bảng bìa mà không đẩy bảng sang trang mới."""
    p = _new_para(doc, anchor)
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(1)
    r = p.add_run("")
    r.font.size = Pt(1)
    if sect:
        sectPr = OxmlElement("w:sectPr")
        for child in doc.sections[-1]._sectPr:
            if child.tag in (qn("w:pgSz"), qn("w:pgMar")):
                import copy
                sectPr.append(copy.deepcopy(child))
        p._p.get_or_add_pPr().append(sectPr)
    return p


def _plain_table(doc, rows, cols, widths_cm=None):
    """Bảng không mang kiểu "Table" của pandoc (kiểu đó kẻ đường dưới hàng đầu và căn giữa dọc ô)."""
    tbl = doc.add_table(rows=rows, cols=cols)
    tblPr = tbl._tbl.tblPr
    # Thiếu tblLook thì Word tự gán lại kiểu mặc định kèm định dạng hàng đầu → ghi rõ tắt hết
    for tag in ("w:tblStyle", "w:tblLook"):
        e = tblPr.find(qn(tag))
        if e is not None:
            tblPr.remove(e)
    look = OxmlElement("w:tblLook")
    for k, v in (("w:val", "0000"), ("w:firstRow", "0"), ("w:lastRow", "0"), ("w:firstColumn", "0"),
                 ("w:lastColumn", "0"), ("w:noHBand", "1"), ("w:noVBand", "1")):
        look.set(qn(k), v)
    tblPr.append(look)
    if widths_cm:
        tbl.autofit = False
        for gc, w in zip(tbl._tbl.tblGrid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(w * 567)))
        for row in tbl.rows:
            for c, w in zip(row.cells, widths_cm):
                c.width = Cm(w)
    for row in tbl.rows:
        for c in row.cells:
            va = OxmlElement("w:vAlign"); va.set(qn("w:val"), "top"); c._tc.get_or_add_tcPr().append(va)
    return tbl


def cover_table(doc, anchor, info):
    tbl = _plain_table(doc, 1, 1)
    table_borders(tbl, on=True)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tr = tbl.rows[0]._tr
    trPr = tr.get_or_add_trPr()
    h = OxmlElement("w:trHeight"); h.set(qn("w:val"), str(int(23.6 * 567))); h.set(qn("w:hRule"), "atLeast")
    trPr.append(h)
    cell = tbl.rows[0].cells[0]
    C = WD_ALIGN_PARAGRAPH.CENTER
    first = cell.paragraphs[0]
    bo_mon, pb = _value(info["bo_mon"], "TÊN BỘ MÔN")
    _write(first, [(info["truong"], True, False, False)], 13, C, before=12)
    _write(cell.add_paragraph(), [(info["khoa"], True, False, False)], 13, C)
    _write(cell.add_paragraph(), [("BỘ MÔN ", True, False, False), (bo_mon.upper(), True, False, pb)], 13, C)
    lp = cell.add_paragraph()
    logo = (KL / info["logo"]) if info["logo"] else None
    if logo and logo.exists():
        _write(lp, [], 13, C, before=24)
        lp.add_run().add_picture(str(logo), height=Cm(3.2))
    else:
        _write(lp, [("[LOGO TRƯỜNG]", False, False, True)], 13, C, before=24, after=60)
        PENDING.append("LOGO TRƯỜNG (đường dẫn ảnh trong bia.json, khóa \"logo\")")
    for i, sv in enumerate(info["sinh_vien"]):
        name, p1 = _value(sv.get("ho_ten", ""), "HỌ VÀ TÊN SINH VIÊN")
        mssv, p2 = _value(sv.get("mssv", ""), "MSSV")
        _write(cell.add_paragraph(), [(name.upper(), True, False, p1), (" - ", True, False, False), (mssv, True, False, p2)],
               14, C, before=36 if i == 0 else 0)
    _write(cell.add_paragraph(), [("Đề tài:", False, False, False)], 14, WD_ALIGN_PARAGRAPH.LEFT, before=40, left_cm=0.8)
    title, pt = _value(info["ten_de_tai"], "TÊN ĐỀ TÀI")
    _write(cell.add_paragraph(), [(title.upper(), True, False, pt)], 18, C, before=18, line=1.3, left_cm=0.5)
    _write(cell.add_paragraph(), [(info["loai"], True, False, False)], 14, C, before=70)
    _write(cell.add_paragraph(), [("GIÁO VIÊN HƯỚNG DẪN", True, False, False)], 14, C, before=40)
    gv, pg = _value(info["gvhd"], "HỌC HÀM, HỌC VỊ, HỌ TÊN GVHD")
    _write(cell.add_paragraph(), [(gv.upper(), True, False, pg)], 14, C)
    nk, pn = _value(info["nien_khoa"], "xxxx - yyyy")
    _write(cell.add_paragraph(), [("KHÓA ", True, False, False), (nk, True, False, pn)], 13, C, before=70, after=12)
    anchor._p.addprevious(tbl._tbl)


def review_form(doc, anchor, info, role, page_break):
    if page_break:
        _tiny_para(doc, anchor, page_break=True)
    head = _plain_table(doc, 1, 2, widths_cm=(7.0, 9.0))
    table_borders(head, on=False)
    mar = OxmlElement("w:tblCellMar")  # lề trong ô mặc định làm dòng tên trường xuống dòng
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), "0"); e.set(qn("w:type"), "dxa"); mar.append(e)
    head._tbl.tblPr.append(mar)
    C, L = WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT
    left, right = head.rows[0].cells
    for cell, lines in ((left, [(info["truong_ngan"], True), (info["khoa_ngan"], True), ("*******", False)]),
                        (right, [("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", True), ("Độc lập - Tự do - Hạnh phúc", True),
                                 ("*******", False)])):
        for i, (text, bold) in enumerate(lines):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            _write(p, [(text, bold, False, False)], 11, C)
    anchor._p.addprevious(head._tbl)
    who = "GIÁO VIÊN HƯỚNG DẪN" if role == "hd" else "GIÁO VIÊN PHẢN BIỆN"
    _write(_new_para(doc, anchor), [(f"PHIẾU NHẬN XÉT CỦA {who}", True, False, False)], 14, C, before=18, after=12)
    dots = (16, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    for sv in info["sinh_vien"]:
        name, p1 = _value(sv.get("ho_ten", ""), "Họ và tên sinh viên")
        mssv, p2 = _value(sv.get("mssv", ""), "MSSV")
        _write(_new_para(doc, anchor), [("Họ và tên sinh viên: ", False, False, False), (name, False, False, p1),
                                        ("\tMSSV: ", False, False, False), (mssv, False, False, p2)],
               13, L, line=1.5, tab=(11, WD_TAB_ALIGNMENT.LEFT, WD_TAB_LEADER.SPACES))
    _write(_new_para(doc, anchor), [(f"Ngành: {info['nganh']}", False, False, False)], 13, L, line=1.5)
    title, pt = _value(info["ten_de_tai"], "Tên đề tài")
    _write(_new_para(doc, anchor), [("Tên đề tài: ", False, False, False), (title, False, False, pt)], 13, L, line=1.5)
    if role == "hd":
        gv, pg = _value(info["gvhd"], "Họ tên GVHD")
        _write(_new_para(doc, anchor), [("Họ và tên giáo viên hướng dẫn: ", False, False, False), (gv, False, False, pg)],
               13, L, line=1.5)
    else:
        if info.get("gvpb"):
            _write(_new_para(doc, anchor), [("Họ và tên giáo viên phản biện: ", False, False, False),
                                            (info["gvpb"], False, False, False)], 13, L, line=1.5)
        else:
            _write(_new_para(doc, anchor), [("Họ và tên giáo viên phản biện: \t", False, False, False)], 13, L,
                   line=1.5, tab=dots)
    _write(_new_para(doc, anchor), [("NHẬN XÉT", True, False, False)], 13, C, before=12, after=6)
    for label, n in (("1. Về nội dung đề tài và khối lượng thực hiện:", 3), ("2. Ưu điểm:", 3), ("3. Khuyết điểm:", 3),
                     ("4. Đề nghị cho bảo vệ hay không?", 0), ("5. Đánh giá loại:", 0), ("6. Điểm:", 0)):
        _write(_new_para(doc, anchor), [(label + " \t", False, False, False)], 13, L, line=1.5, tab=dots)
        for _ in range(n):
            _write(_new_para(doc, anchor), [("\t", False, False, False)], 13, L, line=1.5, tab=dots)
    sign = "Giáo viên hướng dẫn" if role == "hd" else "Giáo viên phản biện"
    _write(_new_para(doc, anchor), [("TP. Hồ Chí Minh, ngày ..... tháng ..... năm 20.....", False, True, False)],
           13, C, before=12, left_cm=7)
    _write(_new_para(doc, anchor), [(sign, True, False, False)], 13, C, left_cm=7)
    _write(_new_para(doc, anchor), [("(Ký và ghi rõ họ tên)", False, True, False)], 13, C, left_cm=7)


def front_pages(doc, info):
    """Thay dấu bìa bằng bìa chính + bìa phụ (section riêng, không số trang), dấu phiếu bằng hai phiếu nhận xét."""
    marks = {p.text.strip(): p for p in doc.paragraphs if p.text.strip() in (COVER_MARK, *REVIEW_MARK.values())}
    if COVER_MARK in marks:
        a = marks[COVER_MARK]
        cover_table(doc, a, info)
        _tiny_para(doc, a, page_break=True)
        cover_table(doc, a, info)
        _tiny_para(doc, a, sect=True)
    for i, role in enumerate(("hd", "pb")):
        if REVIEW_MARK[role] in marks:
            review_form(doc, marks[REVIEW_MARK[role]], info, role, page_break=i > 0)
    for p in marks.values():
        p._p.getparent().remove(p._p)
    return COVER_MARK in marks


def merge_same_rows(tbl, col):
    """Kế hoạch theo tuần (Mẫu 4): các tuần liền nhau cùng công việc thì gộp ô theo chiều dọc."""
    rows = tbl.rows[1:]
    i = 0
    while i < len(rows):
        j = i
        txt = rows[i].cells[col].text.strip()
        while j + 1 < len(rows) and txt and rows[j + 1].cells[col].text.strip() == txt:
            j += 1
        if j > i:
            for r in rows[i + 1:j + 1]:
                cell = r.cells[col]
                for para in cell.paragraphs[1:]:
                    para._p.getparent().remove(para._p)
                for run in list(cell.paragraphs[0].runs):
                    run._r.getparent().remove(run._r)
            top = rows[i].cells[col].merge(rows[j].cells[col])
            for para in top.paragraphs[1:]:
                if not para.text.strip():
                    para._p.getparent().remove(para._p)
            top.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        i = j + 1


def keep_hyphens(doc):
    """Gạch nối trong số âm và khoảng số thành gạch không ngắt dòng của Word: "[-27,0" không bị tách thành "[-" / "27,0"."""
    pat = re.compile(r"(?<![\w-])-(?=\d)|(?<=\d)-(?=\d)")
    for t in list(doc.element.body.iter(qn("w:t"))):
        run, parts = t.getparent(), pat.split(t.text or "")
        style = run.find(qn("w:rPr") + "/" + qn("w:rStyle"))
        if len(parts) == 1 or run.tag != qn("w:r") or run.getparent().tag == qn("w:hyperlink") \
                or (style is not None and style.get(qn("w:val")) == "VerbatimChar"):
            continue
        new = []
        for i, s in enumerate(parts):
            if i:
                new.append(OxmlElement("w:noBreakHyphen"))
            if s:
                e = OxmlElement("w:t"); e.text = s; e.set(qn("xml:space"), "preserve"); new.append(e)
        for e in new:
            t.addprevious(e)
        run.remove(t)


def postprocess(path: Path):
    doc = Document(path)
    style_document(doc)

    n_eq = equation_tables(doc)
    for tbl in doc.tables:
        if len(tbl.columns) == 2 and tbl.rows[0].cells[1].text.startswith("("):
            continue
        if tbl.rows[0].cells[0].text.strip().startswith("Ý KIẾN CỦA GIÁO VIÊN HƯỚNG DẪN"):
            table_borders(tbl, on=False)  # khối chữ ký đề cương (Mẫu 4) không kẻ khung
            tblPr = tbl._tbl.tblPr  # bỏ kiểu "Table" của pandoc (kẻ đường dưới hàng đầu), như _plain_table
            for tag in ("w:tblStyle", "w:tblLook"):
                e = tblPr.find(qn(tag))
                if e is not None:
                    tblPr.remove(e)
            look = OxmlElement("w:tblLook")
            for k, v in (("w:val", "0000"), ("w:firstRow", "0"), ("w:lastRow", "0"), ("w:firstColumn", "0"),
                         ("w:lastColumn", "0"), ("w:noHBand", "1"), ("w:noVBand", "1")):
                look.set(qn(k), v)
            tblPr.append(look)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            for row in tbl.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for r in p.runs:
                            r.font.size = Pt(13)
            for c in tbl.rows[0].cells:
                for p in c.paragraphs:
                    for r in p.runs:
                        r.bold = True
                        r.font.size = Pt(12)
            for c in tbl.rows[-1].cells:  # chừa chỗ ký phía trên dòng họ tên
                for p in c.paragraphs:
                    p.paragraph_format.space_before = Pt(60)
            continue
        table_borders(tbl, on=True)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        if [c.text.strip() for c in tbl.rows[0].cells] == ["Thời gian", "Công việc", "Ghi chú"]:
            merge_same_rows(tbl, col=1)
        for row in tbl.rows:  # một hàng không bị cắt đôi qua hai trang
            row._tr.get_or_add_trPr().insert(0, OxmlElement("w:cantSplit"))
        for c in tbl.rows[0].cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.bold = True
    has_cover = front_pages(doc, BIA)

    in_refs = False
    prev = None
    for p in doc.paragraphs:
        if p.style.name == "Heading 1" and prev is not None and prev.style.name == "DeCuongDau":
            # dòng trường/khoa của đề cương đứng trên tiêu đề nên ngắt trang chuyển lên dòng đó
            prev.paragraph_format.page_break_before = True
            prev.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            prev.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.page_break_before = False
        if p.text.strip():
            prev = p
        if p.text.startswith("Họ và tên SV thực hiện:"):  # khối thông tin đề cương có ngắt dòng, canh đều sẽ giãn chữ
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
        runs = [r for r in p.runs if r.text.strip()]
        if runs and all(r.bold for r in runs) and len(p.text) < 60 and p.style.name in ("Body Text", "First Paragraph"):
            p.paragraph_format.keep_with_next = True  # đề mục in đậm của đề cương không nằm trơ cuối trang
        if p.style.name == "Heading 1":
            in_refs = p.text.strip().startswith("DANH MỤC TÀI LIỆU THAM KHẢO")
        elif in_refs and p.text.strip():
            p.style = doc.styles["TaiLieu"]
        elif p.style.name == "Compact":
            # danh sách ngoài bảng là nội dung (Mẫu 5: 13, dãn 1,5); Compact 12/đơn chỉ hợp cho ô bảng
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            for r in p.runs:
                r.font.size = Pt(13)

    instr = {
        FIELD_MARK["TOC"]: 'TOC \\o "1-3" \\h \\z \\u',
        FIELD_MARK["LOF"]: 'TOC \\h \\z \\t "TenHinh,1"',
        FIELD_MARK["LOT"]: 'TOC \\h \\z \\t "TenBang,1"',
    }
    split_para = None
    for p in doc.paragraphs:
        t = p.text.strip()
        if t in instr:
            make_field(p, instr[t])
        elif t == SECTION_MARK:
            split_para = p

    # Hai section: tiền văn số La Mã thường, thân văn từ trang 1
    if split_para is not None:
        sectPr = OxmlElement("w:sectPr")
        for child in doc.sections[-1]._sectPr:
            if child.tag in (qn("w:pgSz"), qn("w:pgMar")):
                import copy
                sectPr.append(copy.deepcopy(child))
        for r in list(split_para.runs):
            r._r.getparent().remove(r._r)
        split_para._p.get_or_add_pPr().append(sectPr)
        # có bìa thì section đầu là bìa (không số trang), tiền văn là section kế
        front, body = doc.sections[1 if has_cover else 0], doc.sections[-1]
        add_page_number(front, "lowerRoman")
        add_page_number(body, "decimal")
    keep_hyphens(doc)
    dash_bullets(doc)
    doc.save(path)
    return n_eq


def word_update(docx_path: Path, pdf_path: Path):
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        d = word.Documents.Open(str(docx_path))
        # pandoc chia cột theo độ dài dòng md → cột hẹp, chữ gãy; để Word co theo nội dung rồi giãn vừa lề
        for t in d.Tables:
            if t.Borders.Enable:
                t.AutoFitBehavior(1)  # wdAutoFitContent
                t.AutoFitBehavior(2)  # wdAutoFitWindow
        d.Fields.Update()
        for toc in d.TablesOfContents:
            toc.Update()
        d.Repaginate()
        pages = d.ComputeStatistics(2)  # wdStatisticPages
        d.Save()
        # PDF kèm bookmark theo tiêu đề (CreateBookmarks=1) để đếm trang từng phần
        d.ExportAsFixedFormat(OutputFileName=str(pdf_path), ExportFormat=17, CreateBookmarks=1)
        d.Close(False)
    finally:
        word.Quit()
    return pages


def page_report(pdf_path: Path):
    import pymupdf
    doc = pymupdf.open(pdf_path)
    found = [(title.strip(), page) for level, title, page in doc.get_toc() if level == 1]
    total = len(doc)
    print(f"\nTổng số trang PDF: {total}")
    for (a, pa), nxt in zip(found, found[1:] + [(None, total + 1)]):
        end = nxt[1] - 1
        print(f"  {a[:45]:<45} tr. {pa:>3}–{end:<3} ({end - pa + 1} tr.)")
    pages = dict(found)
    start = pages.get("MỞ ĐẦU")
    stop = next((p for t, p in found if t.startswith("DANH MỤC TÀI LIỆU")), None)
    if start and stop:
        print(f"  → Thân văn (Mở đầu … Kết luận): {stop - start} trang (Mẫu 5: 50–100)")



def dash_bullets(doc):
    """Ký hiệu đầu dòng là gạch "-" (GVHD 23/12: thay số thứ tự bằng "-" đầu dòng), thay dấu chấm tròn mặc định của pandoc."""
    try:
        numbering = doc.part.numbering_part.element
    except (KeyError, NotImplementedError):
        return
    for lvl in numbering.iter(qn("w:lvl")):
        fmt = lvl.find(qn("w:numFmt"))
        if fmt is None or fmt.get(qn("w:val")) != "bullet":
            continue
        lvl.find(qn("w:lvlText")).set(qn("w:val"), "-")
        rpr = lvl.find(qn("w:rPr"))
        if rpr is not None:
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is not None:
                for k in ("w:ascii", "w:hAnsi", "w:cs"):
                    fonts.set(qn(k), "Times New Roman")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-word", action="store_true", help="bỏ bước Word COM (không cập nhật trường, không PDF)")
    # Từ 25/11 bản Word chỉ dựng một lần khi nội dung chốt; trước đó dựng thử ra thư mục khác để đếm trang
    ap.add_argument("--out", help="thư mục ghi bản dựng thử, mặc định docs/khoa_luan/build")
    args = ap.parse_args()

    global OUT
    if args.out:
        OUT = Path(args.out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    BIA.update(load_bia())
    cmap = load_cite_map()
    missing: set = set()
    md = assemble(cmap, missing)
    md_path = OUT / "khoa_luan_ghep.md"
    md_path.write_text(md, encoding="utf-8")
    if missing:
        print("Khóa trích dẫn không có trong bảng:", ", ".join(sorted(missing)))

    docx_path = OUT / "KhoaLuan_nhap.docx"
    try:  # tệp đang mở trong Word thì pandoc không ghi đè được → ghi tên khác, không đụng phiên Word đang mở
        if docx_path.exists():
            open(docx_path, "r+b").close()
    except PermissionError:
        import time
        docx_path = OUT / f"KhoaLuan_nhap_{time.strftime('%H%M')}.docx"
        print(f"KhoaLuan_nhap.docx đang mở trong Word → ghi ra {docx_path.name}")
    subprocess.run(
        ["pandoc", str(md_path), "-f", "markdown+mark", "-t", "docx", "-o", str(docx_path)],
        check=True,
    )
    n_eq = postprocess(docx_path)
    print(f"Đã dựng {docx_path}; {n_eq} công thức đánh số")

    if not args.no_word:
        pdf_path = docx_path.with_suffix(".pdf")
        pages = word_update(docx_path, pdf_path)
        print(f"Word: {pages} trang; PDF {pdf_path}")
        page_report(pdf_path)

    marks = re.findall(r"\[\[(.+?)\]\]\{\.mark\}", md, flags=re.S)
    todo = sorted(set(PENDING)) + [" ".join(m.split()) for m in marks]
    print(f"\nChỗ còn chờ điền (tô vàng trong quyển): {len(todo)}")
    for t in todo:
        print("  -", t[:150])


if __name__ == "__main__":
    main()
