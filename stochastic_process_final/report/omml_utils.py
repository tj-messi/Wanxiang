"""
Native Word OMML (Office Math Markup Language) builder for python-docx.
Generates crisp, native Word mathematical equations using Cambria Math.
"""
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NSMAP = {"w": W_NS, "m": M_NS}


def _w(tag):
    return f"{{{W_NS}}}{tag}"


def _m(tag):
    return f"{{{M_NS}}}{tag}"


def _el(tag, parent=None, attrib=None):
    el = etree.Element(tag, attrib or {})
    if parent is not None:
        parent.append(el)
    return el


def _append_children(container, items):
    if items is None:
        return
    if not isinstance(items, (list, tuple)):
        items = [items]
    for it in items:
        if isinstance(it, str):
            container.append(mr(it))
        else:
            container.append(it)


def mr(text, style="p", sz_half_pt=None, bold=False):
    """
    Create a math run <m:r>.
    style: 'p' (plain/upright? Wait: in OMML <m:sty m:val='p'/> means plain upright,
           omitted or 'i' is italic; 'b' bold; 'bi' bold-italic)
    Let's use:
      sty=None -> default math italic (variables like x, t, I)
      sty='p'  -> upright/plain (operators, numbers, text like Cov, E, exp)
      sty='b'  -> bold upright (vectors/matrices like A, P, s)
      sty='bi' -> bold italic
    """
    r = _el(_m("r"))
    if style and style != "i":
        rpr = _el(_m("rPr"), r)
        _el(_m("sty"), rpr, {_m("val"): style})
    wrpr = _el(_w("rPr"), r)
    _el(_w("rFonts"), wrpr, {
        _w("ascii"): "Cambria Math",
        _w("hAnsi"): "Cambria Math",
        _w("cs"): "Cambria Math",
        _w("eastAsia"): "宋体",
    })
    if bold:
        _el(_w("b"), wrpr)
    if sz_half_pt is not None:
        _el(_w("sz"), wrpr, {_w("val"): str(sz_half_pt)})
        _el(_w("szCs"), wrpr, {_w("val"): str(sz_half_pt)})
    t = _el(_m("t"), r)
    # Preserve leading/trailing spaces
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def mop(text, sz_half_pt=None):
    """Upright math operator or punctuation."""
    return mr(text, style="p", sz_half_pt=sz_half_pt)


def mvar(text, sz_half_pt=None):
    """Italic math variable."""
    return mr(text, style=None, sz_half_pt=sz_half_pt)


def mvec(text, sz_half_pt=None):
    """Bold upright vector/matrix symbol."""
    return mr(text, style="b", sz_half_pt=sz_half_pt)


def msub(base, sub):
    """Subscript: base_{sub}"""
    el = _el(_m("sSub"))
    e = _el(_m("e"), el)
    _append_children(e, base)
    s = _el(_m("sub"), el)
    _append_children(s, sub)
    return el


def msup(base, sup):
    """Superscript: base^{sup}"""
    el = _el(_m("sSup"))
    e = _el(_m("e"), el)
    _append_children(e, base)
    s = _el(_m("sup"), el)
    _append_children(s, sup)
    return el


def msubsup(base, sub, sup):
    """Sub+Superscript: base_{sub}^{sup}"""
    el = _el(_m("sSubSup"))
    e = _el(_m("e"), el)
    _append_children(e, base)
    s1 = _el(_m("sub"), el)
    _append_children(s1, sub)
    s2 = _el(_m("sup"), el)
    _append_children(s2, sup)
    return el


def mfrac(num, den):
    """Fraction: num / den"""
    el = _el(_m("f"))
    n = _el(_m("num"), el)
    _append_children(n, num)
    d = _el(_m("den"), el)
    _append_children(d, den)
    return el


def mrad(radicand, deg=None):
    """Radical / square root."""
    el = _el(_m("rad"))
    if deg is None:
        rpr = _el(_m("radPr"), el)
        _el(_m("degHide"), rpr, {_m("val"): "1"})
        _el(_m("deg"), el)
    else:
        d = _el(_m("deg"), el)
        _append_children(d, deg)
    e = _el(_m("e"), el)
    _append_children(e, radicand)
    return el


def mdelim(content, beg="(", end=")"):
    """Delimited expression ( ... ), { ... }, [ ... ], | ... |."""
    el = _el(_m("d"))
    dpr = _el(_m("dPr"), el)
    _el(_m("begChr"), dpr, {_m("val"): beg})
    _el(_m("endChr"), dpr, {_m("val"): end})
    e = _el(_m("e"), el)
    _append_children(e, content)
    return el


def mnary(chr_sym, sub, sup, body):
    """N-ary operator: sum ∑, integral ∫, product ∏."""
    el = _el(_m("nary"))
    npr = _el(_m("naryPr"), el)
    _el(_m("chr"), npr, {_m("val"): chr_sym})
    _el(_m("limLoc"), npr, {_m("val"): "subSup"})
    if sub is None:
        _el(_m("subHide"), npr, {_m("val"): "1"})
    if sup is None:
        _el(_m("supHide"), npr, {_m("val"): "1"})
    s1 = _el(_m("sub"), el)
    if sub is not None:
        _append_children(s1, sub)
    s2 = _el(_m("sup"), el)
    if sup is not None:
        _append_children(s2, sup)
    e = _el(_m("e"), el)
    _append_children(e, body)
    return el


def mcases(rows):
    """Piecewise cases { ... } using delimiter + matrix."""
    m = _el(_m("m"))
    mpr = _el(_m("mPr"), m)
    mcs = _el(_m("mcs"), mpr)
    mc = _el(_m("mc"), mcs)
    mcpr = _el(_m("mcPr"), mc)
    _el(_m("count"), mcpr, {_m("val"): "2"})
    _el(_m("mcJc"), mcpr, {_m("val"): "left"})
    for left_expr, right_expr in rows:
        mr_row = _el(_m("mr"), m)
        e1 = _el(_m("e"), mr_row)
        _append_children(e1, left_expr)
        e2 = _el(_m("e"), mr_row)
        _append_children(e2, right_expr)
    return mdelim([m], beg="{", end="")


def omath(items):
    """Build inline <m:oMath> node."""
    om = _el(_m("oMath"))
    _append_children(om, items)
    return om


def omath_para(items):
    """Build display <m:oMathPara> node."""
    omp = _el(_m("oMathPara"))
    om = omath(items)
    omp.append(om)
    return omp


def append_inline_math(paragraph, items):
    """Append an inline <m:oMath> to a python-docx paragraph."""
    paragraph._p.append(omath(items))


def add_display_equation(doc, items, eq_num=None, space_before_pt=1.5, space_after_pt=1.5):
    """
    Add a centered display equation paragraph, optionally with a right-aligned equation number.
    Uses a fixed-layout borderless 3-column table with explicit tblGrid and tcW
    so Word and WPS never shrink the middle equation column.
    """
    from docx.shared import Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    if eq_num is None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before_pt)
        p.paragraph_format.space_after = Pt(space_after_pt)
        p.paragraph_format.first_line_indent = Pt(0)
        p._p.append(omath_para(items))
        return p

    # Total printable width on A4 (21cm - 2*3.17cm) = 14.66cm ≈ 8312 dxa
    widths_cm = [0.9, 12.86, 0.9]
    widths_dxa = [int(round(w * 566.93)) for w in widths_cm]
    total_dxa = sum(widths_dxa)

    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    tblPr = tbl._tbl.tblPr
    # Explicit tblW
    tblW = tblPr.find(qn('w:tblW'))
    if tblW is None:
        tblW = OxmlElement('w:tblW')
        tblPr.append(tblW)
    tblW.set(qn('w:w'), str(total_dxa))
    tblW.set(qn('w:type'), 'dxa')

    # Fixed layout
    tblLayout = tblPr.find(qn('w:tblLayout'))
    if tblLayout is None:
        tblLayout = OxmlElement('w:tblLayout')
        tblPr.append(tblLayout)
    tblLayout.set(qn('w:type'), 'fixed')

    # Remove all borders
    borders = tblPr.find(qn('w:tblBorders'))
    if borders is not None:
        tblPr.remove(borders)
    borders = OxmlElement('w:tblBorders')
    for b_name in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        b = OxmlElement(f'w:{b_name}')
        b.set(qn('w:val'), 'none')
        borders.append(b)
    tblPr.append(borders)

    # Minimal cell margins
    tblCellMar = OxmlElement('w:tblCellMar')
    for side in ('top', 'bottom', 'left', 'right'):
        m = OxmlElement(f'w:{side}')
        m.set(qn('w:w'), '10' if side in ('top', 'bottom') else '0')
        m.set(qn('w:type'), 'dxa')
        tblCellMar.append(m)
    tblPr.append(tblCellMar)

    # Fix tblGrid column widths explicitly
    tblGrid = tbl._tbl.tblGrid
    for gc in list(tblGrid):
        tblGrid.remove(gc)
    for wd in widths_dxa:
        gc = OxmlElement('w:gridCol')
        gc.set(qn('w:w'), str(wd))
        tblGrid.append(gc)

    row = tbl.rows[0]
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:cantSplit'))

    for idx, (w_cm, w_dxa) in enumerate(zip(widths_cm, widths_dxa)):
        cell = row.cells[idx]
        cell.width = Cm(w_cm)
        tcPr = cell._tc.get_or_add_tcPr()
        tcW = tcPr.find(qn('w:tcW'))
        if tcW is None:
            tcW = OxmlElement('w:tcW')
            tcPr.append(tcW)
        tcW.set(qn('w:w'), str(w_dxa))
        tcW.set(qn('w:type'), 'dxa')
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_left = row.cells[0].paragraphs[0]
    p_left.paragraph_format.space_before = Pt(0)
    p_left.paragraph_format.space_after = Pt(0)

    p_eq = row.cells[1].paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.space_before = Pt(space_before_pt)
    p_eq.paragraph_format.space_after = Pt(space_after_pt)
    p_eq.paragraph_format.first_line_indent = Pt(0)
    p_eq._p.append(omath_para(items))

    p_num = row.cells[2].paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.space_before = Pt(space_before_pt)
    p_num.paragraph_format.space_after = Pt(space_after_pt)
    p_num.paragraph_format.first_line_indent = Pt(0)
    r_num = p_num.add_run(f"({eq_num})")
    r_num.font.name = "Times New Roman"
    r_num.font.size = Pt(9.5)
    return tbl
