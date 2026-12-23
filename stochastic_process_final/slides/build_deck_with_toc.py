#!/usr/bin/env python3
"""Extended slide_kit builder adding P_toc_outline and unified Blue-Left / Warm-Right layouts.

Unified visual grammar (extended from P04):
  - Calm Tongji Blue monochrome on left structure zones (tables, text, callouts, summary)
  - Warm cream non-blue hero visual zones on right (~59%-67% width)
Leaves global slide_kit/build_deck.py completely untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

KIT_DIR = Path(r"C:\Users\asus\.gemini\config\tools\slide_kit")
sys.path.insert(0, str(KIT_DIR))
from build_deck import DeckBuilder, hex_rgb, load_theme  # noqa: E402


class DeckBuilderWithTOC(DeckBuilder):
    def add_callout(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        style: str = "info",
        body_pt: float = 10.2,
    ):
        body_pt = max(float(body_pt), 10.2)
        palette = {
            "info": (self.C["primary_light"], self.C["blue_border"], self.C["primary_dark"]),
            "success": (self.C["success_bg"], self.C["success_border"], self.C["success"]),
            "danger": (self.C["danger_bg"], self.C["danger_border"], self.C["danger"]),
            "warn": (self.C["warn_bg"], self.C["warn_border"], self.C["warn"]),
        }
        bg, bd, fg = palette.get(style, palette["info"])
        self.add_rect(slide, x, y, w, h, fill=bg, border=bd, border_pt=0.9)
        tb = slide.shapes.add_textbox(Inches(x + 0.12), Inches(y + 0.05), Inches(w - 0.24), Inches(h - 0.10))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.01)
        p0 = tf.paragraphs[0]
        p0.line_spacing = 1.10
        p0.space_after = Pt(2)
        r0 = p0.add_run()
        r0.text = f"➤  {title}"
        self.set_run_font(r0, pt=body_pt + 0.8, bold=True, color=fg, is_title=True)
        for line in str(body).split("\n"):
            p = tf.add_paragraph()
            p.line_spacing = 1.14
            r = p.add_run()
            r.text = line
            self.set_run_font(r, pt=body_pt, bold=False, color=self.C["text_main"])

    def add_booktabs_table(
        self,
        slide,
        x: float,
        y: float,
        w: float,
        h: float,
        headers: list[str],
        rows: list[list[Any]],
        col_widths: list[float] | None = None,
        row_highlights: dict[int | str, str] | None = None,
        cell_colors: dict[str, str] | None = None,
        font_pt: float = 10.4,
    ):
        head_pt = max(float(font_pt), 10.2)
        body_pt = max(head_pt - 0.2, 10.0)
        nrows = len(rows) + 1
        ncols = len(headers)
        shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
        table = shape.table
        tblPr = table._tbl.tblPr
        for attr in ("bandRow", "firstRow", "bandCol", "firstCol", "lastRow", "lastCol"):
            tblPr.set(attr, "0")

        if col_widths and len(col_widths) == ncols:
            total = sum(col_widths)
            for ci, cw in enumerate(col_widths):
                table.columns[ci].width = Inches(w * (cw / total))
        else:
            for ci in range(ncols):
                table.columns[ci].width = Inches(w / ncols)

        row_h = h / nrows
        for ri in range(nrows):
            table.rows[ri].height = Inches(row_h)

        hi_map = {int(k): v for k, v in row_highlights.items()} if row_highlights else {}
        cc_map = cell_colors or {}

        for ci, htext in enumerate(headers):
            cell = table.cell(0, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = hex_rgb(self.C["primary_light"])
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.03)
            cell.margin_right = Inches(0.03)
            cell.margin_top = Inches(0.015)
            cell.margin_bottom = Inches(0.015)
            self._set_cell_borders(
                cell,
                top=(self.C["primary_dark"], 1.3),
                bottom=(self.C["primary"], 0.9),
            )
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(htext)
            self.set_run_font(r, pt=head_pt, bold=True, color=self.C["primary_dark"], is_title=True)

        hi_fills = {
            "blue": self.C["primary_light"],
            "green": self.C["success_bg"],
            "amber": self.C["warn_bg"],
            "red": self.C["danger_bg"],
        }
        for ri, row in enumerate(rows):
            tr_idx = ri + 1
            is_last = (ri == len(rows) - 1)
            bg = hi_fills.get(hi_map.get(ri, ""), "#FFFFFF" if ri % 2 == 0 else "#F8FAFC")
            for ci, val in enumerate(row):
                cell = table.cell(tr_idx, ci)
                cell.fill.solid()
                cell.fill.fore_color.rgb = hex_rgb(bg)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = Inches(0.03)
                cell.margin_right = Inches(0.03)
                cell.margin_top = Inches(0.012)
                cell.margin_bottom = Inches(0.012)
                self._set_cell_borders(
                    cell,
                    bottom=(self.C["primary_dark"], 1.2) if is_last else ("#E2E8F0", 0.5),
                )
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = str(val)
                cc_key = f"{ri},{ci}"
                fg = self.C.get(cc_map[cc_key], cc_map[cc_key]) if cc_key in cc_map else self.C["text_main"]
                is_bold = (cc_key in cc_map) or (ri in hi_map and ci == 0)
                self.set_run_font(r, pt=body_pt, bold=is_bold, color=fg)
        return shape

    def build(self, slides_spec: list[dict[str, Any]], out_path: str) -> None:
        super().build(slides_spec, out_path)
        # Post-pass: ensure cover info >= 12.5pt and footer/page numbers crisp at 9.5pt
        from pptx import Presentation
        prs = Presentation(out_path)
        for si, slide in enumerate(prs.slides, 1):
            for sh in slide.shapes:
                if not sh.has_text_frame:
                    continue
                for p in sh.text_frame.paragraphs:
                    for r in p.runs:
                        if not r.text.strip() or not r.font.size:
                            continue
                        sz = r.font.size.pt
                        if si == 1 and 10.5 <= sz <= 11.5:
                            r.font.size = Pt(12.5)
                        elif 8.9 <= sz <= 9.3 and ("同济大学《随机过程》" in r.text or f"{si} / " in r.text):
                            r.font.size = Pt(9.5)
        prs.save(out_path)

    def render_P_toc_outline(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(
            slide,
            spec.get("section", "目录"),
            spec.get("title", "汇报目录"),
            pnum,
        )

        card_x, card_y, card_w, card_h = 0.52, 1.04, 12.29, 5.88
        self.add_rect(
            slide, card_x, card_y, card_w, card_h,
            fill="#FFFFFF", border=self.C["card_border"], border_pt=0.85,
        )
        self.add_rect(slide, card_x, card_y, card_w, 0.045, fill=self.C["primary_dark"])

        items: list[dict[str, Any]] = spec.get("items", [])
        active = spec.get("active_section", "all")
        is_all = (active == "all")

        weights = [1.0 + 0.56 * len(it.get("children", [])) for it in items]
        total_weight = sum(weights) + 0.35 * max(len(items) - 1, 0)
        usable_h = card_h - 0.86
        cur_y = card_y + 0.44
        unit_h = usable_h / max(total_weight, 1.0)

        for idx, it in enumerate(items):
            is_active = is_all or (idx == active)
            main_color = "#000000" if is_active else "#C2CAD6"
            sub_color = "#1F2937" if is_active else "#D0D7E2"
            children: list[str] = it.get("children", [])
            block_h = unit_h * (1.0 + 0.56 * len(children))

            if (not is_all) and is_active:
                self.add_rect(
                    slide, card_x + 0.58, cur_y + 0.04, 0.075, block_h - 0.08,
                    fill=self.C["primary"],
                )
                self.add_rect(
                    slide, card_x + 0.655, cur_y + 0.04, card_w - 1.32, block_h - 0.08,
                    fill="#F5F8FC", border=None,
                )

            row_h = min(unit_h * 0.92, 0.54)
            self.add_textbox(
                slide,
                card_x + 0.92, cur_y + 0.02, card_w - 2.60, row_h,
                f"➢  {it.get('title', '')}",
                pt=19.5, bold=is_active, color=main_color,
                valign=MSO_ANCHOR.MIDDLE, is_title=True, line_spacing=1.10,
            )

            tag = it.get("tag", "")
            if tag:
                self.add_textbox(
                    slide,
                    card_x + card_w - 2.15, cur_y + 0.04, 1.28, row_h - 0.04,
                    tag,
                    pt=13.0, bold=is_active,
                    color=self.C["primary"] if is_active else "#D0D7E2",
                    align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE,
                )

            sub_y = cur_y + row_h + 0.04
            sub_h = min(unit_h * 0.52, 0.34)
            for child in children:
                self.add_textbox(
                    slide,
                    card_x + 1.56, sub_y, card_w - 2.60, sub_h,
                    f"▸  {child}",
                    pt=14.5, bold=is_active, color=sub_color,
                    valign=MSO_ANCHOR.MIDDLE, is_title=False, line_spacing=1.12,
                )
                sub_y += unit_h * 0.56

            cur_y += block_h + unit_h * 0.35

        hint = spec.get("hint", "")
        if hint:
            self.add_textbox(
                slide,
                card_x + 0.92, card_y + card_h - 0.42, card_w - 1.84, 0.28,
                hint,
                pt=11.2, bold=False, color=self.C["text_muted"],
                align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE,
            )

    def _add_blue_bullets(self, slide, x: float, y: float, w: float, h: float,
                          items: list[dict[str, Any]], pt: float = 10.4, line_sp: float = 1.15):
        n = max(len(items), 1)
        slot_h = h / n
        blue_shades = [self.C["primary_dark"], self.C["primary"], "#2B74B9"]
        for i, item in enumerate(items):
            yy = y + i * slot_h
            tone = item.get("tone")
            if tone == "primary_dark":
                c_hex = self.C["primary_dark"]
            elif tone == "primary":
                c_hex = self.C["primary"]
            elif tone and str(tone).startswith("#"):
                c_hex = tone
            else:
                c_hex = blue_shades[i % len(blue_shades)]
            prefix = f"{i+1}. " if item.get("numbered", True) else "• "
            self.add_textbox(slide, x, yy, w, 0.26, prefix + item.get("title", ""),
                             pt=pt + 0.8, bold=True, color=c_hex, is_title=True, line_spacing=1.08)
            self.add_textbox(slide, x, yy + 0.24, w, slot_h - 0.26, item.get("body", ""),
                             pt=pt, color=self.C["text_main"], line_spacing=line_sp)

    # ── P11: Top blue KPI strip + Left 1/3 blue numbered points + Right 2/3 warm EDA
    def render_P1_kpi_bullets_fig(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)
        self.add_card(slide, 0.38, 0.92, 12.573, 1.15, title=spec.get("overview_title", "核心概览"))
        kpis = spec.get("kpis", [])[:3]
        for i, k in enumerate(kpis):
            kx = 0.54 + i * 1.44
            self.add_rect(slide, kx, 1.32, 1.32, 0.62, fill=self.C["primary_light"], border=self.C["blue_border"], border_pt=0.7)
            self.add_textbox(slide, kx, 1.34, 1.32, 0.31, str(k.get("value", "")), pt=13.5, bold=True, color=self.C["primary"], align=PP_ALIGN.CENTER, is_title=True)
            self.add_textbox(slide, kx, 1.66, 1.32, 0.26, str(k.get("label", "")), pt=10.2, color=self.C["text_sub"], align=PP_ALIGN.CENTER)
        self.add_textbox(slide, 4.92, 1.24, 7.82, 0.76, spec.get("overview_text", ""), pt=11.0, color=self.C["text_main"], valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

        # Left 1/3 card with blue-only numbered points
        self.add_card(slide, 0.38, 2.20, 4.36, 4.82, title=spec.get("points_title", "核心发现"))
        pts = spec.get("points", [])
        n = max(len(pts), 1)
        slot_h = 4.20 / n
        blue_cols = [self.C["primary_dark"], self.C["primary"], "#2B74B9"]
        for i, item in enumerate(pts):
            yy = 2.66 + i * slot_h
            c_hex = blue_cols[i % len(blue_cols)]
            from pptx.enum.shapes import MSO_SHAPE
            ov = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.52), Inches(yy + 0.04), Inches(0.30), Inches(0.30))
            ov.fill.solid()
            ov.fill.fore_color.rgb = self._hex_rgb(c_hex)
            ov.line.fill.background()
            ov.shadow.inherit = False
            tf_b = ov.text_frame
            tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf_b.margin_left = tf_b.margin_right = tf_b.margin_top = tf_b.margin_bottom = Inches(0)
            pb = tf_b.paragraphs[0]
            pb.alignment = PP_ALIGN.CENTER
            rb = pb.add_run()
            rb.text = str(i + 1)
            self.set_run_font(rb, pt=11.0, bold=True, color="#FFFFFF")
            self.add_textbox(slide, 0.90, yy + 0.01, 3.70, 0.32, item.get("title", ""),
                             pt=12.0, bold=True, color=c_hex, is_title=True, line_spacing=1.10)
            self.add_textbox(slide, 0.90, yy + 0.35, 3.70, slot_h - 0.40, item.get("body", ""),
                             pt=10.8, color=self.C["text_main"], line_spacing=1.20)

        # Right 2/3 warm non-blue hero EDA card (clean cropped a/b + native editable panel c)
        self.add_card(slide, 4.94, 2.20, 8.013, 4.82, title=spec.get("fig_title", "结果与分布总览"))
        from pptx.enum.shapes import MSO_SHAPE
        cream, ink, sub = "#FFFDF9", "#4B4039", "#6E6259"
        grid, axis_col, taupe, sage, terra = "#E7DDD2", "#8B8178", "#A99A8B", "#4E7D5E", "#C25134"
        self.add_rect(slide, 5.08, 2.60, 7.72, 4.30, fill=cream, border=None)

        top_ab = spec.get("top_ab_fig", "charts_v2/fig_u_q3_eda_ab.png")
        ab_path = (Path(top_ab) if Path(top_ab).is_absolute() else (Path(__file__).resolve().parent / top_ab))
        if ab_path.is_file():
            slide.shapes.add_picture(str(ab_path), Inches(5.14), Inches(2.64), width=Inches(7.60))

        def txt(x, y, w, h, t, pt=8.0, bold=False, color=ink, align=PP_ALIGN.LEFT):
            tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
            tf = tb.text_frame
            tf.word_wrap = False
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
            p = tf.paragraphs[0]
            p.alignment = align
            r = p.add_run()
            r.text = t
            self.set_run_font(r, pt=pt, bold=bold, color=color)
            return tb

        txt(5.18, 4.94, 7.52, 0.24,
            spec.get("panel_c_title", "c  三态预报波动与误差分布不均：多云态误差最高，驱动跨模态状态推断"),
            pt=9.2, bold=True, color=ink, align=PP_ALIGN.LEFT)
        txt(5.18, 5.20, 1.35, 0.18, "归一化误差 (%)", pt=8.0, bold=True, color=ink, align=PP_ALIGN.LEFT)
        self.add_rect(slide, 9.05, 5.24, 0.16, 0.10, fill=taupe, border=None)
        txt(9.25, 5.20, 1.60, 0.18, spec.get("panel_c_legend_a", "两阶段条件 HMM"), pt=8.0, bold=False, color=ink)
        self.add_rect(slide, 10.88, 5.24, 0.16, 0.10, fill=sage, border=None)
        txt(11.08, 5.20, 1.65, 0.18, spec.get("panel_c_legend_b", "Spectral-Bayes HMM"), pt=8.0, bold=False, color=ink)

        x0, x1 = 5.64, 12.60
        y_base = 6.38
        scale = 0.19  # 5.0% -> 0.95 in
        for val, col, thick in [(0, axis_col, 0.012), (2, grid, 0.008), (4, grid, 0.008)]:
            yy = y_base - val * scale
            self.add_rect(slide, x0, yy - thick / 2, x1 - x0, thick, fill=col, border=None)
            txt(5.34, yy - 0.09, 0.24, 0.18, str(val), pt=8.0, bold=False, color=sub, align=PP_ALIGN.RIGHT)

        groups = spec.get("panel_c_groups", [
            {"label": "阴天 (180站日)", "sub": "低辐照·平稳", "a": 2.22, "b": 1.94, "highlight": False},
            {"label": "多云·误差最高 (180站日)", "sub": "波动最剧烈", "a": 4.50, "b": 4.09, "highlight": True},
            {"label": "晴朗 (165站日)", "sub": "高辐照·清晰", "a": 1.65, "b": 1.20, "highlight": False},
        ])
        bw, gap = 0.42, 0.06
        cxs = [6.82, 9.12, 11.42]
        for cx, g in zip(cxs, groups):
            xa = cx - bw - gap / 2
            xb = cx + gap / 2
            ha, hb = float(g["a"]) * scale, float(g["b"]) * scale
            ya, yb = y_base - ha, y_base - hb
            self.add_rect(slide, xa, ya, bw, ha, fill=taupe, border=None)
            self.add_rect(slide, xb, yb, bw, hb, fill=sage, border=None)
            txt(xa + bw / 2 - 0.28, ya - 0.19, 0.56, 0.18, f"{float(g['a']):.2f}%", pt=8.2, bold=False, color=sub, align=PP_ALIGN.CENTER)
            txt(xb + bw / 2 - 0.28, yb - 0.19, 0.56, 0.18, f"{float(g['b']):.2f}%", pt=8.2, bold=True, color=sage, align=PP_ALIGN.CENTER)

            tb = slide.shapes.add_textbox(Inches(cx - 1.075), Inches(6.42), Inches(2.15), Inches(0.42))
            tf = tb.text_frame
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.TOP
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
            p1 = tf.paragraphs[0]
            p1.alignment = PP_ALIGN.CENTER
            p1.space_after = Pt(1.0)
            r1 = p1.add_run(); r1.text = g["label"]
            self.set_run_font(r1, pt=8.4, bold=True, color=ink)
            p2 = tf.add_paragraph()
            p2.alignment = PP_ALIGN.CENTER
            r2 = p2.add_run(); r2.text = g.get("sub", "")
            self.set_run_font(r2, pt=7.8, bold=bool(g.get("highlight")), color=(terra if g.get("highlight") else sub))

    def _hex_rgb(self, val: str):
        from build_deck import hex_rgb
        return hex_rgb(val)

    # ── P07: Left 1/3 blue cards + table + Right 2/3 warm Q2 pipeline hero
    def render_P2_pipeline_table_cards(self, slide, spec: dict[str, Any], pnum: int) -> None:
        if not spec.get("right_fig_path"):
            super().render_P2_pipeline_table_cards(slide, spec, pnum)
            return

        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)
        cards = spec.get("right_cards", [])

        # Top-left blue text card combining method roles & evaluation rules
        self.add_card(slide, 0.38, 0.92, 4.36, 2.76, title="五种方法与统一评测口径")
        y_cur = 1.38
        if len(cards) >= 1:
            self.add_textbox(slide, 0.52, y_cur, 4.08, 0.25, cards[0].get("title", ""),
                             pt=11.0, bold=True, color=self.C["primary_dark"], is_title=True)
            self.add_textbox(slide, 0.52, y_cur + 0.26, 4.08, 1.00, cards[0].get("body", ""),
                             pt=10.2, color=self.C["text_main"], line_spacing=1.15)
            y_cur += 1.28
        if len(cards) >= 2:
            self.add_rect(slide, 0.52, y_cur - 0.04, 4.08, 0.012, fill="#DCE6F2")
            self.add_textbox(slide, 0.52, y_cur + 0.02, 4.08, 0.25, cards[1].get("title", ""),
                             pt=11.0, bold=True, color=self.C["primary"], is_title=True)
            self.add_textbox(slide, 0.52, y_cur + 0.28, 4.08, 0.72, cards[1].get("body", ""),
                             pt=10.2, color=self.C["text_main"], line_spacing=1.14)

        # Bottom-left table + calm blue callout card
        self.add_card(slide, 0.38, 3.80, 4.36, 3.22, title=spec.get("table_title", "关键统计"))
        tbl = spec.get("table", {})
        if tbl.get("headers"):
            self.add_booktabs_table(
                slide, 0.46, 4.18, 4.20, 1.62,
                tbl["headers"], tbl.get("rows", []),
                col_widths=tbl.get("col_widths"),
                row_highlights=tbl.get("row_highlights"),
                cell_colors=tbl.get("cell_colors"),
                font_pt=tbl.get("font_pt", 10.4),
            )
        co = spec.get("callout", {})
        if co:
            self.add_callout(slide, 0.46, 5.90, 4.20, 1.02,
                             co.get("title", ""), co.get("body", ""),
                             style="info", body_pt=10.2)

        # Right 2/3 full-height warm non-blue hero Pipeline
        self.add_card(slide, 4.94, 0.92, 8.013, 6.10, title=spec.get("right_fig_title", "第二题分层比较与回溯流程"))
        self.add_image_fit(slide, spec.get("right_fig_path"), 5.08, 1.34, 7.74, 5.56)

    # ── P04 (left_fig_path) & P11 (no left_fig_path): Left 1/3 blue + Right 2/3 warm pipeline
    def render_P3_table_mech_fig(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)

        if spec.get("left_fig_path"):
            # P04 (preserved exactly)
            self.add_card(slide, 0.38, 0.92, 4.24, 2.48, title=spec.get("table_title", "任务与数据设置"))
            tbl = spec.get("table", {})
            if tbl.get("headers"):
                self.add_booktabs_table(
                    slide, 0.48, 1.36, 4.04, 1.94,
                    tbl["headers"], tbl.get("rows", []),
                    col_widths=tbl.get("col_widths"),
                    row_highlights=tbl.get("row_highlights"),
                    cell_colors=tbl.get("cell_colors"),
                    font_pt=tbl.get("font_pt", 9.0),
                )

            lf_title = spec.get("left_fig_title", "")
            self.add_card(slide, 0.38, 3.52, 4.24, 1.94, title=lf_title)
            if lf_title:
                self.add_image_fit(slide, spec.get("left_fig_path"), 0.44, 3.88, 4.12, 1.52)
            else:
                self.add_image_fit(slide, spec.get("left_fig_path"), 0.44, 3.58, 4.12, 1.82)

            extra = spec.get("note_card", {})
            self.add_card(slide, 0.38, 5.56, 4.24, 1.46, title=extra.get("title", "Agentic Workflow 三阶段机制"))
            self.add_textbox(slide, 0.48, 5.93, 4.04, 1.04, extra.get("body", ""),
                             pt=10.2, color=self.C["text_main"], line_spacing=1.15)

            self.add_card(slide, 4.82, 0.92, 8.133, 6.10, title=spec.get("fig_title", "Agentic Workflow：训练调参 → 验证选型 → 测试评估"))
            self.add_image_fit(slide, spec.get("fig_path"), 4.96, 1.34, 7.853, 5.56)
            return

        # P08 & P12: Same 1/3 blue-only left + 2/3 full-height warm non-blue hero pipeline
        self.add_card(slide, 0.38, 0.92, 4.24, 2.74, title=spec.get("table_title", "模型参数与检验"))
        tbl = spec.get("table", {})
        if tbl.get("headers"):
            self.add_booktabs_table(
                slide, 0.45, 1.34, 4.10, 2.22,
                tbl["headers"], tbl.get("rows", []),
                col_widths=tbl.get("col_widths"),
                row_highlights=tbl.get("row_highlights"),
                cell_colors=tbl.get("cell_colors"),
                font_pt=tbl.get("font_pt", 10.3),
            )

        co = spec.get("callout", {})
        if co:
            self.add_callout(slide, 0.38, 3.76, 4.24, 1.56,
                             co.get("title", ""), co.get("body", ""),
                             style="info", body_pt=10.2)

        extra = spec.get("note_card", {})
        self.add_card(slide, 0.38, 5.42, 4.24, 1.60, title=extra.get("title", "关键细节"))
        self.add_textbox(slide, 0.48, 5.80, 4.04, 1.14, extra.get("body", ""),
                         pt=10.2, color=self.C["text_main"], line_spacing=1.15)

        self.add_card(slide, 4.82, 0.92, 8.133, 6.10, title=spec.get("fig_title", "三态隐马尔可夫生成模型与单参数平滑推理流程"))
        self.add_image_fit(slide, spec.get("fig_path"), 4.96, 1.34, 7.853, 5.56)

    # ── P05 (split_1_2) & P12 (wide table + bottom blue-left / warm-right)
    def render_P4_main_table_findings(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)

        if spec.get("layout_mode") == "split_1_2":
            # P05: Left 1/3 blue table + findings; Right 2/3 warm hero May 14 curve
            self.add_card(slide, 0.38, 0.92, 4.24, 2.20, title=spec.get("table_title", "评测结果"))
            tbl = spec.get("table", {})
            if tbl.get("headers"):
                self.add_booktabs_table(
                    slide, 0.48, 1.36, 4.04, 1.62,
                    tbl["headers"], tbl.get("rows", []),
                    col_widths=tbl.get("col_widths"),
                    row_highlights=tbl.get("row_highlights"),
                    cell_colors=tbl.get("cell_colors"),
                    font_pt=tbl.get("font_pt", 9.0),
                )
            self.add_card(slide, 0.38, 3.24, 4.24, 3.78, title=spec.get("findings_title", "结果分析"))
            self._add_blue_bullets(slide, 0.52, 3.66, 3.96, 3.20, spec.get("findings", []), pt=10.8, line_sp=1.20)

            self.add_card(slide, 4.82, 0.92, 8.133, 6.10, title=spec.get("fig_title", "指标对比图"))
            self.add_image_fit(slide, spec.get("fig_path"), 4.96, 1.36, 7.853, 5.48)
            return

        # P13: Full-width calm blue table + Bottom Left 1/3 blue findings + Bottom Right 2/3 warm forest plot
        self.add_card(slide, 0.38, 0.90, 12.573, 3.16, title=spec.get("table_title", ""))
        tbl = spec.get("table", {})
        if tbl.get("headers"):
            self.add_booktabs_table(
                slide, 0.54, 1.36, 12.253, 2.58,
                tbl["headers"], tbl.get("rows", []),
                col_widths=tbl.get("col_widths"),
                row_highlights=tbl.get("row_highlights"),
                cell_colors=tbl.get("cell_colors"),
                font_pt=tbl.get("font_pt", 10.6),
            )
        self.add_card(slide, 0.38, 4.18, 4.36, 2.84, title=spec.get("findings_title", "主要发现"))
        self._add_blue_bullets(slide, 0.50, 4.56, 4.12, 2.38, spec.get("findings", []), pt=10.2, line_sp=1.13)

        self.add_card(slide, 4.94, 4.18, 8.013, 2.84, title=spec.get("fig_title", "消融对比图"))
        self.add_image_fit(slide, spec.get("fig_path"), 5.08, 4.56, 7.74, 2.34)

    # ── P08: Left 38% blue table + callout + notes; Right 62% warm maxerr + strat bars
    def render_P5_gallery_confusion(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)

        # Left column (blue-only structure)
        self.add_card(slide, 0.38, 0.92, 4.82, 2.98, title=spec.get("table_title", "分组误差对比"))
        tbl = spec.get("table", {})
        if tbl.get("headers"):
            self.add_booktabs_table(
                slide, 0.45, 1.32, 4.68, 2.48,
                tbl["headers"], tbl.get("rows", []),
                col_widths=tbl.get("col_widths"),
                row_highlights=tbl.get("row_highlights"),
                cell_colors=tbl.get("cell_colors"),
                font_pt=tbl.get("font_pt", 10.2),
            )

        self.add_card(slide, 0.38, 4.02, 4.82, 3.00, title="大误差成因与适用条件")
        co = spec.get("callout", {})
        if co:
            self.add_callout(slide, 0.46, 4.46, 4.66, 1.06,
                             co.get("title", ""), co.get("body", ""),
                             style="info", body_pt=10.2)
        notes_cards = spec.get("note_cards", [])[:2]
        if notes_cards:
            self._add_blue_bullets(
                slide, 0.48, 5.60, 4.62, 1.36,
                [{"title": nc.get("title", ""), "body": nc.get("body", ""), "numbered": False,
                  "tone": "primary_dark" if i == 0 else "primary"} for i, nc in enumerate(notes_cards)],
                pt=10.2, line_sp=1.10,
            )

        # Right column (warm non-blue hero charts)
        self.add_card(slide, 5.38, 0.92, 7.573, 3.74, title=spec.get("left_fig_title", "最大误差窗口对照"))
        self.add_image_fit(slide, spec.get("left_fig_path"), 5.52, 1.32, 7.30, 3.22)

        self.add_card(slide, 5.38, 4.78, 7.573, 2.24, title=spec.get("right_fig_title", "小变化组 vs 大变化组对比"))
        self.add_image_fit(slide, spec.get("right_fig_path"), 5.52, 5.18, 7.30, 1.72)

    # ── P13: Left 41% blue table + bullets; Right 59% full-height warm 2-panel hero
    def render_P6_ablation_curves(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)

        self.add_card(slide, 0.38, 0.92, 5.12, 3.52, title=spec.get("table_title", "替代模型对比"))
        tbl = spec.get("table", {})
        if tbl.get("headers"):
            self.add_booktabs_table(
                slide, 0.46, 1.34, 4.96, 2.98,
                tbl["headers"], tbl.get("rows", []),
                col_widths=tbl.get("col_widths"),
                row_highlights=tbl.get("row_highlights"),
                cell_colors=tbl.get("cell_colors"),
                font_pt=tbl.get("font_pt", 10.4),
            )

        self.add_card(slide, 0.38, 4.56, 5.12, 2.46, title=spec.get("findings_title", "假设 H2 检验与融合退化分析"))
        self._add_blue_bullets(slide, 0.50, 4.94, 4.88, 2.00, spec.get("findings", []), pt=10.2, line_sp=1.13)

        self.add_card(slide, 5.68, 0.92, 7.273, 6.10, title=spec.get("fig_title", "替代随机过程相对误差增幅与理论误差下界"))
        self.add_image_fit(slide, spec.get("fig_path"), 5.82, 1.34, 7.00, 5.56)

    # ── P15: Left 41% blue table + findings; Right 59% warm heatmap/chips + warm drift/chips
    def render_P7_dashboard_2x2(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)

        # Left top: 12-month check table (calm blue)
        self.add_card(slide, 0.38, 0.92, 5.18, 2.68, title=spec.get("table_title", "12 月检查与偏置对比"))
        tbl = spec.get("table", {})
        if tbl.get("headers"):
            self.add_booktabs_table(
                slide, 0.46, 1.34, 5.02, 2.14,
                tbl["headers"], tbl.get("rows", []),
                col_widths=tbl.get("col_widths"),
                row_highlights=tbl.get("row_highlights"),
                cell_colors=tbl.get("cell_colors"),
                font_pt=tbl.get("font_pt", 10.4),
            )

        # Left bottom: findings (calm blue)
        self.add_card(slide, 0.38, 3.72, 5.18, 2.70, title=spec.get("findings_title", "接口自测、失败日与适用范围"))
        self._add_blue_bullets(slide, 0.50, 4.08, 4.94, 2.26, spec.get("findings", []), pt=10.2, line_sp=1.13)

        # Right top: Warm caramel transition heatmap + 3 warm consistency chips (zero blue!)
        self.add_card(slide, 5.74, 0.92, 7.213, 2.68, title=spec.get("top_left_title", "全年 365 天状态转移与一致性检验"))
        self.add_image_fit(slide, spec.get("top_left_fig"), 5.86, 1.30, 3.05, 2.20)
        self.add_textbox(slide, 9.02, 1.30, 3.80, 0.58, spec.get("top_left_text", ""),
                         pt=10.2, color="#4B4039", line_spacing=1.15)
        warm_diag = [
            ("#FAF4F5", "#D9BFC3", "#8C525C"),
            ("#F2F7F3", "#B9D1C0", "#4E7D5E"),
            ("#FCF6EF", "#E2C9AE", "#B8733E"),
        ]
        for i, kv in enumerate(spec.get("diag_kpis", [])[:3]):
            ky = 1.94 + i * 0.52
            bg, bd, fg = warm_diag[i % 3]
            self.add_rect(slide, 9.02, ky, 3.80, 0.45, fill=bg, border=bd, border_pt=0.8)
            self.add_textbox(slide, 9.10, ky, 2.22, 0.45, kv.get("label", ""),
                             pt=10.2, bold=True, color="#2E2623", valign=MSO_ANCHOR.MIDDLE)
            self.add_textbox(slide, 11.28, ky, 1.48, 0.45, kv.get("value", ""),
                             pt=10.6, bold=True, color=fg, align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)

        # Right bottom: Warm drift chart + 3 warm semantic KPI chips (zero blue!)
        self.add_card(slide, 5.74, 3.72, 7.213, 2.70, title=spec.get("right_fig_title", "7 折逐折误差对比"))
        self.add_image_fit(slide, spec.get("right_fig_path"), 5.86, 4.10, 4.10, 2.18)
        warm_kpis = {
            "success": ("#F2F7F3", "#B9D1C0", "#4E7D5E"),
            "info": ("#FCF6EF", "#E2C9AE", "#B8733E"),
            "danger": ("#FAECE8", "#E3BDB2", "#C25134"),
        }
        for i, kc in enumerate(spec.get("right_kpis", [])[:3]):
            ky = 4.12 + i * 0.74
            bg, bd, fg = warm_kpis.get(kc.get("tone", "info"), warm_kpis["info"])
            self.add_rect(slide, 10.04, ky, 2.80, 0.65, fill=bg, border=bd, border_pt=0.85)
            self.add_textbox(slide, 10.12, ky + 0.04, 1.18, 0.57, str(kc.get("value", "")),
                             pt=14.6, bold=True, color=fg, valign=MSO_ANCHOR.MIDDLE, is_title=True)
            self.add_textbox(slide, 11.30, ky + 0.04, 1.48, 0.57, str(kc.get("label", "")),
                             pt=10.2, color="#2E2623", valign=MSO_ANCHOR.MIDDLE, line_spacing=1.12)

        if spec.get("banner"):
            self.add_rect(slide, 0.38, 6.56, 12.573, 0.46, fill=self.C["primary_light"], border=self.C["blue_border"], border_pt=0.75)
            self.add_textbox(slide, 0.56, 6.56, 12.22, 0.46, spec["banner"], pt=11.0, bold=True, color=self.C["primary_dark"], valign=MSO_ANCHOR.MIDDLE)

    # ── P16: Calm cohesive Tongji Blue monochrome 3-column summary
    def render_P8_three_column_summary(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)
        cols = spec.get("columns", [])[:3]
        palette = [
            ("#0A2F5C", "#EEF4FB", "#B9D1EC"),
            ("#1D5FA7", "#F2F6FA", "#C4D8EE"),
            ("#005BAC", "#EBF3FC", "#B3CFEE"),
        ]
        cw = 3.98
        gap = 0.316
        for i, col in enumerate(cols):
            cx = 0.38 + i * (cw + gap)
            fg, bg, bd = palette[i % 3]
            self.add_card(slide, cx, 1.00, cw, 5.92)
            self.add_rect(slide, cx, 1.00, cw, 0.56, fill=fg)
            self.add_textbox(slide, cx + 0.22, 1.00, cw - 0.44, 0.56, col.get("title", ""),
                             pt=15.0, bold=True, color="#FFFFFF", valign=MSO_ANCHOR.MIDDLE, is_title=True)
            self.add_rect(slide, cx + 0.20, 1.78, cw - 0.40, 1.06, fill=bg, border=bd, border_pt=0.9)
            self.add_textbox(slide, cx + 0.26, 1.90, cw - 0.52, 0.48, col.get("kpi", ""),
                             pt=20.0, bold=True, color=fg, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, is_title=True)
            self.add_textbox(slide, cx + 0.26, 2.40, cw - 0.52, 0.34, col.get("kpi_sub", ""),
                             pt=11.0, color=self.C["text_sub"], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
            items = col.get("items", [])
            n = max(len(items), 1)
            ih = min(1.22, 3.70 / n) if n <= 2 else 3.70 / n
            for j, it in enumerate(items):
                iy = 3.06 + j * ih
                tb = slide.shapes.add_textbox(Inches(cx + 0.22), Inches(iy), Inches(cw - 0.44), Inches(ih - 0.08))
                tf = tb.text_frame
                tf.word_wrap = True
                tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.01)
                p = tf.paragraphs[0]
                p.line_spacing = 1.22
                rb = p.add_run()
                rb.text = f"●  {it.get('title', '')}："
                self.set_run_font(rb, pt=11.6, bold=True, color=fg)
                rt = p.add_run()
                rt.text = it.get("body", "")
                self.set_run_font(rt, pt=11.2, bold=False, color=self.C["text_main"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Build academic PPTX with TOC transition slides")
    ap.add_argument("spec", help="Path to deck_spec.json")
    ap.add_argument("-o", "--output", required=True, help="Output .pptx path")
    ap.add_argument("--theme", default=None, help="Theme name or JSON path")
    args = ap.parse_args()

    spec_path = Path(args.spec).resolve()
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    meta = data.get("meta", {})
    theme_name = args.theme or meta.get("theme") or "tongji_academic"
    theme = load_theme(theme_name)
    slides = data.get("slides", [])
    if not slides:
        raise ValueError("deck_spec.json contains no slides")

    builder = DeckBuilderWithTOC(theme, meta, spec_path.parent)
    builder.build(slides, args.output)
    print(json.dumps({
        "ok": True,
        "output": str(Path(args.output).resolve()),
        "theme": theme.get("name", theme_name),
        "slides": len(slides),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
