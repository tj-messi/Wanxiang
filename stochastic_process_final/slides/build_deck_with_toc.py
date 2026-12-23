#!/usr/bin/env python3
"""Extended slide_kit builder adding P_toc_outline layout (modeled after reference weekly report).

Shows a full black-bold overview TOC slide, and before each major section shows a
section-transition TOC slide where ONLY the upcoming section and its sub-items are
bold black (#000000 / #111827) while all other sections fade to light gray (#BCC5D2).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

KIT_DIR = Path(r"C:\Users\asus\.gemini\config\tools\slide_kit")
sys.path.insert(0, str(KIT_DIR))
from build_deck import DeckBuilder, load_theme  # noqa: E402


class DeckBuilderWithTOC(DeckBuilder):
    def render_P_toc_outline(self, slide, spec: dict[str, Any], pnum: int) -> None:
        self.add_chrome(
            slide,
            spec.get("section", "目录"),
            spec.get("title", "汇报目录"),
            pnum,
        )

        # Clean white main container matching Tongji academic theme
        card_x, card_y, card_w, card_h = 0.52, 1.04, 12.29, 5.88
        self.add_rect(
            slide, card_x, card_y, card_w, card_h,
            fill="#FFFFFF", border=self.C["card_border"], border_pt=0.85,
        )
        # Subtle top navy rule
        self.add_rect(slide, card_x, card_y, card_w, 0.045, fill=self.C["primary_dark"])

        items: list[dict[str, Any]] = spec.get("items", [])
        active = spec.get("active_section", "all")
        is_all = (active == "all")

        # Vertical layout computed to fill card gracefully
        # Each group has 1 main row + len(children) sub rows
        weights = [1.0 + 0.56 * len(it.get("children", [])) for it in items]
        total_weight = sum(weights) + 0.35 * max(len(items) - 1, 0)
        usable_h = card_h - 0.86
        cur_y = card_y + 0.44
        unit_h = usable_h / max(total_weight, 1.0)

        for idx, it in enumerate(items):
            is_active = is_all or (idx == active)
            # Active: crisp bold black; inactive: muted light gray (matching reference deck)
            main_color = "#000000" if is_active else "#C2CAD6"
            sub_color = "#1F2937" if is_active else "#D0D7E2"
            bullet_main = "➢"
            bullet_sub = "▸"

            children: list[str] = it.get("children", [])
            block_h = unit_h * (1.0 + 0.56 * len(children))

            # Subtle left vertical accent bar ONLY when highlighting a single active section
            if (not is_all) and is_active:
                self.add_rect(
                    slide, card_x + 0.58, cur_y + 0.04, 0.075, block_h - 0.08,
                    fill=self.C["primary"],
                )
                self.add_rect(
                    slide, card_x + 0.655, cur_y + 0.04, card_w - 1.32, block_h - 0.08,
                    fill="#F5F8FC", border=None,
                )

            # Main chapter heading row
            row_h = min(unit_h * 0.92, 0.54)
            main_text = f"{bullet_main}  {it.get('title', '')}"
            tb = self.add_textbox(
                slide,
                card_x + 0.92,
                cur_y + 0.02,
                card_w - 2.60,
                row_h,
                main_text,
                pt=19.5,
                bold=is_active,
                color=main_color,
                valign=MSO_ANCHOR.MIDDLE,
                is_title=True,
                line_spacing=1.10,
            )

            # Optional right-side page/tag badge
            tag = it.get("tag", "")
            if tag:
                self.add_textbox(
                    slide,
                    card_x + card_w - 2.15,
                    cur_y + 0.04,
                    1.28,
                    row_h - 0.04,
                    tag,
                    pt=11.5,
                    bold=is_active,
                    color=self.C["primary"] if is_active else "#D0D7E2",
                    align=PP_ALIGN.RIGHT,
                    valign=MSO_ANCHOR.MIDDLE,
                )

            # Sub-items
            sub_y = cur_y + row_h + 0.04
            sub_h = min(unit_h * 0.52, 0.34)
            for child in children:
                self.add_textbox(
                    slide,
                    card_x + 1.56,
                    sub_y,
                    card_w - 2.60,
                    sub_h,
                    f"{bullet_sub}  {child}",
                    pt=13.5,
                    bold=is_active,
                    color=sub_color,
                    valign=MSO_ANCHOR.MIDDLE,
                    is_title=False,
                    line_spacing=1.12,
                )
                sub_y += unit_h * 0.56

            cur_y += block_h + unit_h * 0.35

        # Optional bottom hint strip
        hint = spec.get("hint", "")
        if hint:
            self.add_textbox(
                slide,
                card_x + 0.92,
                card_y + card_h - 0.42,
                card_w - 1.84,
                0.28,
                hint,
                pt=9.8,
                bold=False,
                color=self.C["text_muted"],
                align=PP_ALIGN.RIGHT,
                valign=MSO_ANCHOR.MIDDLE,
            )

    def render_P3_table_mech_fig(self, slide, spec: dict[str, Any], pnum: int) -> None:
        if not spec.get("left_fig_path"):
            super().render_P3_table_mech_fig(slide, spec, pnum)
            return

        self.add_chrome(slide, spec.get("section", ""), spec.get("title", ""), pnum)
        # Left 1/3 column: compact table + real-data chart + Agentic Workflow summary (blue-only)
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

        # Middle-left real-data visualization card
        lf_title = spec.get("left_fig_title", "")
        self.add_card(slide, 0.38, 3.52, 4.24, 1.94, title=lf_title)
        if lf_title:
            self.add_image_fit(slide, spec.get("left_fig_path"), 0.44, 3.88, 4.12, 1.52)
        else:
            self.add_image_fit(slide, spec.get("left_fig_path"), 0.44, 3.58, 4.12, 1.82)

        # Bottom-left text explanation card
        extra = spec.get("note_card", {})
        self.add_card(slide, 0.38, 5.58, 4.24, 1.44, title=extra.get("title", "Agentic Workflow 三阶段机制"))
        self.add_textbox(
            slide, 0.50, 5.96, 4.00, 0.98,
            extra.get("body", ""),
            pt=9.0, color=self.C["text_main"], line_spacing=1.22,
        )

        # Right 2/3 column (full height): hero non-blue warm Pipeline diagram
        self.add_card(slide, 4.82, 0.92, 8.133, 6.10, title=spec.get("fig_title", "Agentic Workflow：训练调参 → 验证选型 → 测试评估"))
        self.add_image_fit(slide, spec.get("fig_path"), 4.96, 1.34, 7.853, 5.56)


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
