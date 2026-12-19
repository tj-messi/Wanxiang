"""Render a .pptx presentation to per-slide PNGs via WPS (KWPP.Application) + PyMuPDF.

Safety guarantee:
- Checks GetActiveObject("KWPP.Application") before creating a new COM instance.
- If WPS was already running, reuses the running instance, closes ONLY the temporary
  presentation opened by this script, and NEVER calls app.Quit().
- If this script launched a fresh WPS instance, quits it ONLY when Presentations.Count == 0.
- Automatically falls back to Microsoft PowerPoint (PowerPoint.Application) if WPS fails.

Usage:
    python render_pptx_wps.py <input.pptx> [--outdir <dir>] [--dpi 150] [--engine auto|wps|powerpoint] [--keep-pdf]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

PP_SAVE_AS_PDF = 32


def _export_pdf_com(pptx_abs: str, pdf_abs: str, prog_id: str) -> tuple[str, float]:
    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()
    app = None
    pres = None
    launched_new = False
    t0 = time.time()
    try:
        try:
            app = win32com.client.GetActiveObject(prog_id)
            launched_new = False
        except Exception:
            app = win32com.client.DispatchEx(prog_id)
            launched_new = True

        # Open(FileName, ReadOnly=True, Untitled=False, WithWindow=False)
        pres = app.Presentations.Open(pptx_abs, True, False, False)
        pres.SaveAs(pdf_abs, PP_SAVE_AS_PDF)
        elapsed = time.time() - t0
        if not os.path.exists(pdf_abs) or os.path.getsize(pdf_abs) == 0:
            raise RuntimeError(f"{prog_id} produced an empty PDF")
        return prog_id, elapsed
    finally:
        if pres is not None:
            try:
                pres.Close()
            except Exception:
                pass
        if app is not None and launched_new:
            try:
                if app.Presentations.Count == 0:
                    app.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()


def export_pdf(pptx_abs: str, pdf_abs: str, engine: str = "auto") -> tuple[str, float]:
    order = {
        "auto": ["KWPP.Application", "PowerPoint.Application"],
        "wps": ["KWPP.Application"],
        "powerpoint": ["PowerPoint.Application"],
    }[engine]

    errors = []
    for prog_id in order:
        try:
            return _export_pdf_com(pptx_abs, pdf_abs, prog_id)
        except Exception as exc:
            errors.append(f"{prog_id}: {exc}")
    raise RuntimeError("Failed to export PPTX to PDF via COM:\n  " + "\n  ".join(errors))


def render_pdf_to_pngs(pdf_abs: str, outdir: Path, dpi: int = 150) -> list[dict]:
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # type: ignore

    outdir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_abs)
    slides = []
    try:
        total = len(doc)
        pad = max(2, len(str(total)))
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            out_png = outdir / f"slide_{idx:0{pad}d}.png"
            pix.save(str(out_png))
            slides.append({
                "slide": idx,
                "path": str(out_png),
                "width": pix.width,
                "height": pix.height,
                "bytes": out_png.stat().st_size,
            })
    finally:
        doc.close()
    return slides


def main() -> int:
    parser = argparse.ArgumentParser(description="Render PPTX slides to PNG using WPS/PowerPoint COM + PyMuPDF.")
    parser.add_argument("pptx", help="Path to the input .pptx file")
    parser.add_argument("--outdir", default=None, help="Output directory for slide PNGs (default: <pptx_dir>/preview_slides)")
    parser.add_argument("--dpi", type=int, default=150, help="PNG render DPI (default: 150)")
    parser.add_argument("--engine", choices=["auto", "wps", "powerpoint"], default="auto", help="COM engine order")
    parser.add_argument("--keep-pdf", action="store_true", help="Keep intermediate PDF in outdir")
    args = parser.parse_args()

    pptx_path = Path(args.pptx).resolve()
    if not pptx_path.is_file():
        print(f"ERROR: PPTX file not found: {pptx_path}", file=sys.stderr)
        return 2

    outdir = Path(args.outdir).resolve() if args.outdir else (pptx_path.parent / "preview_slides")
    outdir.mkdir(parents=True, exist_ok=True)

    if args.keep_pdf:
        pdf_path = outdir / f"{pptx_path.stem}.pdf"
        cleanup_pdf = False
    else:
        fd, tmp_name = tempfile.mkstemp(prefix="pptx_wps_", suffix=".pdf")
        os.close(fd)
        pdf_path = Path(tmp_name)
        cleanup_pdf = True

    try:
        used_engine, export_s = export_pdf(str(pptx_path), str(pdf_path), engine=args.engine)
        slides = render_pdf_to_pngs(str(pdf_path), outdir, dpi=args.dpi)
        result = {
            "ok": True,
            "pptx": str(pptx_path),
            "engine": used_engine,
            "export_seconds": round(export_s, 2),
            "dpi": args.dpi,
            "slide_count": len(slides),
            "outdir": str(outdir),
            "pdf": str(pdf_path) if args.keep_pdf else None,
            "slides": slides,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        if cleanup_pdf and pdf_path.exists():
            try:
                pdf_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
