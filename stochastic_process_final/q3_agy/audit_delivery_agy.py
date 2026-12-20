"""Final automated audit + clean review ZIP builder for pure-Antigravity A2 delivery.

Checks:
  1. Byte-for-byte SHA-256 of Wanxiang_PV_Student/solution.py == q3_agy/solution_agy.py,
     plus untouched run.py and train.csv.
  2. Report PDF (11 pages) & PPTX (15 pages, 420 s notes, 100% Microsoft YaHei <a:ea>,
     PDF embedded fonts strictly MicrosoftYaHei / MicrosoftYaHei-Bold).
  3. Zero stale legacy tokens (C6, P3, M1_L1, v4.1, q3_boost, q3_v4_1, 待填) in report
     PDF text, PPTX slide text, and PPTX speaker notes.
  4. Optional --zip builds clean WORK-12_review.zip (CRC verified; excludes train.csv,
     stage2_sandbox/, .zip, __pycache__, credentials).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree
import pymupdf

Q3 = Path(__file__).resolve().parent
ROOT = Q3.parent

EXPECTED = {
    "solution_agy": "8271801b92060ae6ea9983b0f77098abce8527a762e6c4b638776dadf4d6c1da",
    "run_py": "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d",
    "train_csv": "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a",
}

FORBIDDEN_TEXT_PAT = re.compile(r"\b(C6|P3|M1_L1|M4_static_prior|M4_hmm_filter|v4\.1|q3_boost|q3_v4_1|solution_v41_p3|solution_v3_c6|待填)\b")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_hashes():
    sol_agy = sha256(Q3 / "solution_agy.py")
    sol_pub = sha256(ROOT / "Wanxiang_PV_Student/solution.py")
    run_py = sha256(ROOT / "Wanxiang_PV_Student/run.py")
    train_csv = sha256(ROOT / "Wanxiang_PV_Student/train.csv")
    assert sol_agy == EXPECTED["solution_agy"], sol_agy
    assert sol_pub == sol_agy, (sol_pub, sol_agy)
    assert run_py == EXPECTED["run_py"], run_py
    assert train_csv == EXPECTED["train_csv"], train_csv
    return {
        "solution.py": sol_pub,
        "solution_agy.py": sol_agy,
        "run.py": run_py,
        "train.csv": train_csv,
    }


def check_report():
    docx_p = ROOT / "report/随机过程期末作业报告.docx"
    pdf_p = ROOT / "report/随机过程期末作业报告.pdf"
    with pymupdf.open(pdf_p) as doc:
        assert len(doc) == 11, f"Expected 11 pages, got {len(doc)}"
        hits = []
        for i, page in enumerate(doc, 1):
            txt = page.get_text()
            for m in FORBIDDEN_TEXT_PAT.finditer(txt):
                hits.append((i, m.group(0)))
        if hits:
            raise AssertionError(f"Forbidden legacy text in report PDF: {hits}")
    with ZipFile(docx_p) as z:
        omml_cnt = z.read("word/document.xml").count(b"<m:oMath>")
    assert omml_cnt >= 6, f"Expected >=6 OMML formulas, got {omml_cnt}"
    return {"pages": 11, "omml_formulas": omml_cnt, "docx_sha256": sha256(docx_p), "pdf_sha256": sha256(pdf_p), "legacy_hits": []}


def check_slides():
    pptx_p = ROOT / "slides/随机过程期末汇报.pptx"
    pdf_p = ROOT / "slides/preview_slides/随机过程期末汇报.pdf"
    times = [15, 25, 35, 35, 30, 30, 25, 30, 40, 40, 35, 35, 25, 20, 0]
    run_cnt = 0
    hits = []
    with ZipFile(pptx_p) as z:
        sld_ids = etree.fromstring(z.read("ppt/presentation.xml")).find("{*}sldIdLst")
        assert len(sld_ids) == 15
        for i, sec in enumerate(times, 1):
            for sub in ("slides/slide", "notesSlides/notesSlide"):
                xml = etree.fromstring(z.read(f"ppt/{sub}{i}.xml"))
                txt = "".join(xml.itertext())
                for m in FORBIDDEN_TEXT_PAT.finditer(txt):
                    hits.append((f"{sub}{i}", m.group(0)))
                if sub.startswith("notes"):
                    expected_t = f"建议 {sec} 秒。" if sec else "答辩备用，不计时。"
                    assert expected_t in txt, f"Timing marker missing on note {i}"
                elif i > 1:
                    assert f"{i:02d} / 15" in txt, f"Page number missing on slide {i}"
                runs = xml.findall(".//{*}r")
                assert runs, f"No runs in {sub}{i}"
                for r in runs:
                    rpr = r.find("{*}rPr")
                    assert rpr is not None, f"Missing rPr in {sub}{i}"
                    ea = rpr.find("{*}ea")
                    assert ea is not None and ea.get("typeface") == "Microsoft YaHei", f"Bad a:ea in {sub}{i}"
                    run_cnt += 1
    if hits:
        raise AssertionError(f"Forbidden legacy text in PPTX: {hits}")
    with pymupdf.open(pdf_p) as doc:
        assert len(doc) == 15
        fonts = sorted({f[3].split("+")[-1] for p in doc for f in p.get_fonts()})
    assert set(fonts) == {"MicrosoftYaHei", "MicrosoftYaHei-Bold"}, f"Unexpected fonts: {fonts}"
    return {
        "slides": 15,
        "notes_seconds": sum(times),
        "font_runs_checked": run_cnt,
        "pdf_fonts": fonts,
        "pptx_sha256": sha256(pptx_p),
        "legacy_hits": [],
    }


def build_zip():
    target = ROOT / "WORK-12_review.zip"
    patterns = [
        "README.md",
        "team.json",
        "Wanxiang_PV_Student/*.py",
        "q1_q2_pvod/*.py",
        "q1_q2_pvod/README.md",
        "q1_q2_pvod/cpu-wheels.txt",
        "q1_q2_pvod/logs/*.json",
        "q1_q2_pvod/outputs/q[12]/*.*",
        "q1_q2_pvod/tables/**/*.*",
        "q3_agy/*.py",
        "q3_agy/*.json",
        "q3_agy/*.csv",
        "figures/fig1_q1_window.*",
        "figures/fig2_q2_scenarios_and_case*",
        "figures/fig3_q3_ablation_ladder.*",
        "figures/fig4_q3_diagnostics_and_case.*",
        "figures/ppt_diagrams/fig_ppt_q12_pipeline_codex.*",
        "figures/ppt_diagrams/fig_ppt_task_io_agy_final.*",
        "figures/ppt_diagrams/fig_ppt_q3_pipeline_agy_final.*",
        "report/build_report.py",
        "report/omml_utils.py",
        "report/同济大学报告模板.docx",
        "report/随机过程期末作业报告.docx",
        "report/随机过程期末作业报告.pdf",
        "report/page_previews/page_*.png",
        "slides/build_slides.py",
        "slides/render_pptx_wps.py",
        "slides/随机过程期末汇报.pptx",
        "slides/preview_slides/slide_*.png",
        "slides/preview_slides/随机过程期末汇报.pdf",
    ]
    files = sorted({f for pat in patterns for f in ROOT.glob(pat) if f.is_file()})
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        for f in files:
            rel = f.relative_to(ROOT).as_posix()
            if rel.endswith("/train.csv") or "stage2_sandbox/" in rel or "__pycache__" in rel or rel.endswith(".zip"):
                continue
            z.write(f, rel)
    with ZipFile(target) as z:
        assert z.testzip() is None, "ZIP CRC check failed!"
        names = z.namelist()
        assert not any(n.endswith("/train.csv") for n in names), "train.csv leaked!"
        assert not any("stage2_sandbox" in n for n in names), "stage2_sandbox leaked!"
        assert not any(n.endswith(".zip") for n in names), "nested zip leaked!"
        assert not any("__pycache__" in n for n in names), "__pycache__ leaked!"
        assert len([n for n in names if "page_previews/page_" in n]) == 11
        assert len([n for n in names if "preview_slides/slide_" in n]) == 15
    return {"zip_path": target.name, "files": len(names), "size_bytes": int(target.stat().st_size), "sha256": sha256(target)}


def main():
    out = {
        "hashes": check_hashes(),
        "report": check_report(),
        "slides": check_slides(),
    }
    if "--zip" in sys.argv:
        out["review_zip"] = build_zip()
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
