"""Allowlist review materials. Never bundle environments or original student data."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
from docx import Document

root=Path(__file__).resolve().parent
target=root/"WORK-12_review.zip"
patterns=["README.md","team.json","*_codex.py","figures/*.*","report/build_report.py",
          "figures/ppt_diagrams/make_ppt_diagrams_codex.py",
          "figures/ppt_diagrams/make_ppt_diagrams_codex_v3.py",
          "figures/ppt_diagrams/fig_ppt_*_codex.png","figures/ppt_diagrams/fig_ppt_*_codex.pdf",
          "report/随机*.docx","report/随机*.pdf","report/page_previews/page_*.png",
          "slides/build_slides.py","slides/随机*.pptx","slides/preview_slides/slide_*.png",
          "slides/preview_slides/*.pdf","Wanxiang_PV_Student/*.py",
          "q3_boost/eda_physics_hmm.py","q3_boost/eda_summary.json",
          "q3_boost/v3_experiment.py","q3_boost/v3_summary*.json","q3_boost/v3_decision*.json",
          "q3_boost/v3_candidate_table.json","q3_boost/v3_gate_table.csv",
          "q3_boost/v3_table_*.csv","q3_boost/solution_v3_c6.py",
          "q3_boost/v3_stage2_lock.json","q3_boost/v3_stage2_result.json",
          "q3_v4_1/solution_v41_p3.py","q3_v4_1/v41_experiment.py",
          "q3_v4_1/v41_summary.json","q3_v4_1/v41_decision.json",
          "q3_v4_1/v41_stage2_lock.json","q3_v4_1/v41_stage2_result.json",
          "q3_v4_1/v41_*.csv",
          "q1_q2_pvod/*.py","q1_q2_pvod/README.md","q1_q2_pvod/cpu-wheels.txt",
          "q1_q2_pvod/logs/*.json","q1_q2_pvod/outputs/q[12]/*.*","q1_q2_pvod/tables/**/*.*",
          "q3_experiments/*.py","q3_experiments/README.md","q3_experiments/requirements.txt",
          "q3_experiments/results/*.*","q3_experiments/driver*.log"]
with ZipFile(target,"w",ZIP_DEFLATED) as archive:
    for path in sorted({f for p in patterns for f in root.glob(p) if f.is_file()}):
        archive.write(path,path.relative_to(root).as_posix())
    for name in ["report/omml_utils.py","slides/render_pptx_wps.py"]:
        archive.write(root/name,name)
    # Keep the university wordmark and original styles, not the previous student's cover.
    d=Document(root/"report/随机过程期末作业报告.docx")
    for el in list(d._element.body)[1:]:
        if not el.tag.endswith("}sectPr"):
            d._element.body.remove(el)
    used={v for el in d._element.body.iter() for v in el.attrib.values() if v.startswith("rId")}
    for k,r in list(d.part.rels.items()):
        if r.reltype.endswith("/image") and k not in used:
            d.part.drop_rel(k)
    stream=BytesIO()
    d.save(stream)
    archive.writestr("report/同济大学报告模板.docx",stream.getvalue())
with ZipFile(target) as archive:
    assert archive.testzip() is None
    assert len([n for n in archive.namelist() if "page_previews/" in n])==11
    assert len([n for n in archive.namelist() if "preview_slides/slide_" in n])==15
    assert len([n for n in archive.namelist() if "ppt_diagrams/" in n])==8
    assert not any(n.endswith("/train.csv") for n in archive.namelist())
    assert not any("stage2_public_sandbox/" in n for n in archive.namelist())
    assert not any(n.endswith(".zip") for n in archive.namelist())
    assert not any("_agy" in n or "__pycache__" in n for n in archive.namelist())
    print(target.name,len(archive.namelist()),target.stat().st_size)
    if "--check" in sys.argv:
        with TemporaryDirectory() as tmp:
            archive.extractall(tmp)
            work=Path(tmp)
            for args in [["figures/make_figures_codex.py"],["report/build_report.py","--docx-only"],
                         ["slides/build_slides.py"],["inspect_codex.py"]]:
                subprocess.run([sys.executable,"-X","utf8",*args],cwd=work,check=True)
            for src in [root/"report/随机过程期末作业报告.docx",root/"slides/随机过程期末汇报.pptx"]:
                with ZipFile(src) as ref, ZipFile(work/src.relative_to(root)) as rebuilt:
                    for part in ref.namelist():
                        if part=="word/document.xml" or part.startswith(("ppt/slides/slide","ppt/notesSlides/notesSlide")):
                            from lxml import etree
                            assert list(etree.fromstring(ref.read(part)).itertext())==list(
                                etree.fromstring(rebuilt.read(part)).itertext()),part
            print("Isolated rebuild: document, slides and notes text matched")
