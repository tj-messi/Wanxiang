"""Build review contact sheets, verify frozen hashes and check presentation XML."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile
from lxml import etree
from PIL import Image
import pymupdf

root=Path(__file__).resolve().parent
expected_hashes = {
    "solution.py": "0c67a703436cd5b358362c9a6e05fa248c2abf4113320f335b904e12e8ba1b71",
    "run.py": "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d",
    "train.csv": "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a",
}
for name, expected in expected_hashes.items():
    path = root/"Wanxiang_PV_Student"/name
    if path.exists():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    elif name != "train.csv":
        raise FileNotFoundError(path)
assert hashlib.sha256(
    (root/"q3_v4_1/solution_v41_p3.py").read_bytes()
).hexdigest() == expected_hashes["solution.py"]
stage2 = json.loads((root/"q3_v4_1/v41_stage2_result.json").read_text(encoding="utf-8"))
assert stage2.get("accepted") is True
assert stage2.get("sandbox", {}).get("run_py_sha256") in {None, expected_hashes["run.py"]}

for folder,pattern,width,height in [("report","page_previews/page_*.png",530,750),
                                    ("slides","preview_slides/slide_*.png",820,462)]:
    base=root/folder
    paths=sorted(base.glob(pattern))
    if not paths:
        continue
    pages=11 if folder=="report" else 15
    assert [p.stem[-2:] for p in paths]==[f"{i:02}" for i in range(1,pages+1)]
    for start in range(0,pages,4):
        sheet=Image.new("RGB",(width*2+18,height*2+18),"#c2c9cf")
        for i,path in enumerate(paths[start:start+4]):
            with Image.open(path) as pic:
                pic.thumbnail((width,height),Image.Resampling.LANCZOS)
                sheet.paste(pic,(6+(i%2)*(width+6),6+(i//2)*(height+6)))
        sheet.save(base/f"check_{start+1:02d}_codex.jpg",quality=94)
    if folder=="report":
        with pymupdf.open(next(base.glob("随机*.pdf"))) as pdf:
            assert len(pdf)==11
            for n,p in enumerate(pdf,1):
                lines=[b for b in p.get_text("blocks") if b[1]>55 and b[1]<792]
                print(n,round(max(b[3] for b in lines)),len(p.get_text()))
        with ZipFile(next(base.glob("随机*.docx"))) as z:
            print("OMML",z.read("word/document.xml").count(b"<m:oMath>"))
    else:
        with ZipFile(next(base.glob("随机*.pptx"))) as z:
            count=0
            times=[15,25,35,35,30,30,25,30,40,40,35,35,25,20,0]
            assert len(etree.fromstring(z.read("ppt/presentation.xml")).find("{*}sldIdLst"))==pages
            for i,seconds in enumerate(times,1):
                for sub in ["slides/slide","notesSlides/notesSlide"]:
                    x=etree.fromstring(z.read(f"ppt/{sub}{i}.xml"))
                    text="".join(x.itertext())
                    assert "待填" not in text
                    if sub.startswith("notes"):
                        assert (f"建议 {seconds} 秒。" if seconds else "答辩备用，不计时。") in text
                    elif i>1:
                        assert f"{i:02} / {pages}" in text
                    runs=x.findall(".//{*}r")
                    assert runs
                    for run in runs:
                        font=run.find("{*}rPr")
                        assert font.find("{*}ea").get("typeface")=="Microsoft YaHei"
                        assert font.find("{*}latin") is not None
                        count+=1
            assert sum(times)==420
            print("Font checks:",count,"seconds:",sum(times))
        for path in base.glob("preview_slides/*.pdf"):
            with pymupdf.open(path) as pdf:
                assert len(pdf)==pages
                fonts={f[3] for p in pdf for f in p.get_fonts()}
                print(fonts)
                assert {f.split("+")[-1] for f in fonts}=={"MicrosoftYaHei","MicrosoftYaHei-Bold"}
