"""Build review contact sheets, verify frozen hashes and check presentation XML."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile
from lxml import etree
from PIL import Image
import pymupdf

root=Path(__file__).resolve().parent
hashes=json.loads((root/"q3_experiments/results/verification.json").read_text())["sha256"]
for name in ["solution.py","run.py"]:
    path=root/"Wanxiang_PV_Student"/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name]

for folder,pattern,width,height in [("report","page_previews/page_*.png",530,750),
                                    ("slides","preview_slides/slide_*.png",820,462)]:
    base=root/folder
    paths=sorted(base.glob(pattern))
    if not paths:
        continue
    assert len(paths)==11
    for start in range(0,11,4):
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
            for i in range(1,12):
                for sub in ["slides/slide","notesSlides/notesSlide"]:
                    x=etree.fromstring(z.read(f"ppt/{sub}{i}.xml"))
                    runs=x.findall(".//{*}r")
                    assert runs
                    for run in runs:
                        font=run.find("{*}rPr")
                        assert font.find("{*}ea").get("typeface")=="Microsoft YaHei"
                        assert font.find("{*}latin") is not None
                        count+=1
            print("Font checks:",count)
        for path in base.glob("preview_slides/*.pdf"):
            with pymupdf.open(path) as pdf:
                fonts={f[3] for p in pdf for f in p.get_fonts()}
                print(fonts)
                assert not any("simsun" in f.lower() for f in fonts)
