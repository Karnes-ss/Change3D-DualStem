"""Audit the actual paired run and create the offline reproduction bundle."""
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE/"run"

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

def main():
    schedule=load(RUN/"schedule.json")
    protocol=load(RUN/"training_protocol.json")
    assert len(schedule)==len({r["tile"] for r in schedule})==protocol["steps"]==1000
    assert all(r["tile"].startswith("train_") and 1<=abs(r["dx"])+abs(r["dy"])<=4 and r["dx"]*r["dy"]==0 for r in schedule)
    assert load(RUN/"pair_check.json")["first_step_inputs_and_initial_losses_match"]
    files=[HERE/f for f in ("README.txt","train_pair.py","evaluate.py","report.py","launch.ps1","package.py")]
    files.extend(HERE.parent/"full_shift"/f for f in ("protocol.json","counts.csv"))
    files.extend(RUN/f for f in ("training_protocol.json","schedule.json","pair_check.json","resource.log","summary.json"))
    computed={}
    for arm in ("B","C"):
        directory=RUN/arm
        h=load(directory/"history.json")
        assert len(h)==len(schedule)
        assert all(r["step"]==i and all(r[k]==rec[k] for k in ("tile","dx","dy")) for i,(r,rec) in enumerate(zip(h,schedule),1))
        meta=load(directory/"eval_protocol.json")
        assert meta["split"]=="val" and meta["weight_sha256"]==digest(directory/"final.pth")
        assert meta["origin_sha256"]==protocol["checkpoint_sha256"]
        with (directory/"validation.csv").open(encoding="utf8") as fh:
            val=list(csv.DictReader(fh))
        assert len(val)==2048 and len({(r["tile"],r["shift"]) for r in val})==2048
        assert {r["tile"] for r in val if r["shift"]=="0"}=={r["tile"] for r in val if r["shift"]=="4"}
        scores={}
        for k in ("0","4"):
            rows=[r for r in val if r["shift"]==k]
            assert len(rows)==1024 and len({r["scene"] for r in rows})==64
            tn,fp,fn,tp=(sum(int(r[col]) for r in rows) for col in ("tn","fp","fn","tp"))
            assert tn+fp+fn+tp==1024*224**2
            scores[k]=dict(f1=200*tp/(2*tp+fp+fn),iou=100*tp/(tp+fp+fn))
        computed[arm]=scores
        files.extend(directory/f for f in ("final.pth","first_step.json","complete.json","history.json","eval_protocol.json","validation.csv"))
        files.extend(sorted((directory/"examples").glob("*.png")))
    assert digest(RUN/"B/final.pth")!=digest(RUN/"C/final.pth")
    audit=RUN/"recheck.json"
    audit.write_text(json.dumps(computed,indent=2),encoding="utf8")
    files.append(audit)
    dest=ROOT/"outputs"/"Change3D-感知帧短训-代码权重与逐图结果.zip"
    with ZipFile(dest,"w",ZIP_DEFLATED,compresslevel=2) as z:
        for path in files:
            z.write(path,path.relative_to(ROOT).as_posix())
    with ZipFile(dest) as z:
        assert z.testzip() is None
    print(json.dumps(computed))

if __name__=="__main__":
    main()
