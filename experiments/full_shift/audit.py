"""Cross-check all prior tile predictions and package the data needed to repeat the evaluation."""
import csv
import json
import zipfile
from pathlib import Path
from collections import Counter

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
PRIOR=HERE.parent/"shift_probe"/"run"
KEYS=("tn","fp","fn","tp")


def load(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))


def main():
    rows=load(HERE/"counts.csv")
    by={(r["tile"],r["shift"]):r for r in rows}
    assert len(by)==len(rows)==2048
    by_direction=Counter((r["scene"],r["dx"],r["dy"]) for r in rows if r["shift"]=="4")
    assert len(by_direction)==64*4 and set(by_direction.values())=={4}
    repeated=[]
    for file in ("positive.csv","tiles.csv"):
        for r in load(PRIOR/file):
            if r["shift"] not in ("0","4") or r.get("mode","real")!="real":
                continue
            cur=by[r["tile"],r["shift"]]
            assert cur["pilot"]=="1" and (cur["dx"],cur["dy"])==(r["dx_unit"],r["dy_unit"])
            compare=("fp",) if file=="tiles.csv" else KEYS
            repeated.append(max(abs(int(cur[k])-int(r[k])) for k in compare))
    assert len(repeated)==294
    clean=[r for r in rows if r["shift"]=="0"]
    full=[sum(int(r[k+"_full"]) for r in clean) for k in KEYS]
    ref=[63600374,692222,582694,2233574]
    audit=dict(compared_pilot_rows=len(repeated),matching_pilot_rows=sum(d==0 for d in repeated),
               max_pilot_count_difference=max(repeated),raw_clean_full_cm=full,historical_full_cm=ref,
               difference=[a-b for a,b in zip(full,ref)],confusion_order=KEYS,
               changed_only_in_excluded_border=sum(r["changed"]=="1" and int(r["tp"])+int(r["fn"])==0 for r in clean))
    (HERE/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    dest=BASE/"outputs"/"Change3D-全验证集错位实验-复核材料.zip"
    sources=[HERE/n for n in ("README.txt","evaluate.py","report.py","examples.py","audit.py","counts.csv","summary.json","protocol.json","audit.json")]
    sources += [PRIOR/n for n in ("protocol.json","positive.csv","tiles.csv")]
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as pack:
        for p in sources:
            pack.write(p,p.relative_to(BASE).as_posix())
    with zipfile.ZipFile(dest) as pack:
        assert pack.testzip() is None
    print(json.dumps(audit))

if __name__=="__main__":
    main()
