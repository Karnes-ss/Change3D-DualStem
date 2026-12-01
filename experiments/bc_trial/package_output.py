"""Cross-check the three matched trials and archive the executed comparison."""
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from evaluate import CONFUSION, EXAMPLES, FULL, HERE, MARGIN, RUN, mask_path, sha256

ROOT = HERE.parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tile_key(row):
    return (row["scene"], row["tile"], row["changed"], row["dx"], row["dy"],
            row["shift"], int(row["fn"]) + int(row["tp"]))


def main():
    schedule = load(RUN / "schedule.json")
    train = load(RUN / "training_protocol.json")
    digest = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()
    assert digest == train["schedule_sha256"] and len(schedule) == train["steps"] == 1000
    assert all(row["tile"].startswith("train_") for row in schedule)
    keys = {tile_key(row) for row in read_table(FULL / "counts.csv")}
    assert len(keys) == 2048
    scored = {}
    model_hashes = set()
    first = load(RUN / "B" / "first_step.json")
    manifests = []
    files = [HERE / name for name in ("train_pair.py", "train_output.py", "evaluate.py", "report.py",
                                       "report_output.py", "launch.ps1", "package_output.py")]
    files.extend(FULL / name for name in ("protocol.json", "counts.csv"))
    files.extend(RUN / name for name in ("training_protocol.json", "schedule.json", "resource.log",
                                         "resource-D.log", "pair_check.json", "output_comparison.json"))
    for arm in ("B", "C", "D"):
        directory = RUN / arm
        history = load(directory / "history.json")
        assert len(history) == len(schedule)
        for step, (actual, planned) in enumerate(zip(history, schedule), start=1):
            assert actual["step"] == step and all(actual[k] == v for k, v in planned.items())
            assert math.isfinite(actual["total"])
        for field in ("clean_supervised", "shifted_supervised", "supervised_gradient_norm"):
            assert math.isclose(history[0][field], first[field], rel_tol=5e-5, abs_tol=2e-6)
        meta = load(directory / "eval_protocol.json")
        assert meta["arm"] == arm and meta["origin_sha256"] == train["checkpoint_sha256"]
        assert meta["split"] == "val" and meta["weight_sha256"] == sha256(directory / "final.pth")
        model_hashes.add(meta["weight_sha256"])
        manifests.append({k: v for k, v in meta.items() if k not in ("arm", "weight_sha256")})
        rows = read_table(directory / "validation.csv")
        assert len(rows) == len(keys) and {tile_key(row) for row in rows} == keys
        scored[arm] = {}
        for shift in ("0", "4"):
            selected = [row for row in rows if row["shift"] == shift]
            assert len(selected) == 1024 and len({row["scene"] for row in selected}) == 64
            tn, fp, fn, tp = (sum(int(row[c]) for row in selected) for c in CONFUSION)
            assert tn + fp + fn + tp == 1024 * (256 - 2 * MARGIN) ** 2
            scored[arm][shift] = {"f1_percent": 200 * tp / (2 * tp + fp + fn),
                                  "iou_percent": 100 * tp / (tp + fp + fn)}
        files.extend(directory / name for name in ("final.pth", "first_step.json", "complete.json",
                                                  "history.json", "eval_protocol.json", "validation.csv"))
        files.extend(mask_path(directory, tile, shift) for tile in EXAMPLES for shift in (0, 4))
    assert manifests[0] == manifests[1] == manifests[2] and len(model_hashes) == 3
    files.extend(p for p in sorted((RUN / "D").glob("*.json")) if p not in files)
    report = ROOT / "outputs" / "Change3D-输出与感知帧指导对照.html"
    files.append(report)
    dest = ROOT / "outputs" / "Change3D-三组对照-代码权重与逐图结果.zip"
    temp = dest.with_suffix(".pending.zip")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=2) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("recheck.json", json.dumps(scored, indent=2))
        archive.writestr("使用说明.txt", """Change3D 在 LEVIR-CD 上的 B、C、D 对照

解压后可离线打开 outputs 中的 HTML 查看结果。run 目录下各组的 validation.csv 记录每个图块在两种设置下的像素计数，recheck.json 从这些计数独立重算 F1 和 IoU。output_comparison.json 保存配对统计。各组 final.pth 是最后一步的权重。D/calibration.json 记录如何用训练图设定额外损失的系数。

如需重新训练，请在新目录中保留源脚本、work/full_shift/protocol.json 和 counts.csv，安装 Change3D 原项目环境，并将 protocol.json 中模型库、数据、主干权重及共同起始权重的路径指向本地文件。原始数据、起始模型、主干及原作者代码需要单独准备。保留随包提供的 run 目录用于核对结果。

在 Windows 项目根目录，用同一个 Python 环境分别运行两次调度脚本。第一次生成 B、C 的训练清单、权重和验证结果；第二次读取同一清单并训练、验证 D。所有训练都在本地执行。
& ./work/bc_trial/launch.ps1 -Python '你的Python完整路径'
& ./work/bc_trial/launch.ps1 -Python '你的Python完整路径' -OutputArm
""")
    with ZipFile(temp) as archive:
        assert archive.testzip() is None
    temp.replace(dest)
    print(json.dumps(scored, indent=2))


if __name__ == "__main__":
    main()
