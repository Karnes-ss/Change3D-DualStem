"""Cross low-resolution acquisition date with input order on the validation split."""
import argparse
import json
from pathlib import Path

from evaluate_resolution import BATCH, scenes_and_examples
from train_resolution import (RUN, SEEDS, atomic_json, check_gpu, load_model, lower_resolution,
                              read_label, rgb, run_lock, settings, setup, sha, verify_or_write)
import numpy as np
import torch


DEST = RUN / "order_diagnostic"
ARMS = ("clean_only", "augmentation")
FORWARD = {"clean_forward": "clean", "early_first": "low_t1", "late_second": "low_t2"}
REVERSE = ("clean_reverse", "early_second", "late_first")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def confusion(probability, truth):
    predicted = (probability[:, 0] > .5).cpu().numpy()
    codes = 2 * truth + predicted
    return np.stack([np.bincount(tile.ravel(), minlength=4) for tile in codes])


def evaluate_scene(model, data, names, archived, check_native):
    truth = np.stack([read_label(data / "label" / n) for n in names])
    positive = truth.sum(axis=(1, 2))
    reference = np.asarray(archived["counts"]["clean"], dtype=np.int64)
    assert archived["tiles"] == names and np.array_equal(positive, reference[:, 2:].sum(axis=1))
    result = {view: [] for view in REVERSE}
    for start in range(0, len(names), BATCH):
        group = names[start:start+BATCH]
        a, b = (torch.cat([rgb(data / folder / n, "cuda") for n in group]) for folder in ("t1", "t2"))
        low_a, low_b = lower_resolution(a, 2), lower_resolution(b, 2)
        labels = truth[start:start+len(group)]
        if check_native and start == 0:
            for key, x, y in (("clean",a,b), ("low_t1",low_a,b), ("low_t2",a,low_b)):
                counts = confusion(model.update_bcd(x, y), labels)
                assert np.array_equal(counts, archived["counts"][key][:len(group)]), key
        versions = ((b, a), (b, low_a), (low_b, a))
        for key, (first, second) in zip(REVERSE, versions):
            counts = confusion(model.update_bcd(first, second), labels)
            result[key].extend(counts.tolist())
    for view in result:
        m = np.asarray(result[view])
        assert (m.sum(axis=1) == 256**2).all() and np.array_equal(m[:, 2:].sum(axis=1), positive)
    return {"tiles": names, "counts": result}


def run_model(cfg, data, layout, trained, checkpoint, out, seed, arm):
    out.mkdir(parents=True, exist_ok=True)
    digest = sha(checkpoint)
    reference = read(trained / "val" / "protocol.json")
    assert digest == reference["checkpoint_sha256"]
    assert reference["split"] == "val" and reference["batch"] == BATCH and reference["threshold"] == .5
    verify_or_write(out / "protocol.json", dict(checkpoint_sha256=digest, arm=arm, seed=seed,
                    split="val", scenes=64, tiles=1024, precision="FP32", batch=BATCH, threshold=.5,
                    degradation="area reduction by 2 then bilinear resize on the chosen physical date before reversing",
                    reused=FORWARD, new=list(REVERSE), counts_order=["tn","fp","fn","tp"]))
    model = None
    with torch.inference_mode():
        for sid, names in layout.items():
            dest = out / f"scene_{sid:03d}.json"
            if dest.is_file():
                continue
            check_gpu()
            if model is None:
                model = load_model(cfg, checkpoint).cuda().eval()
            normal = read(trained / "val" / dest.name)
            atomic_json(dest, evaluate_scene(model, data, names, normal, sid == 1))
            if sid % 16 == 0:
                print(f"{seed} {arm}: {sid}/64", flush=True)
    assert len(list(out.glob("scene_*.json"))) == 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-reference', action='store_true',
                        help='evaluate the 1,000-step checkpoint trained with the upstream image transforms')
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    check_gpu(before=True)
    setup()
    cfg = settings()
    data = Path(cfg["dataset"]) / "val"
    layout, _ = scenes_and_examples(data, "val")
    protocol = dict(
        question="Does the deficit follow the physical date of the degraded image or the model input position?",
        runs="two frozen clean-only and two frozen resolution-augmented students; no retraining",
        design="same pair, truth, weights and resolution operation in both orders; reverse clean control",
        endpoints=["changed-pixel F1", "changed-pixel recall", "precision", "IoU"],
        date_contrast="mean early-minus-late with the same input position, averaged over both positions",
        position_contrast="mean low-first minus low-second on the same physical date, averaged over dates",
        uncertainty="paired original scenes, 10000 equal-probability bootstrap draws, both seeds kept paired",
        direction_labels="binary changed/unchanged only")
    with run_lock(DEST):
        if args.initial_reference:
            checkpoint = Path(cfg['checkpoint'])
            initial = read(checkpoint.parent / 'config.json')
            assert sha(checkpoint) == cfg['checkpoint_sha256'] and initial['steps'] == 1000
            reference_dir = DEST / 'initial'
            reference_dir.mkdir(exist_ok=True)
            verify_or_write(reference_dir / 'design.json', dict(split='val', seed=initial['seed'],
                            purpose='follow-up using the earlier checkpoint whose training called the upstream BCDTransforms',
                            comparison='six conditions on the same frozen weights and same validation images',
                            caveat='single 1,000-step local pilot, different training budget from continuation arms'))
            run_model(cfg, data, layout, RUN / 'initial', checkpoint, reference_dir, initial['seed'], 'initial')
            return
        verify_or_write(DEST / "design.json", protocol)
        for arm in ARMS:
            for seed in SEEDS:
                trained = RUN / str(seed) / arm
                checkpoint = trained / 'final.pth'
                assert sha(checkpoint) == read(trained / 'complete.json')['sha256']
                run_model(cfg, data, layout, trained, checkpoint, DEST / str(seed) / arm, seed, arm)
                torch.cuda.empty_cache()
    print("All validation-only reverse-order evaluations complete.", flush=True)


if __name__ == "__main__":
    main()
