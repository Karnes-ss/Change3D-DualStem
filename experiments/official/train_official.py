"""Change3D on LEVIR-CD with the official training schedule and one-sided degraded inputs.

Schedule follows scripts/train_BCD.py: batch 16, 80,000 steps, Adam (0.9, 0.99, wd 1e-4), lr 2e-4,
poly decay (0.9) with a 200-step warm-up, official augmentations. Differences from the official
script (see PLAN.md 3.4):
- every random choice of a training sample (epoch order, crop, flips, date exchange, degradation
  plan and parameters) is drawn from generators keyed by (seed, global sample index), so all arms
  with the same seed see identical tiles, augmentations and degraded dates, independent of the
  number of loader workers;
- the date exchange is drawn by this script (same 50% rule as BCDTransforms.random_exchange) so the
  later-captured image can be identified for diverse_new;
- the reported model is the step-80,000 weights; the best validation step is only logged.

Arms:
- original: clean pairs.
- mixed: half of the pairs get one date area-downsampled 2x or 4x.
- wide: same pairs and dates as mixed; area downsampling by a factor drawn from U(1.5, 6).
- diverse: same pairs and dates; random blur/resize/noise/JPEG chain (degradations.CHAIN).
- diverse_new: as diverse, but a planned earlier-date degradation moves to the later date with
  probability 0.5, so the later image takes 75% of the degraded dates.
- distill: diverse inputs plus HiCD correlation distillation (self L_s1/L_s2, cross L_c and
  change-feature CFD; no global term) from a frozen teacher trained with arm=original.
- new_distill: A and B together, diverse_new inputs plus the distill loss (2x2 design with diverse,
  diverse_new and distill).
- hicd_ft, hicd_ft_distill: supplementary fine-tuning pair (PLAN.md 3.5, added 2026-12-09). Both start from
  --init (diverse step 80,000); half of the pairs get the later image degraded by HiCD Eq. 1 at 8x, the rest
  stay clean. hicd_ft_distill adds the distill loss; nothing else differs.
- diverse_ft, recall_ft, dir_ft: loss study (PLAN.md 3.5, added 2026-12-10). All three fine-tune --init (diverse
  step 80,000 of the same seed) on diverse inputs; only the Dice term changes. diverse_ft keeps BCE + Dice;
  recall_ft weights missed changes more on every degraded pair; dir_ft weights missed changes more when the later
  image is degraded and false alarms more when the earlier image is degraded (see direction_tversky_loss).
Test data is never read.
"""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "scripts", ROOT / "experiments" / "long_run"):
    sys.path.insert(0, str(path))
import cv2
from einops import repeat
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from data.transforms import BCDTransforms
from degradations import CHAIN, lower_resolution, random_chain, resize
from evaluate import hicd_one
from model.trainer import Trainer
from model.utils import BCEDiceLoss
from reproduce_bcd import sorted_dataset, write_json
from train_long import CONDITIONS, VIEWS, evaluate_views

ARMS = ("original", "mixed", "wide", "diverse", "diverse_new", "distill", "new_distill", "hicd_ft", "hicd_ft_distill",
        "diverse_ft", "recall_ft", "dir_ft", "rs_ft", "rs_dir_ft", "full_ft", "photo_ft", "dual_ft", "dual")
CHAIN_ARMS = ("diverse", "diverse_new", "distill", "new_distill", "diverse_ft", "recall_ft", "dir_ft", "rs_ft",
              "rs_dir_ft")
LATER_ARMS = ("diverse_new", "new_distill")  # A: the later image takes 75% of the degraded dates
DISTILL_ARMS = ("distill", "new_distill", "hicd_ft_distill")  # B: correlation distillation from the original teacher
HICD_ARMS = ("hicd_ft", "hicd_ft_distill")  # fine-tuned from --init with the later image degraded by HiCD Eq. 1, 8x
# Loss study, fine-tuned from --init on diverse inputs. Weights (missed change, false alarm) of the Tversky term for
# pairs with the (later, earlier) image degraded; clean pairs keep (0.5, 0.5), where the term equals Dice.
TVERSKY = {"diverse_ft": ((.5, .5), (.5, .5)), "recall_ft": ((.7, .3), (.7, .3)), "dir_ft": ((.7, .3), (.3, .7)),
           "rs_ft": ((.5, .5), (.5, .5)), "rs_dir_ft": ((.7, .3), (.3, .7)), "full_ft": ((.7, .3), (.3, .7)),
           "photo_ft": ((.5, .5), (.5, .5)), "dual_ft": ((.5, .5), (.5, .5))}
INIT_ARMS = HICD_ARMS + tuple(TVERSKY)  # need --init
# Radiometric standardisation (PLAN.md 3.5, four-cell study): each input image is rescaled per channel to the
# average tile mean and standard deviation of the training split, so a global gain or offset of either date does not
# reach the network. Applied inside update_bcd, hence in training, validation and evaluation alike.
RS_ARMS = ("rs_ft", "rs_dir_ft")
# Per-channel (mean, std) in the [-1, 1] input range: average over both dates of 512 training tiles
# (sorted_dataset subset, evaluation transform)
RS_TARGET = ((-0.2013, -0.2130, -0.3288), (0.3053, 0.2924, 0.2729))
# Full method (PLAN.md 3.5): the degraded date gets the diverse chain (p = 0.5), HiCD Eq. 1 at a random scale
# (p = 0.25) or neither, then with p = 0.5 (always after neither) a global change u -> g_c (c u + b) on [0, 1].
# Gamma curves and spatially varying changes are left out so that they stay unseen in evaluation.
FULL_ARMS = ("full_ft",)
# Fair brightness check (PLAN.md 3.5): diverse inputs, then with p = 0.5 the same global change as FULL
PHOTO_ARMS = ("photo_ft",)
# Dual-path input stem (PLAN.md 3.5): the first convolution also sees a radiometrically standardised copy of every
# frame, its standard deviation floored so that flat tiles are not amplified. The extra input channels start at zero,
# so the model starts exactly as the checkpoint it is built from. Same inputs and loss as diverse_ft. dual trains the
# same stem from the pretrained X3D with the full diverse schedule (80,000 steps, lr 2e-4, BCE + Dice).
DUAL_ARMS = ("dual_ft", "dual")
DUAL_FLOOR = (0.2009, 0.1898, 0.1772)  # per-channel tile std, 25th percentile over 512 training tiles (both dates)
# Training only: share of samples whose raw photo channels are zeroed, so the standardised path must carry them alone
DUAL_DROP = .5
FULL = dict(chain_p=.5, hicd_p=.25, hicd_scales=(2, 3, 4, 6, 8), photo_p=.5, contrast=(.5, 1.1), offset=(-.15, .45),
            gain=(.9, 1.1))
# HiCD default weights (Sec. IV-A); the global-correlation term L_g is not used.
HICD = dict(s1=1., s2=1., c=1., sfd=5., cfd=.25, max_side=32)
TRAINING_DEGRADATION = {
    "original": "none",
    "mixed": "per pair, clean with p=0.5, else one of old/new x 2x/4x area downsampling uniformly",
    "wide": "same pairs and dates as mixed; area downsampling by U(1.5, 6)",
    "diverse": f"same pairs and dates as mixed; random chain {CHAIN}",
    "diverse_new": "as diverse, but an earlier-date degradation moves to the later date with p=0.5",
    "distill": f"diverse inputs plus HiCD correlation distillation {HICD}",
    "new_distill": f"diverse_new inputs plus HiCD correlation distillation {HICD}",
    "hicd_ft": "fine-tuned from --init; per pair, clean with p=0.5, else the later image by HiCD Eq. 1 at 8x",
    "hicd_ft_distill": f"hicd_ft inputs plus HiCD correlation distillation {HICD}",
    "diverse_ft": "fine-tuned from --init on diverse inputs with BCE + Dice",
    "recall_ft": f"fine-tuned from --init on diverse inputs with BCE + Tversky {TVERSKY['recall_ft']}",
    "dir_ft": f"fine-tuned from --init on diverse inputs with BCE + Tversky {TVERSKY['dir_ft']}",
    "rs_ft": f"as diverse_ft, both inputs radiometrically standardised to {RS_TARGET}",
    "rs_dir_ft": f"as dir_ft, both inputs radiometrically standardised to {RS_TARGET}",
    "full_ft": f"as dir_ft, the degraded date drawn from {FULL} (diverse chain {CHAIN})",
    "photo_ft": "as diverse_ft, then with p = 0.5 a global brightness change of the degraded date (FULL ranges)",
    "dual_ft": f"as diverse_ft, with the dual-path input stem (std floor {DUAL_FLOOR}, target {RS_TARGET}, "
               f"raw-path dropout {DUAL_DROP})",
    "dual": "as diverse (full schedule from the pretrained X3D), with the dual_ft input stem",
}


def rng(seed, index, stream):
    return np.random.default_rng([seed, index, stream])


def radiometric_standardise(x):
    """Rescale each image of a batch (B x 3 x H x W, in [-1, 1]) per channel to the RS_TARGET mean and std."""
    mean, std = (x.new_tensor(v).view(1, 3, 1, 1) for v in RS_TARGET)
    m, s = x.mean((-2, -1), keepdim=True), x.std((-2, -1), keepdim=True) + 1e-4
    return ((x - m) / s * std + mean).clamp(-1, 1)


def standardised_inputs(model):
    """Make model.update_bcd standardise both images first; the weights and state_dict are unchanged."""
    update = model.update_bcd
    model.update_bcd = lambda pre, post: update(radiometric_standardise(pre), radiometric_standardise(post))
    return model


class DualPathStem(torch.nn.Module):
    """6-channel first convolution fed [frame, floored standardised frame]; built from the 3-channel one."""

    def __init__(self, conv):
        super().__init__()
        self.conv = torch.nn.Conv3d(6, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                                    bias=conv.bias is not None)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, :3] = conv.weight
            if conv.bias is not None:
                self.conv.bias.copy_(conv.bias)

    def forward(self, x):  # B x 3 x T x H x W in [-1, 1]; frames T = (earlier, perception frame, later)
        mean, std, floor = (x.new_tensor(v).view(1, 3, 1, 1, 1) for v in (*RS_TARGET, DUAL_FLOOR))
        m, s = x.mean((-2, -1), keepdim=True), x.std((-2, -1), keepdim=True)
        z = ((x - m) / torch.maximum(s, floor) * std + mean).clamp(-1, 1)
        z[:, :, 1] = 0  # the perception frame is a learned parameter, not a photo: no standardised copy
        raw = x
        if self.training:  # path dropout: some samples see the photos only through the standardised copy
            drop = torch.rand(x.shape[0], device=x.device) < DUAL_DROP
            raw = x.clone()
            raw[drop, :, 0] = 0
            raw[drop, :, 2] = 0
        return self.conv(torch.cat([raw, z], 1))


def dual_stem(model):
    """Swap the first convolution of the encoder for a DualPathStem; call before loading dual_ft weights."""
    stem = model.encoder.x3d.blocks[0].conv
    stem.conv_t = DualPathStem(stem.conv_t).to(stem.conv_t.weight.device).train(stem.training)
    return model


def full_degradation(side, seed, k):
    """Degrade one date (1 x 3 x H x W, in [-1, 1]) as described at FULL; returns the image and the drawn steps."""
    r = rng(seed, k, 19)
    draw = r.random()
    params = {}
    if draw < FULL["chain_p"]:
        side, params = random_chain(side, rng(seed, k, 11))
    elif draw < FULL["chain_p"] + FULL["hicd_p"]:
        side = hicd_one(side, rng(seed, k, 17), int(r.choice(FULL["hicd_scales"])))
        params["hicd"] = True
    if not params or r.random() < FULL["photo_p"]:
        side = global_brightness(side, r)
        params["photo"] = True
    return side, params


def global_brightness(side, r):
    """Global change u -> g_c (c u + b) on [0, 1] with c, b, g_c drawn from FULL using the generator r."""
    c, b = r.uniform(*FULL["contrast"]), r.uniform(*FULL["offset"])
    g = torch.tensor(r.uniform(*FULL["gain"], 3), dtype=side.dtype).view(1, 3, 1, 1)
    return (g * (c * (side + 1) / 2 + b)).clamp(0, 1) * 2 - 1


class PairedTrain(Dataset):
    """Item k is the k-th training sample of the run: epoch k // N, position k % N."""

    def __init__(self, root, arm, seed, size):
        self.data = sorted_dataset(root, "train", None, 0)
        self.arm, self.seed, self.size = arm, seed, size
        self._transforms, self._epoch, self._order = None, None, None

    def transforms(self):
        # Built lazily: the official transforms are closures, which spawned workers cannot unpickle.
        if self._transforms is None:
            mean, std = BCDTransforms.DEFAULT_MEAN, BCDTransforms.DEFAULT_STD
            # Official training pipeline without random_exchange, which is drawn in __getitem__.
            self._transforms = BCDTransforms.compose([
                BCDTransforms.normalize(mean=mean, std=std),
                BCDTransforms.scale(width=self.size, height=self.size),
                BCDTransforms.random_crop_resize(crop_area=int(7.0 / 224.0 * self.size)),
                BCDTransforms.random_flip(),
            ]), BCDTransforms.to_tensor()
        return self._transforms

    def __len__(self):
        return 10 ** 12

    def tile(self, k):
        epoch, position = divmod(k, len(self.data))
        if epoch != self._epoch:
            self._epoch = epoch
            self._order = rng(self.seed, epoch, 0).permutation(len(self.data))
        return int(self._order[position])

    def __getitem__(self, k):
        k = int(k)
        index = self.tile(k)
        image, label = self.data[index]
        geometric, to_tensor = self.transforms()
        random.seed(int(rng(self.seed, k, 1).integers(2 ** 63)))
        image, label = geometric(image, label)
        swapped = bool(rng(self.seed, k, 2).random() < .5)
        if swapped:
            image = np.concatenate((image[:, :, 3:6], image[:, :, 0:3]), axis=2)
        image, label = to_tensor(image, label)
        image = image.float()
        pre, post = image[:3], image[3:6]

        plan = rng(self.seed, k, 7)
        degraded = bool(plan.random() < .5)
        slot, ratio = CONDITIONS[int(plan.integers(len(CONDITIONS)))]
        later = 1 if swapped else 2
        if self.arm in LATER_ARMS and degraded and slot != later and rng(self.seed, k, 13).random() < .5:
            slot = later
        if self.arm in HICD_ARMS:
            slot = later
        item = dict(label=label.float(), degraded=degraded, slot=slot if degraded else 0,
                    later_degraded=degraded and slot == later, index=index, swapped=swapped)
        if self.arm in DISTILL_ARMS:
            item.update(clean_pre=pre.clone(), clean_post=post.clone())
        steps = dict.fromkeys(("blur", "resize", "noise", "jpeg"), False)
        if degraded and self.arm != "original":
            side = (pre if slot == 1 else post)[None]
            if self.arm == "mixed":
                side = lower_resolution(side, ratio)
            elif self.arm == "wide":
                side = resize(side, float(rng(self.seed, k, 11).uniform(1.5, 6.)), "area")
            elif self.arm in HICD_ARMS:
                side = hicd_one(side, rng(self.seed, k, 17), 8)
            elif self.arm in FULL_ARMS:
                side, params = full_degradation(side, self.seed, k)
                steps.update({name: name in params for name in steps})
            else:
                side, params = random_chain(side, rng(self.seed, k, 11))
                steps.update({name: name in params for name in steps})
                if self.arm in PHOTO_ARMS:  # same chain draws as diverse, then possibly a global brightness change
                    r = rng(self.seed, k, 19)
                    if r.random() < FULL["photo_p"]:
                        side = global_brightness(side, r)
            if slot == 1:
                pre = side[0]
            else:
                post = side[0]
        item.update(pre=pre, post=post, **{f"chain_{n}": v for n, v in steps.items()})
        return item


class Batches(Sampler):
    """Consecutive global sample indices, starting after the last finished step."""

    def __init__(self, start_step, steps, batch_size):
        self.start, self.steps, self.size = start_step, steps, batch_size

    def __iter__(self):
        for step in range(self.start, self.steps):
            yield list(range(step * self.size, (step + 1) * self.size))

    def __len__(self):
        return self.steps - self.start


def init_worker(_):
    torch.set_num_threads(1)
    cv2.setNumThreads(0)


def frames_forward(model, pre, post):
    """update_bcd that also returns the earlier, perception and later frame features per stage."""
    encoder = model.encoder
    frames = repeat(encoder.perception_frames, "1 c t h w -> b c t h w", b=pre.shape[0])
    x = torch.cat([pre.unsqueeze(2), frames, post.unsqueeze(2)], dim=2)
    old, middle, new = [], [], []
    for i in range(4):
        x = encoder.enhance(encoder.x3d.blocks[i](x), encoder.fc[i])
        old.append(x[:, :, 0])
        middle.append(x[:, :, 1])
        new.append(x[:, :, 2])
    return model.decoder(middle), old, middle, new


def normalized(feature, max_side):
    if feature.shape[-1] > max_side:
        feature = F.adaptive_avg_pool2d(feature, max_side)
    return F.normalize(feature.flatten(2), dim=1)  # B x C x N, unit length per pixel


def correlation_gap(student, teacher, max_side, other=None):
    """Mean squared difference of pixel-pair cosine similarities (HiCD Eq. 4-8, 12), over stages."""
    total = 0.
    for i, (s, t) in enumerate(zip(student, teacher)):
        s1, t1 = normalized(s, max_side), normalized(t, max_side)
        if other is None:
            s2, t2 = s1, t1
        else:
            s2, t2 = normalized(other[0][i], max_side), normalized(other[1][i], max_side)
        total = total + ((s1.transpose(1, 2) @ s2 - t1.transpose(1, 2) @ t2) ** 2).mean()
    return total / len(student)


def distillation(student_feats, teacher_feats):
    (s_old, s_mid, s_new), (t_old, t_mid, t_new) = student_feats, teacher_feats
    side = HICD["max_side"]
    terms = dict(s1=correlation_gap(s_old, t_old, side), s2=correlation_gap(s_new, t_new, side),
                 c=correlation_gap(s_old, t_old, side, other=(s_new, t_new)),
                 cfd=correlation_gap(s_mid, t_mid, side))
    sfd = HICD["s1"] * terms["s1"] + HICD["s2"] * terms["s2"] + HICD["c"] * terms["c"]
    return HICD["sfd"] * sfd + HICD["cfd"] * terms["cfd"], terms


def direction_tversky_loss(prediction, target, later_degraded, earlier_degraded, weights):
    """BCE + (1 - Tversky index) over the batch, with per-pair weights on missed changes and false alarms.

    weights = ((missed, false alarm) for pairs whose later image is degraded, (missed, false alarm) for pairs whose
    earlier image is degraded); clean pairs use (0.5, 0.5). With every weight at 0.5 this equals BCEDiceLoss."""
    bce = F.binary_cross_entropy(prediction, target)
    (later_fn, later_fp), (earlier_fn, earlier_fp) = weights
    fn_weight = torch.full((prediction.shape[0],), .5, device=prediction.device)
    fp_weight = fn_weight.clone()
    fn_weight[later_degraded], fp_weight[later_degraded] = later_fn, later_fp
    fn_weight[earlier_degraded], fp_weight[earlier_degraded] = earlier_fn, earlier_fp
    p, y = prediction.flatten(1), target.flatten(1)
    tp, fn, fp = (p * y).sum(1), ((1 - p) * y).sum(1), (p * (1 - y)).sum(1)
    eps = 5e-6  # half of BCEDiceLoss's 1e-5, so equal weights reproduce its Dice term exactly
    index = (tp.sum() + eps) / (tp.sum() + (fn_weight * fn).sum() + (fp_weight * fp).sum() + eps)
    return bce + 1 - index


def learning_rate(args, step):
    lr = args.lr * (1 - (step - 1) / args.steps) ** .9
    if step <= 200:
        lr = args.lr * (.1 + .9 * step / 200)
    return lr


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--file-root", type=Path, required=True)
    p.add_argument("--pretrained", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--teacher", type=Path, help="step_80000.pth of an arm=original run (distill arms only)")
    p.add_argument("--init", type=Path, help="weights to fine-tune from (hicd_ft arms only)")
    p.add_argument("--steps", type=int, default=80000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", action="store_true", help="continue from OUTPUT/latest.pth")
    p.add_argument("--check-data", type=int, default=0,
                   help="print a digest of the first N batches and exit (no GPU training)")
    p.add_argument("--stop-after", type=int, default=0,
                   help="save latest.pth and exit after this step (speed and resume tests)")
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.eval_every, args.save_every) <= 0:
        p.error("steps, batch-size, eval-every and save-every must be positive")
    if (args.arm in DISTILL_ARMS) != (args.teacher is not None):
        p.error("--teacher is required for the distill arms and only for them")
    if (args.arm in INIT_ARMS) != (args.init is not None):
        p.error("--init is required for the fine-tuning arms and only for them")
    args.dataset, args.num_perception_frame, args.num_class = "LEVIR-CD", 1, 1
    args.in_height = args.in_width = 256
    torch.set_num_threads(args.threads)

    train_data = PairedTrain(args.file_root, args.arm, args.seed, args.in_width)
    if args.check_data:
        loader = DataLoader(train_data, batch_sampler=Batches(0, args.check_data, args.batch_size),
                            num_workers=args.num_workers, worker_init_fn=init_worker)
        for step, item in enumerate(loader):
            digest = lambda x: float(x.double().sum()) if torch.is_tensor(x) else x
            print(json.dumps(dict(step=step, index=item["index"].tolist(), swapped=item["swapped"].tolist(),
                                  degraded=item["degraded"].tolist(), slot=item["slot"].tolist(),
                                  later=item["later_degraded"].tolist(),
                                  pre=round(digest(item["pre"]), 3), post=round(digest(item["post"]), 3),
                                  label=digest(item["label"]))), flush=True)
        return

    if not Path(args.pretrained).is_file():
        raise FileNotFoundError(args.pretrained)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; inspect the environment before training")
    args.device = "cuda:0"
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pth"
    if (args.output / "config.json").exists() and not args.resume:
        raise FileExistsError("Use a new output directory or pass --resume")
    _, val_transform = BCDTransforms.get_transform_pipelines(args)
    val_data = sorted_dataset(args.file_root, "val", val_transform, args.val_limit)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("resume", "check_data")}
    config.update(torch_version=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  train_pairs=len(train_data.data), val_pairs=len(val_data), views=VIEWS,
                  commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                        capture_output=True).stdout.strip()
                  or ((ROOT / "REVISION").read_text().strip() if (ROOT / "REVISION").is_file() else ""),
                  training_degradation=TRAINING_DEGRADATION[args.arm],
                  pairing="all sample randomness keyed by (seed, global sample index)")
    if not args.resume:
        write_json(args.output / "config.json", config)

    torch.manual_seed(args.seed)  # same initial weights and perception frame for every arm
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    model = Trainer(args).to(args.device).float()
    if args.init is not None and not args.resume:
        model.load_state_dict(torch.load(args.init, map_location="cpu"))
    if args.arm in RS_ARMS:
        standardised_inputs(model)
    if args.arm in DUAL_ARMS:  # after --init (3-channel weights), before the optimizer and any --resume load
        dual_stem(model)
    optimizer =torch.optim.Adam(model.parameters(), lr=args.lr, betas=(.9, .99), eps=1e-8, weight_decay=1e-4)
    teacher = None
    if args.arm in DISTILL_ARMS:
        teacher = Trainer(args).to(args.device).float()
        teacher.load_state_dict(torch.load(args.teacher, map_location="cpu"))
        teacher.eval().requires_grad_(False)

    start_step, distill_scale, best = 0, None, dict(step=None, F1=-1.)
    if args.resume:
        state = torch.load(latest, map_location="cpu")
        saved = json.loads((args.output / "config.json").read_text(encoding="utf-8"))
        for key in ("arm", "steps", "batch_size", "lr", "seed", "train_pairs", "val_pairs", "file_root",
                    "eval_every", "teacher", "init"):
            if saved.get(key) != config.get(key):
                raise ValueError(f"Resume config mismatch for {key}: {saved.get(key)!r} != {config.get(key)!r}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, distill_scale, best = state["step"], state["distill_scale"], state["best"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming {args.arm} at step {start_step}/{args.steps}", flush=True)

    loader = DataLoader(train_data, batch_sampler=Batches(start_step, args.steps, args.batch_size),
                        num_workers=args.num_workers, worker_init_fn=init_worker, pin_memory=True,
                        persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers else None)
    history = args.output / "history.jsonl"
    torch.cuda.reset_peak_memory_stats()
    wall = time.perf_counter()
    window = dict(loss=[], degraded=0, later=0, earlier=0, blur=0, resize=0, noise=0, jpeg=0, terms={})
    for step, item in enumerate(loader, start=start_step + 1):
        model.train()
        pre = item["pre"].to(args.device, non_blocking=True)
        post = item["post"].to(args.device, non_blocking=True)
        target = item["label"].to(args.device, non_blocking=True)
        lr = learning_rate(args, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        if teacher is None:
            prediction = model.update_bcd(pre, post).float()
            if args.arm in TVERSKY:
                later = item["later_degraded"].to(args.device)
                earlier = item["degraded"].to(args.device) & ~later
                loss = direction_tversky_loss(prediction, target, later, earlier, TVERSKY[args.arm])
            else:
                loss = BCEDiceLoss(prediction, target)
        else:
            # Teacher first: its activations are freed before the student's graph is built, which keeps the peak
            # under 24 GB (student first ran out of memory on a 4090). The teacher has no randomness, so the
            # computation is unchanged.
            with torch.no_grad():
                _, *teacher_feats = frames_forward(teacher, item["clean_pre"].to(args.device),
                                                   item["clean_post"].to(args.device))
            prediction, *student_feats = frames_forward(model, pre, post)
            task = BCEDiceLoss(prediction.float(), target)
            extra, terms = distillation(student_feats, teacher_feats)
            if distill_scale is None:
                # Fixed rule (PLAN.md 3.2): bring distillation within 10x of the task loss at step 1.
                ratio = float(extra.detach() / task.detach())
                distill_scale = 1. if .1 <= ratio <= 10 else 1. / ratio
                print(json.dumps(dict(distill_ratio_step1=ratio, distill_scale=distill_scale)), flush=True)
            loss = task + distill_scale * extra
            for name, value in terms.items():
                window["terms"].setdefault(name, []).append(float(value))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        window["loss"].append(loss.item())
        window["degraded"] += int(item["degraded"].sum())
        window["later"] += int(item["later_degraded"].sum())
        window["earlier"] += int((item["degraded"] & ~item["later_degraded"]).sum())
        for name in ("blur", "resize", "noise", "jpeg"):
            window[name] += int(item[f"chain_{name}"].sum())
        if step == 1 or step % args.log_every == 0:
            record = dict(step=step, train_loss=float(np.mean(window["loss"])), lr=lr,
                          elapsed_seconds=time.perf_counter() - wall,
                          peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2 ** 20,
                          degraded=window["degraded"], degraded_later=window["later"],
                          degraded_earlier=window["earlier"],
                          chain_steps={n: window[n] for n in ("blur", "resize", "noise", "jpeg")})
            if window["terms"]:
                record["distill_terms"] = {n: float(np.mean(v)) for n, v in window["terms"].items()}
                record["distill_scale"] = distill_scale
            print(json.dumps(record), flush=True)
            with history.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            window = dict(loss=[], degraded=0, later=0, earlier=0, blur=0, resize=0, noise=0, jpeg=0, terms={})
        if step % args.eval_every == 0 or step == args.steps:
            row = evaluate_views(model, val_data, args, step)
            if row["clean"]["F1"] > best["F1"]:
                best = dict(step=step, F1=row["clean"]["F1"])
            row["best_clean_so_far"] = best
            with history.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            torch.save(model.state_dict(), args.output / f"step_{step:05d}.pth")
        stop = step == args.stop_after
        if step % args.save_every == 0 or step % args.eval_every == 0 or step == args.steps or stop:
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                         distill_scale=distill_scale, best=best, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(state, args.output / "latest.tmp")
            (args.output / "latest.tmp").replace(latest)
        if stop:
            print(f"Stopped after step {step} (--stop-after); resume with --resume", flush=True)
            return
    write_json(args.output / "result.json", dict(status="completed", step=args.steps, test_evaluated=False,
                                                 best_validation_clean=best, distill_scale=distill_scale,
                                                 session_seconds=time.perf_counter() - wall, config=config))
    print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
