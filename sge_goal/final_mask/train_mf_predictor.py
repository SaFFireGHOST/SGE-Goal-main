"""
Deterministic, language-grounded final-mask (M_f) predictor (plan_final_mask.md §5.1, go/no-go pilot).

Model: the Step 1 EVF-SAM model (frozen SAM ViT-H image encoder; BEiT-3-L, projection and SAM mask decoder trained),
initialised from the Step 1 checkpoint (run/ier_training/evf_union/best.pt, 0.715 test IoU on M_i). New: M_i enters
through SAM's dense mask-prompt input (prompt_encoder.mask_downscaling, trained) instead of the learned no-mask
embedding. One mask output, BCE + Dice.

Training rows (HF train, rows of the held-out cf-pair episodes left out so the held-out pairs stay unseen):
  * ordinary rows: (I_o, T, M_i) -> M_f. M_i is the learned Step 1 prediction with probability --p-learned-mi, else
    the ground truth; then damaged (shift / grow / shrink / cut, as midrop) with probability --p-damage.
  * counterfactual pairs (run/final_mask/cf_pairs.json, split "train", 537): row c's image and ground-truth M_i under
    both instructions, T_c -> M_f(c) and T_o -> M_f(o), in the same batch. A batch holds one pair (2 items) with
    probability --p-pair-batch, so ~15% of items are pair items at the defaults.

Validation (every --eval-every updates, and at the end):
  * val:   all 966 HF validation rows, learned M_i (as at inference). IoU / precision / recall / area ratio at several
           thresholds; reference: copying learned M_i as M_f. Retrieval reached 0.501 on these rows (tuned on them).
  * lang:  the 96 rows of language_test.json, learned M_i(T); prediction under T vs under the opposite (close), another
           wording (para) and another family's task (rand). FLUX Step 2: 0.975 / 0.956 / 0.938 agreement. Bar < 0.7.
  * pairs: the 115 held-out cf pairs x 2 orientations, ground-truth M_i of row c (as sample_cf_pairs.py). cf hit =
           under T_o the output is closer to M_o than to M_c; FLUX midrop 0.38, cfsft_step2 0.47.
best.pt is chosen on val IoU at --threshold. Outputs in run/final_mask/training/<name>/.

    bash run/final_mask/run_mf_pilot.sh            # launcher (env, GPU wait, retries)
"""

import argparse
import glob
import io
import json
import math
import os
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "grounding", "learned_ier"))
from ier_model import (  # noqa: E402
    DEFAULT_EVF_ROOT, DEFAULT_EVF_VERSION, REPO_ROOT, LearnedIerModel, beit_preprocess, mask_loss, sam_preprocess,
)

RUN = os.path.join(REPO_ROOT, "run")
HF = os.path.join(RUN, "calvin", "hf_dataset")
COLS = ["id", "original_image", "initial_edit_region_mask", "final_edit_region_mask", "edit_instruction"]
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def episode(row_id):
    return row_id.rsplit("_atomic_", 1)[0]


# ----------------------------------------------------------------------------------------------------------- model

class FinalMaskModel(LearnedIerModel):
    """EVF-SAM with M_i as SAM's dense mask prompt (or no mask prompt with use_mi=False, the leak ablation)."""

    def __init__(self, evf, use_mi=True, mi_scale=10.0):
        super().__init__(evf, heads="union")
        self.use_mi, self.mi_scale = use_mi, mi_scale

    def configure_trainable(self, train_beit=True):
        super().configure_trainable(train_beit)
        if self.use_mi:
            for p in self.sam.prompt_encoder.mask_downscaling.parameters():
                p.requires_grad_(True)

    def mask_prompt(self, mi, input_size):
        """Binary M_i [B, H, W] -> SAM mask input [B, 1, 256, 256], in the same resized + padded frame as the image.

        SAM's mask input is normally its own low-res logits; a binary mask is mapped to +-mi_scale logits.
        """
        nh, nw = input_size
        size = self.sam.prompt_encoder.mask_input_size
        x = F.interpolate(mi[:, None].float(), size=(round(nh * size[0] / 1024), round(nw * size[1] / 1024)),
                          mode="bilinear", align_corners=False)
        x = (2 * x - 1) * self.mi_scale
        return F.pad(x, (0, size[1] - x.shape[-1], 0, size[0] - x.shape[-2]), value=-self.mi_scale)

    def forward(self, images, input_ids, attention_mask, mi=None):
        b, _, h, w = images.shape
        sam_x, input_size = sam_preprocess(images)
        emb = self.image_embeddings(sam_x)
        feats = self.prompt_features(beit_preprocess(images), input_ids, attention_mask)
        masks = self.mask_prompt(mi, input_size) if self.use_mi else None
        dense_pe = self.sam.prompt_encoder.get_dense_pe()
        logits = []
        for i in range(b):
            sparse, dense = self.sam.prompt_encoder(points=None, boxes=None,
                                                    masks=None if masks is None else masks[i:i + 1],
                                                    text_embeds=feats[i:i + 1])
            low_res, _ = self.sam.mask_decoder(image_embeddings=emb[i:i + 1], image_pe=dense_pe,
                                               sparse_prompt_embeddings=sparse.to(feats.dtype),
                                               dense_prompt_embeddings=dense, multimask_output=False)
            logits.append(self.sam.postprocess_masks(low_res, input_size=input_size, original_size=(h, w))[:, 0])
        return torch.stack(logits)[:, 0]  # [B, H, W]


# ------------------------------------------------------------------------------------------------------------ data

def load_split(split, pred_path=None):
    files = sorted(glob.glob(os.path.join(HF, "data", f"{split}-*.parquet")))
    d = pq.read_table(files, columns=COLS).to_pydict()
    out = {"ids": d["id"], "instr": [s.strip() for s in d["edit_instruction"]],
           "img": [c["bytes"] for c in d["original_image"]], "mi": [c["bytes"] for c in d["initial_edit_region_mask"]],
           "mf": [c["bytes"] for c in d["final_edit_region_mask"]]}
    if pred_path:
        p = pq.read_table(pred_path).to_pydict()
        lookup = dict(zip(p["id"], p["pred_initial_mask"]))
        missing = [i for i in out["ids"] if i not in lookup]
        if missing:
            raise KeyError(f"{len(missing)} {split} ids without a learned M_i, e.g. {missing[:3]}")
        out["mi_pred"] = [lookup[i] for i in out["ids"]]
    return out


def decode_rgb(b):
    return torch.from_numpy(np.asarray(Image.open(io.BytesIO(b)).convert("RGB")).copy()).permute(2, 0, 1)


def decode_mask(b, size=None):
    m = Image.open(io.BytesIO(b)).convert("L")
    if size is not None and m.size != size:
        m = m.resize(size, Image.NEAREST)
    return torch.from_numpy((np.asarray(m) > 127).astype(np.float32))


def damage(x, rng):
    """One random edit of a binary mask [H, W] (midrop's shift / grow / shrink / cut, scaled from 256 px)."""
    s = x.shape[-1] / 256
    x = x[None, None].clone()
    op = rng.choice(("shift", "grow", "shrink", "cut"))
    if op == "shift":
        dy, dx = round(rng.randint(-8, 8) * s), round(rng.randint(-8, 8) * s)
        x = F.pad(x, (max(dx, 0), max(-dx, 0), max(dy, 0), max(-dy, 0)))
        x = x[..., max(-dy, 0):x.shape[-2] - max(dy, 0), max(-dx, 0):x.shape[-1] - max(dx, 0)]
    elif op in ("grow", "shrink"):
        k = max(3, round(rng.choice(range(3, 12, 2)) * s) | 1)
        x = F.max_pool2d(x, k, 1, k // 2) if op == "grow" else 1 - F.max_pool2d(1 - x, k, 1, k // 2)
    else:
        on = x[0, 0].nonzero()
        for _ in range(rng.randint(1, 3) if len(on) else 0):
            cy, cx = on[rng.randrange(len(on))].tolist()
            r = round(rng.randint(6, 20) * s)
            x[..., max(cy - r, 0):cy + r, max(cx - r, 0):cx + r] = 0
    return x[0, 0]


class TrainItems(Dataset):
    """Keys: ("row", j) -> one item; ("pair", k, flip) -> two items (row c's image and M_i, both instructions)."""

    def __init__(self, data, pairs, p_learned_mi, p_damage):
        self.d, self.pairs, self.p_learned_mi, self.p_damage = data, pairs, p_learned_mi, p_damage

    def __len__(self):
        return len(self.d["ids"])

    def _mi(self, j, allow_learned):
        use_pred = allow_learned and random.random() < self.p_learned_mi
        mi = decode_mask(self.d["mi_pred" if use_pred else "mi"][j])
        if random.random() < self.p_damage:
            mi = damage(mi, random)
        return mi

    def __getitem__(self, key):
        d = self.d
        if key[0] == "row":
            j = key[1]
            return [{"image": decode_rgb(d["img"][j]), "mi": self._mi(j, True), "mf": decode_mask(d["mf"][j]),
                     "instruction": d["instr"][j], "pair": False}]
        q = self.pairs[key[1]]
        c, o = (q["b"], q["a"]) if key[2] else (q["a"], q["b"])
        image, mi = decode_rgb(d["img"][c]), self._mi(c, False)
        return [{"image": image, "mi": mi, "mf": decode_mask(d["mf"][c]), "instruction": d["instr"][c], "pair": True},
                {"image": image, "mi": mi, "mf": decode_mask(d["mf"][o]), "instruction": d["instr"][o], "pair": True}]


def collate(groups):
    items = [it for g in groups for it in g]
    return {"image": torch.stack([it["image"] for it in items]), "mi": torch.stack([it["mi"] for it in items]),
            "mf": torch.stack([it["mf"] for it in items]), "instruction": [it["instruction"] for it in items],
            "n_pair": sum(it["pair"] for it in items)}


class MixedBatches(Sampler):
    """Per epoch: every training row once; a batch holds one cf pair (2 items) with probability p_pair_batch."""

    def __init__(self, rows, n_pairs, batch_size, p_pair_batch, seed):
        self.rows, self.n_pairs, self.bs, self.p, self.seed, self.epoch = rows, n_pairs, batch_size, p_pair_batch, seed, 0
        self.batches = self._plan()

    def set_epoch(self, epoch):
        self.epoch = epoch
        self.batches = self._plan()

    def _plan(self):
        rng = random.Random(self.seed * 1000 + self.epoch)
        rows = list(self.rows)
        rng.shuffle(rows)
        batches, i = [], 0
        while True:
            pair = self.n_pairs > 0 and rng.random() < self.p
            n_rows = self.bs - 2 if pair else self.bs
            if i + n_rows > len(rows):
                break
            b = [("row", j) for j in rows[i:i + n_rows]]
            if pair:
                b.append(("pair", rng.randrange(self.n_pairs), rng.random() < 0.5))
            batches.append(b)
            i += n_rows
        return batches

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


# ------------------------------------------------------------------------------------------------------- inference

def tokenize(tokenizer, texts, device):
    tok = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    return tok["input_ids"].to(device), tok["attention_mask"].to(device)


def run_model(model, tokenizer, images, mi, instructions, device):
    ids, attn = tokenize(tokenizer, instructions, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(images.to(device, non_blocking=True), ids, attn, mi.to(device, non_blocking=True)).float()


@torch.no_grad()
def predict(model, tokenizer, cases, device, bs=8):
    """cases: list of (image uint8 [3,H,W], mi [H,W], instruction) -> list of probability maps [H, W] (CPU, fp16)."""
    out = []
    for k in range(0, len(cases), bs):
        chunk = cases[k:k + bs]
        prob = torch.sigmoid(run_model(model, tokenizer, torch.stack([c[0] for c in chunk]),
                                       torch.stack([c[1] for c in chunk]), [c[2] for c in chunk], device))
        out += list(prob.half().cpu())
    return out


def iou(a, b):
    a, b = a.bool(), b.bool()
    u = (a | b).sum().item()
    return (a & b).sum().item() / u if u else 1.0


# ------------------------------------------------------------------------------------------------------ evaluations

class Evals:
    def __init__(self, train, args):
        self.val = load_split("validation", os.path.join(HF, "pred_ier", "validation.parquet"))
        n = len(self.val["ids"]) if args.max_val is None else min(args.max_val, len(self.val["ids"]))
        v = self.val
        self.val_cases = [(decode_rgb(v["img"][j]), decode_mask(v["mi_pred"][j]), v["instr"][j]) for j in range(n)]
        self.val_gt = [decode_mask(v["mf"][j]) for j in range(n)]
        self.copy_mi = float(np.mean([iou(c[1], g) for c, g in zip(self.val_cases, self.val_gt)]))

        lt = json.load(open(args.language_test))["per_row"]
        index = {r: j for j, r in enumerate(v["ids"])}
        self.lang = []
        for r in lt[:args.max_lang]:
            j = index[r["id"]]
            img, mi = decode_rgb(v["img"][j]), decode_mask(v["mi_pred"][j])
            self.lang.append({"cases": [(img, mi, r["instr"])] + [(img, mi, r["alt"][k]) for k in ("close", "para", "rand")],
                              "gt": decode_mask(v["mf"][j]), "one_word": r.get("one_word", False)})

        self.pairs = []
        for q in args.held_pairs[:args.max_pairs]:
            for c, o in ((q["a"], q["b"]), (q["b"], q["a"])):
                img, mi = decode_rgb(train["img"][c]), decode_mask(train["mi"][c])
                self.pairs.append({"cases": [(img, mi, train["instr"][c]), (img, mi, train["instr"][o])],
                                   "m_c": decode_mask(train["mf"][c]), "m_o": decode_mask(train["mf"][o])})

    def __call__(self, model, tokenizer, device, threshold):
        model.eval()
        t0 = time.time()
        res = {"copy_learned_mi_iou": self.copy_mi}

        probs = predict(model, tokenizer, self.val_cases, device)
        loss = float(np.mean([mask_loss(torch.logit(p.float().clamp(1e-4, 1 - 1e-4))[None, None], g[None])[0].item()
                              for p, g in zip(probs, self.val_gt)]))
        res["val_loss"] = loss
        for t in THRESHOLDS:
            ious, prec, rec, pa, ga = [], [], [], 0, 0
            for p, g in zip(probs, self.val_gt):
                b, gb = p.float() > t, g > 0.5
                tp = (b & gb).sum().item()
                ious.append(iou(b, gb))
                prec.append(tp / b.sum().item() if b.sum() else float(not gb.any()))
                rec.append(tp / gb.sum().item() if gb.any() else 1.0)
                pa, ga = pa + b.sum().item(), ga + gb.sum().item()
            res[f"t{t}"] = {"iou": float(np.mean(ious)), "precision": float(np.mean(prec)), "recall": float(np.mean(rec)),
                            "area_ratio": pa / max(ga, 1), "iou_gt_0.5": float(np.mean(np.array(ious) > 0.5))}
        res["iou"] = res[f"t{threshold}"]["iou"]

        if self.lang:
            flat = [c for r in self.lang for c in r["cases"]]
            p = predict(model, tokenizer, flat, device)
            agree = {k: [] for k in ("close", "para", "rand")}
            base_gt, close_one_word = [], []
            for i, r in enumerate(self.lang):
                b = [x.float() > threshold for x in p[4 * i:4 * i + 4]]
                for k, alt in zip(("close", "para", "rand"), b[1:]):
                    agree[k].append(iou(b[0], alt))
                base_gt.append(iou(b[0], r["gt"]))
                if r["one_word"]:
                    close_one_word.append(agree["close"][-1])
            res["lang"] = {f"agree_{k}": float(np.mean(v)) for k, v in agree.items()}
            res["lang"] |= {"agree_close_one_word": float(np.mean(close_one_word)) if close_one_word else None,
                            "base_iou_gt": float(np.mean(base_gt)), "n": len(self.lang)}

        if self.pairs:
            flat = [c for q in self.pairs for c in q["cases"]]
            p = predict(model, tokenizer, flat, device)
            hit, shift, iou_o, iou_c = [], [], [], []
            for i, q in enumerate(self.pairs):
                pc, po = p[2 * i].float() > threshold, p[2 * i + 1].float() > threshold
                hit.append(iou(po, q["m_o"]) > iou(po, q["m_c"]))
                shift.append(1 - iou(pc, po))
                iou_o.append(iou(po, q["m_o"]))
                iou_c.append(iou(pc, q["m_c"]))
            res["pairs"] = {"cf_hit": float(np.mean(hit)), "text_shift": float(np.mean(shift)),
                            "iou_other_under_T_o": float(np.mean(iou_o)), "iou_own_under_T_c": float(np.mean(iou_c)),
                            "n": len(self.pairs)}
        res["eval_sec"] = time.time() - t0
        model.train()
        return res


# ---------------------------------------------------------------------------------------------------------- train

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--name", default="mfpred_pilot")
    p.add_argument("--out-dir", default=os.path.join(RUN, "final_mask", "training"))
    p.add_argument("--init", default=os.path.join(RUN, "ier_training", "evf_union", "best.pt"),
                   help="Step 1 checkpoint to start from; '' = released EVF-SAM weights.")
    p.add_argument("--evf-version", default=DEFAULT_EVF_VERSION)
    p.add_argument("--evf-root", default=DEFAULT_EVF_ROOT)
    p.add_argument("--no-mi", action="store_true", help="Ablation: image + text only, no M_i prompt.")
    p.add_argument("--mi-scale", type=float, default=10.0)
    p.add_argument("--freeze-beit", action="store_true")
    p.add_argument("--cf-pairs", default=os.path.join(RUN, "final_mask", "cf_pairs.json"))
    p.add_argument("--language-test", default=os.path.join(RUN, "final_mask", "language_test.json"))
    p.add_argument("--keep-heldout-episodes", action="store_true",
                   help="Train on rows of the held-out pair episodes too (the held-out pair metric is then not clean).")
    p.add_argument("--train-frac", type=float, default=1.0, help="Learning curve: fraction of training rows.")
    p.add_argument("--p-learned-mi", type=float, default=0.5)
    p.add_argument("--p-damage", type=float, default=0.25)
    p.add_argument("--p-pair-batch", type=float, default=0.6, help="0 = no counterfactual pairs.")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr-beit", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-at-start", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--max-train", type=int, default=None, help="Smoke tests: cap training rows.")
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--max-lang", type=int, default=None)
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--resume", action="store_true", help="Continue from <out>/last.pt if present.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * min((step - warmup) / max(total - warmup, 1), 1.0)))


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    out = os.path.join(args.out_dir, args.name)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "metrics.jsonl")

    def log(rec):
        print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # Data
    train = load_split("train", os.path.join(HF, "pred_ier", "train.parquet"))
    cf = json.load(open(args.cf_pairs))
    for q in cf["pairs"]:
        if q["split"] not in ("train", "heldout"):
            continue  # the one HF-validation pair indexes the validation split
        assert train["ids"][q["a"]] == q["id_a"] and train["ids"][q["b"]] == q["id_b"], "cf_pairs row index mismatch"
    held_eps = set() if args.keep_heldout_episodes else set(cf["summary"]["heldout_episodes"])
    rows = [j for j, r in enumerate(train["ids"]) if episode(r) not in held_eps]
    rng = random.Random(args.seed)
    if args.train_frac < 1:
        rows = sorted(rng.sample(rows, int(len(rows) * args.train_frac)))
    if args.max_train:
        rows = sorted(rng.sample(rows, min(args.max_train, len(rows))))
    pairs = [q for q in cf["pairs"] if q["split"] == "train"] if args.p_pair_batch > 0 else []
    args.held_pairs = [q for q in cf["pairs"] if q["split"] == "heldout"]
    sampler = MixedBatches(rows, len(pairs), args.batch_size, args.p_pair_batch, args.seed)
    loader = DataLoader(TrainItems(train, pairs, args.p_learned_mi, args.p_damage), batch_sampler=sampler,
                        num_workers=args.num_workers, collate_fn=collate, pin_memory=True)
    total = min(args.epochs * len(sampler), args.max_steps or 10 ** 9)
    with open(os.path.join(out, "args.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items() if k != "held_pairs"} |
                  {"n_train_rows": len(rows), "n_train_pairs": len(pairs), "n_heldout_pairs": len(args.held_pairs),
                   "steps_per_epoch": len(sampler), "total_steps": total}, f, indent=2)
    print(f"train rows {len(rows)} (held-out episodes left out: {len(held_eps)}), train pairs {len(pairs)}, "
          f"held-out pairs {len(args.held_pairs)}, {len(sampler)} steps/epoch, {total} steps", flush=True)
    evals = Evals(train, args)
    print(f"eval: val {len(evals.val_cases)} (copy learned M_i IoU {evals.copy_mi:.4f}), lang {len(evals.lang)}, "
          f"pair cases {len(evals.pairs)}", flush=True)

    # Model
    tokenizer = AutoTokenizer.from_pretrained(args.evf_version, padding_side="right", use_fast=False)
    model = FinalMaskModel.from_pretrained(args.evf_version, args.evf_root, use_mi=not args.no_mi,
                                           mi_scale=args.mi_scale)
    if args.init:
        model.load_trainable_state_dict(torch.load(args.init, map_location="cpu")["trainable"])
        print(f"initialised from {args.init}", flush=True)
    model.configure_trainable(train_beit=not args.freeze_beit)
    model.to(device).train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params {sum(p.numel() for p in trainable) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(model.param_groups(args.lr_beit, args.lr_head, args.weight_decay))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, args.warmup_steps, total))

    step, best = 0, -1.0
    last_path, best_path = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")
    if args.resume and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location="cpu")
        model.load_trainable_state_dict(ck["trainable"])
        step, best = ck["step"], ck.get("best", -1.0)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        for _ in range(step):
            sched.step()
        print(f"resumed at step {step} (best {best:.4f})", flush=True)

    def save(path, val):
        torch.save({"trainable": model.trainable_state_dict(), "optimizer": opt.state_dict() if path == last_path else None,
                    "step": step, "best": best, "val": val, "args": {k: v for k, v in vars(args).items()
                                                                       if k != "held_pairs"}}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def validate():
        nonlocal best
        res = evals(model, tokenizer, device, args.threshold)
        log({"type": "val", "step": step, **res})
        if res["iou"] > best:
            best = res["iou"]
            save(best_path, res)
            print(f"new best val IoU {best:.4f} at step {step}", flush=True)
        save(last_path, res)

    if args.eval_at_start and step == 0:
        validate()

    t0 = time.time()
    epoch = step // len(sampler)
    while step < total:
        sampler.set_epoch(epoch)
        sampler.batches = sampler.batches[step - epoch * len(sampler):]  # resume mid-epoch without loading skipped data
        for batch in loader:
            logits = run_model(model, tokenizer, batch["image"], batch["mi"], batch["instruction"], device)
            loss, terms = mask_loss(logits[:, None], batch["mf"].to(device))
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                with torch.no_grad():
                    b = torch.sigmoid(logits) > args.threshold
                    g = batch["mf"].to(device) > 0.5
                    biou = ((b & g).flatten(1).sum(1) / (b | g).flatten(1).sum(1).clamp(min=1)).mean().item()
                log({"type": "train", "step": step, "epoch": epoch, "loss": loss.item(), **terms, "batch_iou": biou,
                     "n_pair_items": batch["n_pair"], "grad_norm": gn.item(), "lr_head": opt.param_groups[0]["lr"],
                     "sec_per_step": (time.time() - t0) / args.log_every,
                     "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9})
                t0 = time.time()
            if step % args.eval_every == 0 or step >= total:
                validate()
                t0 = time.time()
            if step >= total:
                break
        epoch += 1
    log({"type": "done", "step": step, "best_val_iou": best})


if __name__ == "__main__":
    main()
