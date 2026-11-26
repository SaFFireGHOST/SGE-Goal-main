"""
Side-by-side examples for discussion: Ref pipeline (learned M_i -> Step 2 M_f -> Step 3, 62.74 CL1, run
sge_goal_union_ier) vs the same pipeline with the ground-truth M_f (72.86 CL1, sge_goal_union_gtmf). Only M_f differs.
  table A: rows where the ground-truth-M_f goal succeeded and the Step 2 goal failed
  table B: rows where the Step 2 goal succeeded and the ground-truth-M_f goal failed
Each row: task, policy instruction, initial image, learned M_i, Step 2 M_f + its goal image, ground-truth M_f + its
goal image, and the dataset's real goal frame (reference). Masks are drawn in red over the initial image.
Writes <out>/img/*.png, <out>/mask_examples.md and <out>/mask_examples.pdf (one page per table).
Eval folders are 1-based: folder k+1 holds HF test row k (checked against the parquet images).

    python run/final_mask/make_mask_examples.py --a 12,345 --b 67,890          # chosen rows
    python run/final_mask/make_mask_examples.py --candidates 6                  # contact sheets to choose from
"""

import argparse
import glob
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = f"{REPO}/run"
EV = f"{R}/CALVIN-EVALS"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CELL = 200
COLS = ["Initial image", "Learned M_i", "Step 2 M_f", "Goal from Step 2 M_f", "Ground-truth M_f",
        "Goal from GT M_f", "Real goal frame"]


def load(method):
    d = {}
    for f in glob.glob(f"{R}/eval_{method}/per_sample_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            d[r["hf_row"]] = r
    return d


def mask(p, shape=None):
    m = Image.open(p).convert("L")
    if shape is not None and m.size != shape:
        m = m.resize(shape, Image.NEAREST)
    return np.asarray(m) > 127


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def overlay(img, m):
    a = np.asarray(img.convert("RGB")).astype(float)
    if m.shape != a.shape[:2]:
        m = np.asarray(Image.fromarray(m).resize(a.shape[1::-1], Image.NEAREST))
    a[m] = 0.45 * a[m] + 0.55 * np.array([255, 0, 0])
    edge = m ^ np.asarray(Image.fromarray(m).resize((m.shape[1] // 2, m.shape[0] // 2)).resize(m.shape[::-1]))
    a[edge] = [255, 0, 0]
    return Image.fromarray(a.astype(np.uint8))


def row_images(k, test):
    f = k + 1
    ier, gtd = f"{EV}/sge_goal_union_ier/calvin_abcd_test_data/{f}", f"{EV}/sge_goal_union_gtmf/calvin_abcd_test_data/{f}"
    init = Image.open(f"{ier}/original_image.png").convert("RGB")
    ref = Image.open(io.BytesIO(test[k]["original_image"]["bytes"])).convert("RGB")
    assert np.abs(np.asarray(ref, float) - np.asarray(init.resize(ref.size), float)).mean() < 1.0, f"row {k} mismatch"
    mi = mask(f"{ier}/initial_edit_region_mask.jpg")
    gm = mask(f"{gtd}/final_edit_region_mask.png")
    pm = mask(f"{ier}/final_edit_region_mask.jpg", gm.shape[::-1])
    real = Image.open(io.BytesIO(test[k]["edited_image"]["bytes"])).convert("RGB")
    ims = [init, overlay(init, mi), overlay(init, pm), Image.open(f"{ier}/edited_image.jpg").convert("RGB"),
           overlay(init, gm), Image.open(f"{gtd}/edited_image.jpg").convert("RGB"), real]
    return [im.resize((CELL, CELL)) for im in ims], iou(pm, gm)


def page(title, subtitle, entries, test, ier, gt, out_png, img_dir, notes=None):
    notes = notes or {}
    fh, fb, fs = ImageFont.truetype(FONT_B, 22), ImageFont.truetype(FONT_B, 15), ImageFont.truetype(FONT, 14)
    fn = ImageFont.truetype(FONT, 12)
    text_w, pad, head = 260, 8, 110
    W = text_w + len(COLS) * (CELL + pad) + pad
    H = head + 30 + len(entries) * (CELL + pad) + pad
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    d.text((pad, 10), title, font=fh, fill="black")
    d.text((pad, 42), subtitle, font=fs, fill=(60, 60, 60))
    d.text((pad, 62), "Red = mask drawn over the initial image. Only M_f differs between the two goal images "
                      "(same learned M_i, Step 3, seeds and start state).", font=fs, fill=(60, 60, 60))
    for j, c in enumerate(COLS):
        d.text((text_w + pad + j * (CELL + pad), head), c, font=fb, fill="black")
    md_rows = []
    for i, k in enumerate(entries):
        ims, mi_iou = row_images(k, test)
        y = head + 30 + i * (CELL + pad)
        r = ier[k]
        lines = [f"Test row {k}", r["task"].replace("_", " "), f'"{r["instruction_used"]}"',
                 f"IoU(Step 2 M_f, GT M_f) = {mi_iou:.2f}",
                 f"Step 2 goal: {'success' if ier[k]['success'] else 'FAIL'}",
                 f"GT-M_f goal: {'success' if gt[k]['success'] else 'FAIL'}"] + ([notes[k]] if k in notes else [])
        for li, t in enumerate(lines):
            words, cur, wrapped = t.split(" "), "", []
            for w in words:
                if d.textlength(cur + " " + w, font=fs) > text_w - 2 * pad and cur:
                    wrapped.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            wrapped.append(cur)
            lines[li] = wrapped
        yy = y + 2
        for li, wrapped in enumerate(lines):
            for t in wrapped:
                col = (180, 0, 0) if "FAIL" in t else ((0, 120, 0) if "success" in t else "black")
                col = (70, 70, 160) if li == 6 else col
                d.text((pad, yy), t, font=fb if li == 1 else (fn if li == 6 else fs), fill=col)
                yy += 15 if li == 6 else 17
        cells = []
        for j, im in enumerate(ims):
            canvas.paste(im, (text_w + pad + j * (CELL + pad), y))
            name = f"row{k}_{j}_{COLS[j].lower().replace(' ', '_').replace('-', '')}.png"
            im.save(f"{img_dir}/{name}")
            cells.append(f'<img src="img/{name}" width="140">')
        md_rows.append(f"| **{r['task'].replace('_', ' ')}**<br>row {k}<br>\"{r['instruction_used']}\"<br>"
                       f"IoU {mi_iou:.2f}<br>Step 2: {'✅' if ier[k]['success'] else '❌'} · GT M_f: "
                       f"{'✅' if gt[k]['success'] else '❌'}" + (f"<br><i>{notes[k]}</i>" if k in notes else "")
                       + " | " + " | ".join(cells) + " |")
    canvas.save(out_png)
    return canvas, md_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="", help="Comma-separated HF test rows for table A (GT M_f succeeded, Step 2 failed).")
    p.add_argument("--b", default="", help="Comma-separated HF test rows for table B (Step 2 succeeded, GT M_f failed).")
    p.add_argument("--candidates", type=int, default=0, help="Instead: contact sheets with this many rows per table.")
    p.add_argument("--notes", default=None, help="JSON {row: one-line observation} shown under each row's labels.")
    p.add_argument("--out", default=f"{R}/final_mask/mask_examples")
    args = p.parse_args()
    img_dir = f"{args.out}/img"
    os.makedirs(img_dir, exist_ok=True)
    test = pq.read_table(glob.glob(f"{R}/calvin/hf_dataset/data/test-*.parquet")[0],
                         columns=["id", "original_image", "edited_image"]).to_pylist()
    ier, gt = load("sge_goal_union_ier"), load("sge_goal_union_gtmf")
    both = [k for k in ier if k in gt and not ier[k]["skipped"] and not gt[k]["skipped"]]
    A = [k for k in both if gt[k]["success"] and not ier[k]["success"]]
    B = [k for k in both if ier[k]["success"] and not gt[k]["success"]]
    n_ier = sum(ier[k]["success"] for k in both) / len(both) * 100
    n_gt = sum(gt[k]["success"] for k in both) / len(both) * 100
    sub = (f"{len(both)} CALVIN test rows, one rollout each: Step 2 M_f {n_ier:.2f}% vs ground-truth M_f {n_gt:.2f}% "
           f"success. Rows where only GT M_f succeeds: {len(A)}; only Step 2 succeeds: {len(B)}.")
    if args.candidates:
        rng = np.random.default_rng(0)
        for name, pool in (("A", A), ("B", B)):
            pick = sorted(rng.choice(pool, size=min(args.candidates, len(pool)), replace=False).tolist())
            page(f"Candidates {name}", sub, pick, test, ier, gt, f"{args.out}/candidates_{name}.png", img_dir)
            print(name, pick)
        return
    a, b = [int(x) for x in args.a.split(",") if x], [int(x) for x in args.b.split(",") if x]
    assert all(k in A for k in a) and all(k in B for k in b), "row not in the right group"
    notes = {int(k): v for k, v in json.load(open(args.notes)).items()} if args.notes else {}
    pa, ma = page("A. Ground-truth M_f succeeded, Step 2 M_f failed", sub, a, test, ier, gt,
                  f"{args.out}/table_A.png", img_dir, notes)
    pb, mb = page("B. Step 2 M_f succeeded, ground-truth M_f failed", sub, b, test, ier, gt,
                  f"{args.out}/table_B.png", img_dir, notes)
    pa.save(f"{args.out}/mask_examples.pdf", save_all=True, append_images=[pb], resolution=110)
    hdr = "| Task | " + " | ".join(COLS) + " |\n|" + "---|" * (len(COLS) + 1)
    with open(f"{args.out}/mask_examples.md", "w") as f:
        f.write("# Step 2 vs ground-truth final masks: rollout examples\n\n")
        f.write(f"{sub}\n\nRef pipeline: learned `M_i` → Step 2 `M_f` (released FLUX-Kontext LoRA) → Step 3 goal image → "
                "frozen GR-MG policy (run `sge_goal_union_ier`). GT run (`sge_goal_union_gtmf`): identical except `M_f` is "
                "the dataset's ground-truth final mask. Masks are drawn in red over the initial image; the last column "
                "is the dataset's real final frame, for reference. IoU = IoU(Step 2 `M_f`, ground-truth `M_f`).\n\n")
        f.write("## A. Ground-truth `M_f` succeeded, Step 2 `M_f` failed\n\n" + hdr + "\n" + "\n".join(ma) + "\n\n")
        f.write("## B. Step 2 `M_f` succeeded, ground-truth `M_f` failed\n\n" + hdr + "\n" + "\n".join(mb) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
