"""Shared data for the failure-case report (run/report_failure_cases/). v2 mapping, one rollout per row.
Methods (all share the same learned EVF-SAM M_i and the released Step 3; only M_f differs, except `real`):
  ours  = deterministic M_f predictor + test-time colour rule on the 43 push_into_drawer rows (CL1 86.66)
  gtmf  = ground-truth M_f
  flux  = released FLUX-Kontext Step 2 M_f (Ref, sge_goal_union_ier)
  real  = the dataset's real goal frame (no generation)"""
import glob, io, json, os
import numpy as np, pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

REPO = "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main"; R = f"{REPO}/run"; EV = f"{R}/CALVIN-EVALS"
OUT = f"{R}/report_failure_cases"
RUNS = {"ours": "sge_goal_union_mfpred_colourrule", "gtmf": "sge_goal_union_gtmf", "flux": "sge_goal_union_ier",
        "real": "ground_truth", "ours_nocolour": "sge_goal_union_mfpred"}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"; FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def load(run):
    d = {}
    for f in glob.glob(f"{R}/eval_v2/{run}/per_sample_*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if not r.get("skipped"): d[r["hf_row"]] = r
    return d


def results():
    res = {k: load(v) for k, v in RUNS.items()}
    rows = sorted(set.intersection(*[set(d) for d in res.values()]))
    assert len(rows) == 1087
    succ = {k: {i: bool(res[k][i]["success"]) for i in rows} for k in res}
    meta = {i: dict(task=res["gtmf"][i]["task"], instr=res["gtmf"][i]["instruction_used"]) for i in rows}
    return rows, succ, meta


PUSH = {int(k): v for k, v in json.load(open(f"{R}/final_mask/pid_v2_rule_instructions.json")).items()}


def folders(i):
    f = i + 1
    ours = f"{EV}/pid_v2_rule/calvin_abcd_test_data/{f}" if i in PUSH else f"{EV}/sge_goal_union_mfpred/calvin_abcd_test_data/{f}"
    return dict(ours=ours, gtmf=f"{EV}/sge_goal_union_gtmf/calvin_abcd_test_data/{f}",
                flux=f"{EV}/sge_goal_union_ier/calvin_abcd_test_data/{f}")


def find(d, stem):
    for e in (".png", ".jpg"):
        if os.path.exists(f"{d}/{stem}{e}"): return f"{d}/{stem}{e}"
    raise FileNotFoundError(f"{d}/{stem}")


def mask(p, size):
    m = Image.open(p).convert("L")
    if m.size != size: m = m.resize(size, Image.NEAREST)
    return np.asarray(m) > 127


def iou(a, b): return float((a & b).sum() / max((a | b).sum(), 1))


def overlay(img, m):
    a = np.asarray(img.convert("RGB")).astype(float)
    a[m] = 0.45 * a[m] + 0.55 * np.array([255, 0, 0])
    sm = np.asarray(Image.fromarray(m).resize((m.shape[1] // 2, m.shape[0] // 2)).resize(m.shape[::-1]))
    a[m ^ sm] = [255, 0, 0]
    return Image.fromarray(a.astype(np.uint8))


_TEST = None


def test_rows():
    global _TEST
    if _TEST is None:
        _TEST = pq.read_table(sorted(glob.glob(f"{R}/calvin/hf_dataset/data/test-*.parquet")),
                              columns=["original_image", "edited_image"]).to_pylist()
    return _TEST


CELL, PADX, BORDER = 170, 6, 6
COLS = ["Start image", "M_i (shared)", "Ours: M_f", "Ours: goal", "GT M_f", "Goal from GT M_f", "FLUX: M_f",
        "FLUX: goal", "Real goal frame"]


def strip(i, succ, path):
    """One example as a row of 9 cells. Goal cells get a green (success) or red (failure) frame."""
    fo = folders(i)
    init = Image.open(f"{fo['gtmf']}/original_image.png").convert("RGB")
    size = init.size
    mi = mask(find(fo["gtmf"], "initial_edit_region_mask"), size)
    m = {k: mask(find(fo[k], "final_edit_region_mask"), size) for k in fo}
    goal = {k: Image.open(f"{fo[k]}/edited_image.jpg").convert("RGB") for k in fo}
    real = Image.open(io.BytesIO(test_rows()[i]["edited_image"]["bytes"])).convert("RGB")
    cells = [(init, None), (overlay(init, mi), None), (overlay(init, m["ours"]), None), (goal["ours"], succ["ours"][i]),
             (overlay(init, m["gtmf"]), None), (goal["gtmf"], succ["gtmf"][i]), (overlay(init, m["flux"]), None),
             (goal["flux"], succ["flux"][i]), (real, succ["real"][i])]
    S = CELL + 2 * BORDER + PADX
    W = len(cells) * S - PADX
    canvas = Image.new("RGB", (W, CELL + 2 * BORDER), "white"); d = ImageDraw.Draw(canvas)
    for j, (im, ok) in enumerate(cells):
        x = j * S
        if ok is not None:
            d.rectangle([x, 0, x + CELL + 2 * BORDER - 1, CELL + 2 * BORDER - 1], fill=(0, 150, 0) if ok else (210, 0, 0))
        canvas.paste(im.resize((CELL, CELL)), (x + BORDER, BORDER))
    canvas.save(path)
    gt = m["gtmf"]
    return dict(iou_ours=iou(m["ours"], gt), iou_flux=iou(m["flux"], gt), area_ours=float(m["ours"].mean()),
                area_gt=float(gt.mean()), area_flux=float(m["flux"].mean()))


def header(path):
    f = ImageFont.truetype(FONT_B, 17)
    S = CELL + 2 * BORDER + PADX
    W = len(COLS) * S - PADX
    canvas = Image.new("RGB", (W, 30), "white"); d = ImageDraw.Draw(canvas)
    for j, c in enumerate(COLS):
        x = j * S + BORDER + (CELL - d.textlength(c, font=f)) / 2
        d.text((x, 5), c, font=f, fill="black")
    canvas.save(path)
