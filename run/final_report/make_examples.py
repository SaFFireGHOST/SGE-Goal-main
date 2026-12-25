"""Before/after example figure for the final report: start image, goal with the released final mask, goal with the
learned predictor, recorded end frame. Rows are HF test rows; success is on the corrected (v2) mapping.
  python run/final_report/make_examples.py <out.png> <row> [<row> ...]"""
import glob, io, json, sys
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
R = "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run"
F = "/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf"
def res(m):
    d = {}
    for f in glob.glob(f"{R}/eval_v2/{m}/per_sample*.jsonl"):
        for l in open(f):
            r = json.loads(l); d[r["hf_row"]] = r
    return d
out, rows = sys.argv[1], [int(x) for x in sys.argv[2:]]
test = pq.read_table(glob.glob(f"{R}/calvin/hf_dataset/data/test-*.parquet")[0], columns=["edited_image"]).to_pylist()
A, B, G = res("sge_goal_union_ier"), res("sge_goal_union_mfpred"), res("ground_truth")
S, P, H0, H = 300, 14, 46, 34
W = 4 * S + 5 * P
im = Image.new("RGB", (W, H0 + len(rows) * (S + H + 30) + P), "white"); d = ImageDraw.Draw(im)
fb, fr = ImageFont.truetype(F % "-Bold", 17), ImageFont.truetype(F % "", 17)
for j, t in enumerate(["Start image", "Goal: released final mask", "Goal: learned final mask", "Recorded end frame"]):
    d.text((P + j * (S + P), 14), t, font=fb, fill="black")
for i, k in enumerate(rows):
    y = H0 + i * (S + H + 30)
    e = f"{R}/CALVIN-EVALS/%s/calvin_abcd_test_data/{k+1}/"
    ims = [e % "sge_goal_union_ier" + "original_image.png", e % "sge_goal_union_ier" + "edited_image.jpg", e % "sge_goal_union_mfpred" + "edited_image.jpg"]
    ims = [Image.open(p) for p in ims] + [Image.open(io.BytesIO(test[k]["edited_image"]["bytes"]))]
    d.text((P, y), f"“{B[k]['instruction_used']}”", font=fr, fill="black")
    for j, m in enumerate(ims):
        x = P + j * (S + P)
        im.paste(m.convert("RGB").resize((S, S), Image.LANCZOS), (x, y + 26))
        s = [None, A[k]["success"], B[k]["success"], G[k]["success"]][j]
        if s is not None:
            d.text((x, y + 26 + S + 4), "robot succeeded" if s else "robot failed", font=fr, fill="#1a7f37" if s else "#c62828")
im.save(out)
