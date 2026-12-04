"""Image sheet: 48 random named train rows (8 per family-ish), original | goal, with the named instruction."""
import json, glob, io, random, pyarrow.parquet as pq
from PIL import Image, ImageDraw
D = "run/final_mask/colour_retrain"
amb = {o["id"]: o for o in json.load(open("run/final_mask/ambiguous_train.json"))["train"]}
named = json.load(open(f"{D}/named_train.json"))
ids = random.Random(0).sample(sorted(named), 48)
t = pq.read_table(sorted(glob.glob("run/calvin/hf_dataset/data/train-*.parquet")), columns=["id", "original_image", "edited_image"])
idx = {x: k for k, x in enumerate(t.column("id").to_pylist())}
W, H = 2 * 160 + 10, 160 + 34
sheet = Image.new("RGB", (6 * W, 8 * H), "white"); dr = ImageDraw.Draw(sheet)
for n, i in enumerate(ids):
    r = t.slice(idx[i], 1).to_pylist()[0]
    x, y = (n % 6) * W, (n // 6) * H
    for k, c in enumerate(["original_image", "edited_image"]):
        sheet.paste(Image.open(io.BytesIO(r[c]["bytes"])).convert("RGB").resize((160, 160)), (x + k * 160, y))
    s = named[i]; dr.text((x + 2, y + 161), s[:52], fill="black"); dr.text((x + 2, y + 172), s[52:104], fill="black")
    dr.text((x + 2, y + 183), f"[{amb[i]['fam']}] moved={amb[i]['moved']}", fill="blue")
sheet.save(f"{D}/relabel_sheet.png"); print("saved")
