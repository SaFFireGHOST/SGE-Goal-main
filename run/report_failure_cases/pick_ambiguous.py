"""Figure for the report section on colour-free instructions: start images with their instruction and the block
colours the rule sees. One colour-free row per task family (counted among the 171), plus two rows the rule does not
count (a colour is named; or a colour-free instruction with only one block visible). Same detection as
run/final_mask/count_ambiguous_train.py. Writes strips/amb_examples.png and amb_examples.json."""
import io, json, random, re, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/home/sgeextn/SGE-Goal-Cleaned/SGE-Goal-main/run/report_failure_cases")
from data import *
COL = re.compile(r"\b(red|blue|pink)\b"); OBJ = re.compile(r"\b(block|blocks|object|objects|cube|one|tower|stack)\b")
NONBLOCK = re.compile(r"\b(light|led|lamp|button|switch|lightbulb|bulb)\b")
def colmasks(img):
    a = np.asarray(img.convert("RGB")).astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return {"red": (r > 150) & (g < 70) & (b < 70), "blue": (b > 120) & (r < 70) & (g < 70), "pink": (r > 150) & (b > 120) & (g < 90)}
rows, succ, meta = results()
amb = {o["i"]: o for o in json.load(open(f"{R}/final_mask/ambiguous_train.json"))["test"]}
te = test_rows()
def vis(i):
    m = colmasks(Image.open(io.BytesIO(te[i]["original_image"]["bytes"])))
    return sorted(c for c, x in m.items() if x.sum() >= 30)
rng = random.Random(1)
pick = []
for fam in ["push into drawer", "place in drawer", "stack", "unstack", "place in slider"]:
    pool = sorted(i for i, o in amb.items() if o["fam"] == fam); pick.append((rng.choice(pool), "counted"))
named = [i for i in rows if COL.search(meta[i]["instr"].lower()) and len(vis(i)) >= 2]
one = [i for i in rows if not COL.search(meta[i]["instr"].lower()) and OBJ.search(meta[i]["instr"].lower())
       and not NONBLOCK.search(meta[i]["instr"].lower()) and len(vis(i)) < 2]
print("colour named with >=2 blocks:", len(named), "| colour-free block instruction with <2 blocks:", len(one))
pick.append((rng.choice(named), "names a colour"))
if one: pick.append((rng.choice(one), "one block visible"))
F = ImageFont.truetype(FONT, 15); FB = ImageFont.truetype(FONT_B, 15)
CW, TH = 230, 114
NC = 4
canvas = Image.new("RGB", (NC * (CW + 14), 2 * (CW + TH + 10)), "white"); d = ImageDraw.Draw(canvas)
info = []
for k, (i, kind) in enumerate(pick):
    x, y0 = (k % NC) * (CW + 14), (k // NC) * (CW + TH + 10)
    canvas.paste(Image.open(io.BytesIO(te[i]["original_image"]["bytes"])).convert("RGB").resize((CW, CW)), (x, y0))
    ins = f"\"{meta[i]['instr']}\""; lines, cur = [], ""
    for w in ins.split():
        if d.textlength(cur + " " + w, font=F) > CW and cur: lines.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    lines.append(cur)
    lab = {"counted": "counted (colour-free)", "names a colour": "not counted: has colour",
           "one block visible": "not counted: 1 block"}[kind]
    d.text((x, y0 + CW + 3), f"{meta[i]['task']}", font=FB, fill="black")
    y = y0 + CW + 22
    for l in lines[:3]: d.text((x, y), l, font=F, fill="black"); y += 18
    v = vis(i)
    col = (0, 110, 0) if kind == "counted" else (150, 0, 0)
    d.text((x, y0 + CW + TH - 40), f"blocks seen: {', '.join(v)}", font=F, fill=(60, 60, 60))
    d.text((x, y0 + CW + TH - 20), lab, font=FB, fill=col)
    info.append(dict(row=i, task=meta[i]["task"], instr=meta[i]["instr"], visible=v, kind=kind))
    print(info[-1])
canvas.save(f"{OUT}/strips/amb_examples.png")
json.dump(info, open(f"{OUT}/amb_examples.json", "w"), indent=1)
