"""Calibrate the start-image colour rule on CALVIN-D validation frames that lie OUTSIDE every test row's window.
Checks (1) the static-camera projection of 3D points (block positions, gripper tcp) against block colour centroids,
(2) image features for 'block in drawer' and 'block held by the gripper' against simulator labels."""
import json, sys, numpy as np
sys.path.insert(0, "run/pydeps_h5"); import h5py
D = "run/calvin/d_val"; R = "run"
ids = np.load(f"{D}/frame_ids.npy"); RO = np.load(f"{D}/robot_obs.npy"); SO = np.load(f"{D}/scene_obs.npy")
mp = json.load(open(f"{R}/eval_inputs/hf_calvin_mapping_v2.json"))["matches"]
bad = np.zeros(len(ids), bool); pos = {int(f): i for i, f in enumerate(ids)}
for m in mp:
    for f in range(m["start_frame"] - 300, m["end_frame"] + 300):
        if f in pos: bad[pos[f]] = True
cand = np.where(~bad)[0]; print("frames outside test windows:", len(cand), "of", len(ids))
LF = np.array([2.871459009488717, -2.166602199425597, 2.555159848480571]); LA = np.array([-0.026242351159453392, -0.0302329882979393, 0.3920000493526459]); UP = np.array([0.4041403970338857, 0.22629790978217404, 0.8862616969685161])
f_ = (LA - LF) / np.linalg.norm(LA - LF); r_ = np.cross(f_, UP); r_ /= np.linalg.norm(r_); u_ = np.cross(r_, f_)
FOC = 100 / np.tan(np.deg2rad(10) / 2)
def proj(p):
    v = np.asarray(p) - LF; z = v @ f_
    return np.stack([100 + FOC * (v @ r_) / z, 100 - FOC * (v @ u_) / z], -1)
def cmask(a):
    a = a.astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return {"red": (r > 150) & (g < 70) & (b < 70), "blue": (b > 120) & (r < 70) & (g < 70), "pink": (r > 150) & (b > 120) & (g < 90)}
h5 = h5py.File(f"{D}/h5_task_D_D/validation/validation_0000000.h5", "r")
rng = np.random.default_rng(0); pick = np.sort(rng.choice(cand, 1500, replace=False))
rows = []
for k in pick:
    f = int(ids[k]); img = h5[f"episode_{f:07d}"]["rgb_static"][()]
    cm = cmask(img); tcp = RO[k, :3]; tp = proj(tcp); gw = float(RO[k, 6])
    for j, c in enumerate(["red", "blue", "pink"]):
        p3 = SO[k, 6 + 6 * j:9 + 6 * j]; m = cm[c]
        if m.sum() < 30: continue
        yy, xx = np.nonzero(m); cen = np.array([xx.mean(), yy.mean()])
        rows.append(dict(f=f, c=c, px=int(m.sum()), cu=float(cen[0]), cv=float(cen[1]), pu=float(proj(p3)[0]), pv=float(proj(p3)[1]),
                         z=float(p3[2]), d3=float(np.linalg.norm(p3 - tcp)), dpix=float(np.linalg.norm(cen - tp)), gw=gw, drawer=float(SO[k, 1])))
json.dump(rows, open(f"{R}/final_mask/colour_rule/calib_rows.json", "w"))
a = lambda k: np.array([r[k] for r in rows])
err = np.hypot(a("cu") - a("pu"), a("cv") - a("pv")); print(f"blocks seen: {len(rows)}; projection error (px): median {np.median(err):.1f} p90 {np.quantile(err, .9):.1f}")
z = a("z"); print("block z quantiles:", np.round(np.quantile(z, [0, .05, .25, .5, .75, .95, 1]), 3))
print("z histogram:", np.histogram(z, bins=[0, .40, .43, .455, .465, .48, .52, 1])[0])
