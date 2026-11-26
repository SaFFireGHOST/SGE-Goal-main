"""Start-image colour rule for colour-free push_into_drawer instructions.
Inputs available at test time: the start image (rgb_static, 200x200) and the robot's proprioception (robot_obs:
tcp position, gripper width), which the policy also receives. No future information, no simulator object state.
  1. blocks = colours with >= 30 pixels (same thresholds as the ambiguity analysis);
  2. drop blocks in the drawer: centroid back-projected onto the table plane (z = 0.46) lies in front of the
     table edge (Y < -0.20 m);
  3. drop a block held by the gripper: gripper closed (width < 0.06 m) and block centroid within 12 px of the
     projected tcp;
  4. drop stacked blocks: if block A appears above block B and A back-projected at z = 0.51 (one block higher)
     lands within 2.5 cm of B back-projected at z = 0.46, A is dropped (it sits on B, not on the table);
  5. pick the remaining block nearest the projected tcp (pixels). None left -> instruction unchanged.
Thresholds were set on CALVIN-D validation frames outside every test window (calib.py). On 1,225 such frames with
>= 2 blocks visible (1,082 with a block that satisfies push_into_drawer's precondition), the rule picks a valid block
in 1,047, an invalid one in 31, and none in 147 (no valid block in 140 of them)."""
import numpy as np
LF = np.array([2.871459009488717, -2.166602199425597, 2.555159848480571]); LA = np.array([-0.026242351159453392, -0.0302329882979393, 0.3920000493526459]); UP = np.array([0.4041403970338857, 0.22629790978217404, 0.8862616969685161])
F = (LA - LF) / np.linalg.norm(LA - LF); RT = np.cross(F, UP); RT /= np.linalg.norm(RT); U = np.cross(RT, F); FOC = 100 / np.tan(np.deg2rad(5))
DRAWER_Y, HELD_W, HELD_PX, MIN_PX, STACK_D = -0.20, 0.06, 12.0, 30, 0.025
def proj(p):
    v = np.asarray(p, float) - LF; z = v @ F
    return np.array([100 + FOC * (v @ RT) / z, 100 - FOC * (v @ U) / z])
def back(u, v, z0=0.46):
    d = F + (u - 100) / FOC * RT - (v - 100) / FOC * U; t = (z0 - LF[2]) / d[2]; return LF + t * d
def cmask(a):
    a = np.asarray(a).astype(int); r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return {"red": (r > 150) & (g < 70) & (b < 70), "blue": (b > 120) & (r < 70) & (g < 70), "pink": (r > 150) & (b > 120) & (g < 90)}
def choose(img200, robot_obs):
    """img200: (200,200,3) uint8 static image; robot_obs: 15-vector. Returns (colour or None, per-block info)."""
    tp = proj(robot_obs[:3]); gw = float(robot_obs[6]); info = {}
    for c, m in cmask(img200).items():
        if m.sum() < MIN_PX: continue
        yy, xx = np.nonzero(m); cu, cv = xx.mean(), yy.mean(); X = back(cu, cv)
        dpx = float(np.hypot(cu - tp[0], cv - tp[1]))
        info[c] = dict(px=int(m.sum()), dpx=round(dpx, 1), Y=round(float(X[1]), 3),
                       in_drawer=bool(X[1] < DRAWER_Y), held=bool(gw < HELD_W and dpx < HELD_PX), stacked=False, cu=cu, cv=cv)
    for a in info:
        for b in info:
            if a != b and info[a]["cv"] < info[b]["cv"]:
                d = np.linalg.norm(back(info[a]["cu"], info[a]["cv"], 0.51)[:2] - back(info[b]["cu"], info[b]["cv"], 0.46)[:2])
                if d < STACK_D: info[a]["stacked"] = True
    for d in info.values(): d["cu"], d["cv"] = round(float(d["cu"]), 1), round(float(d["cv"]), 1)
    ok = [c for c, d in info.items() if not (d["in_drawer"] or d["held"] or d["stacked"])]
    return (min(ok, key=lambda c: info[c]["dpx"]) if ok else None), info
