"""Candidate colour rules for colour-free push_into_drawer instructions; all use only the start image and robot_obs.
Each takes the per-block info from rule.choose() (px, dpx = pixel distance to projected tcp, Y = back-projected Y on
the table plane, in_drawer, held, stacked) and returns a colour or None."""
import numpy as np
def _near(info, keep):
    ok = [c for c, d in info.items() if keep(d)]
    return min(ok, key=lambda c: info[c]["dpx"]) if ok else None
RULES = {
    "nearest gripper": lambda info: _near(info, lambda d: True),
    "nearest gripper, not in drawer": lambda info: _near(info, lambda d: not d["in_drawer"]),
    "nearest gripper, not in drawer/held": lambda info: _near(info, lambda d: not (d["in_drawer"] or d["held"])),
    "nearest gripper, not in drawer/held/stacked (chosen)": lambda info: _near(info, lambda d: not (d["in_drawer"] or d["held"] or d["stacked"])),
    "nearest drawer, not in drawer/held/stacked": lambda info: (lambda ok: min(ok, key=lambda c: info[c]["Y"]) if ok else None)(
        [c for c, d in info.items() if not (d["in_drawer"] or d["held"] or d["stacked"])]),
    "largest visible block": lambda info: max(info, key=lambda c: info[c]["px"]) if info else None,
}
# "random visible block" is scored as the expectation over all visible blocks (uniform choice), not one draw.
