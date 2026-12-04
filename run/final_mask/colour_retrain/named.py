"""Shared colour-naming rewrite for colour-free block instructions (training relabel and test-time rule).
For push_into_drawer it reproduces the test-time rewrite of run_pid_v2_rule.sh exactly when no adjective is present."""
import re
PAT = re.compile(r"\b(the|an|a) ((?:grasped|stacked|top) )?(object|block)\b")
TEMPLATE = {
    "push into drawer": "push the {c} block into the drawer",
    "place in drawer": "place the {c} block in the drawer",
    "place in slider": "place the {c} block in the slider",
    "stack": "stack the {c} block on top of another block",
    "unstack": "take the {c} block off the stack",
}


def rewrite(ins, c, fam):
    m = PAT.search(ins)
    if m:
        return ins[:m.start()] + f"the {m.group(2) or ''}{c} block" + ins[m.end():]
    return TEMPLATE[fam].format(c=c)
