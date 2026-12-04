"""Step 2: write report.tex from stats.json + the notes below, and compile report.pdf (pdflatex, twice).
Run pick_examples.py first (it writes stats.json and strips/)."""
import json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(f"{HERE}/stats.json"))
EX = {int(k): v for k, v in s["examples"].items()}
C = s["cats"]
N = s["n"]

# ------------------------------------------------------------------ chosen examples and notes (checked by eye)
CHOSEN = {
    "A_gtmf_only": [
        (883, "Our mask covers only the arm, so the goal moves the arm but leaves the blue block where it was. "
              "The ground-truth mask also marks the block's new place, and that goal shows the block pushed right."),
        (111, "Our mask stays on the arm and the block's current place; the goal shows the gripper at the block but "
              "the block still on the table. From the ground-truth mask the block is lifted."),
        (771, "Colour-free instruction; the rule named the blue block. Our mask misses the drawer, where the block "
              "ends up: Step 3 erases the blue block from the table but does not draw it in the drawer."),
        (96, "Our goal does not clearly show the drawer closed; the goal from the ground-truth mask does."),
        (227, "Our mask is a blob on the table in front of the drawer. Step 3 removes the pink block from the "
              "gripper and draws it nowhere; from the ground-truth mask it sits in the drawer."),
    ],
    "B_both_fail": [
        (462, "All four goals fail, the real end frame included: this start state is hard for the policy, whatever "
              "the goal."),
        (345, "Same: the real end frame fails too."),
        (298, "Our mask and the ground-truth mask are almost the same (IoU 0.86), and both goals fail; Step 3 paints "
              "a spurious blue block in our goal. Only FLUX's goal (arm pulled back) succeeds."),
        (783, "Colour-free push into the drawer. Our goal keeps the blue block in the gripper instead of in the "
              "drawer; the goal from the ground-truth mask fails as well. The real frame succeeds."),
        (76, "Only FLUX's goal succeeds; the real end frame fails, so the policy is weak from this start state."),
    ],
    "C_ours_only": [
        (972, "The ground-truth mask misses the pink block, so Step 3 erases it. Our mask covers the block's path "
              "and the goal shows it pushed right."),
        (436, "The ground-truth mask covers most of the desk (a noisy label); the goal from it repaints a large area "
              "and the arm disappears. Our mask is tight around the arm."),
        (380, "Again a ground-truth mask that covers most of the desk; ours is tight and succeeds."),
        (958, "The goal from the ground-truth mask renders the blocks faded; ours keeps them."),
        (129, "The goal from the ground-truth mask leaves the block on the table; ours keeps it in the gripper on "
              "the way to the slider."),
    ],
    "D_ours_not_flux": [
        (91, "FLUX's mask stays on the drawer front at its open position (close to M_i), and its goal still shows "
             "the drawer open. Ours shows the drawer closed."),
        (243, "FLUX's mask is scattered fragments; its goal leaves the arm in the middle with a dark artefact. Our "
              "mask follows the arm up to the switch."),
        (130, "FLUX's mask is fragments on the table; its goal drops the block on the table. Ours keeps the block "
              "in the gripper towards the slider."),
        (791, "Colour-free push into the drawer (rule: pink). FLUX's goal adds a red block that is not in the scene; "
              "ours moves the pink block to the drawer."),
        (458, "FLUX's goal pulls the arm back to the left, away from the blocks; ours keeps the arm over the target "
              "block."),
    ],
    "E_flux_not_ours": [
        (882, "Our goal changes the arm only and leaves the blue block in place; FLUX's goal and the ground-truth "
              "goal move the block."),
        (305, "Our mask covers the arm but not the sliding door, so the door is not moved in our goal."),
        (519, "Our goal shows the gripper at the pink block, which is still on the table."),
        (781, "Colour-free push (rule: blue, which is correct). Our goal moves the pink block instead and the blue "
              "one disappears."),
        (75, "Our mask is a blob on the table; Step 3 removes the red block from the gripper and draws it nowhere."),
    ],
}
TITLES = {
    "A_gtmf_only": "Goal from the ground-truth mask succeeds, ours fails",
    "B_both_fail": "Both fail (ours and the goal from the ground-truth mask)",
    "C_ours_only": "Ours succeeds, the goal from the ground-truth mask fails",
    "D_ours_not_flux": "Ours succeeds, FLUX fails",
    "E_flux_not_ours": "FLUX succeeds, ours fails",
}


def tex(t):
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("$", r"\$"),
                 ("{", r"\{"), ("}", r"\}"), ("M_i", r"$M_i$"), ("M_f", r"$M_f$")]:
        if a in ("M_i", "M_f"):
            t = t.replace(a.replace("_", r"\_"), b)
        else:
            t = t.replace(a, b)
    return t


def task(t): return r"\texttt{" + t.replace("_", r"\_") + "}"


def p2(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def ptex(p):
    if p >= 0.01: return f"{p:.2f}"
    e = int(math.floor(math.log10(p)))
    return f"{p / 10 ** e:.0f}\\times10^{{{e}}}"


r = s["rate"]; ca = s["clean_amb"]
sys.path.insert(0, HERE)
from data import results, PUSH, R as RUN  # noqa: E402
_rows, _succ, _meta = results()
_amb = json.load(open(f"{RUN}/final_mask/ambiguous_train.json"))["test"]
AMB = {}
for _o in _amb:
    AMB.setdefault(_meta[_o["i"]]["task"], []).append(_o["i"])


def amb_table():
    out, tot = [], {k: 0 for k in ("n", "named", "ours_nocolour", "ours", "gtmf", "real")}
    for t, ii in sorted(AMB.items(), key=lambda x: -len(x[1])):
        c = {k: sum(_succ[k][i] for i in ii) for k in ("ours_nocolour", "ours", "gtmf", "real")}
        c["n"], c["named"] = len(ii), sum(i in PUSH and PUSH[i][0] is not None for i in ii)
        for k in tot: tot[k] += c[k]
        out.append(f"{task(t)} & {c['n']} & {c['named'] or '--'} & {c['ours_nocolour']} & {c['ours']} & {c['gtmf']} & "
                   f"{c['real']} & {(c['ours'] - c['gtmf']) or 0:+d} \\\\".replace("+0 ", "0 "))
    out.append("\\midrule\n\\textbf{Total} & " + f"{tot['n']} & {tot['named']} & {tot['ours_nocolour']} & "
               f"\\textbf{{{tot['ours']}}} & \\textbf{{{tot['gtmf']}}} & {tot['real']} & {tot['ours'] - tot['gtmf']:+d} \\\\")
    return "\n".join(out)
A, B, Cc, D, E = (C[k]["n"] for k in TITLES)

# --------------------------------------------------------------------------------------------- category pages
def cat_table():
    rows = []
    for k, t in TITLES.items():
        c = C[k]
        top = "; ".join(f"{task(a)} ({b})" for a, b in c["tasks"][:3])
        rows.append(f"{t} & {c['n']} & {c['real_ok']} ({100 * c['real_ok'] / c['n']:.0f}\\%) & "
                    f"{c['amb']} ({100 * c['amb'] / c['n']:.0f}\\%) & {top} \\\\")
    return "\n".join(rows)


def example_pages():
    out = []
    for k, t in TITLES.items():
        out.append(r"\begin{landscape}" "\n" r"\subsection*{" + t + f" (examples; {C[k]['n']} rows in total)" + "}\n"
                   r"\vspace{-2mm}\noindent\includegraphics[width=0.84\linewidth]{strips/header.png}\par" "\n")
        for i, note in CHOSEN[k]:
            e = EX[i]
            assert i in C[k]["candidates"], (k, i)
            instr = f"``{tex(e['instr'])}''"
            if e["ours_instr"] != e["instr"]:
                instr += f" \\;$\\to$ masks got ``{tex(e['ours_instr'])}''"
            out.append(
                r"\noindent\begin{minipage}{\linewidth}\footnotesize\textbf{Row " + str(i) + "} \\; " + task(e["task"])
                + r" \; " + instr + r" \hfill IoU with GT $M_f$: ours " + f"{e['iou_ours']:.2f}, FLUX {e['iou_flux']:.2f}"
                + r"\\ \textcolor{notecol}{" + tex(note) + r"}\\[0.5mm]"
                + r"\includegraphics[width=0.84\linewidth]{strips/row" + str(i) + r".png}\end{minipage}\par\vspace{1mm}" "\n")
        out.append(r"\end{landscape}" "\n")
    return "\n".join(out)


COL = json.load(open(f"{HERE}/colour.json"))
SHAPE = json.load(open(f"{HERE}/mask_shape.json"))["summary"]
CNOTES = {
    771: "With the colour named, our mask shrinks to the arm; nothing marks the drawer, where the blue block should end "
         "up. Step 3 removes the blue block from the table and draws it nowhere. The ground-truth mask has a separate "
         "piece in the drawer, and that goal shows the block there.",
    779: "Without the colour, the mask hedges down towards the drawer and Step 3 drops the pink block there. With the "
         "colour the mask is arm-only and the goal keeps the blue block at the gripper instead of in the drawer.",
    785: "Same pattern: an arm-only mask with the colour named, and a goal that keeps the blue block at the gripper.",
    788: "The ground-truth mask has a separate piece in the drawer, next to the blue block already there. Neither of "
         "our masks marks the drawer, and neither goal puts the pink block into it.",
    795: "As 788: our masks never mark the drawer; the ground-truth mask does, as separate pieces.",
    773: "Without the colour, the mask has a tail down to the drawer front and Step 3 drops the held pink block there "
         "(the wrong block). With the colour the mask is arm-only, the goal changes little, and the rollout succeeds.",
    790: "The rule names pink although the blue block moved. The arm-only mask still gives a goal close to the start "
         "image, and the rollout succeeds.",
    791: "Without the colour, the tail towards the drawer makes Step 3 drop the pink block on the drawer front. With the "
         "colour the mask is arm-only and the rollout succeeds.",
    799: "Same: the tail of the colour-free mask moves a block into the drawer area; the arm-only mask does not.",
    800: "Same pattern.",
}
CTITLES = {"fail": f"Ours + colour rule still fails (5 of {COL['summary']['counts']['fail']})",
           "fixed": f"Fixed by the colour: ours (predictor only) fails, ours + colour rule succeeds (5 of {COL['summary']['counts']['fixed']})"}


def colour_pages():
    out = []
    for k, t in CTITLES.items():
        out.append(r"\begin{landscape}" "\n" r"\subsection*{" + t + "}\n"
                   r"\vspace{-2mm}\noindent\includegraphics[width=0.84\linewidth]{strips/c_header.png}\par" "\n")
        for i in COL["sets"][k]:
            e = COL["examples"][str(i)]
            rule = e["rule"] or "no pick"
            out.append(
                r"\noindent\begin{minipage}{\linewidth}\footnotesize\textbf{Row " + str(i) + r"} \; ``" + tex(e["instr"])
                + r"'' $\to$ ``" + tex(e["named"]) + f"'' (rule: {rule}; block that moved: {e['true']})"
                + r" \hfill IoU with GT $M_f$: " + f"no colour {e['iou0']:.2f}, + colour {e['iou1']:.2f}"
                + r"\\ \textcolor{notecol}{" + tex(CNOTES[i]) + r"}\\[0.5mm]"
                + r"\includegraphics[width=0.84\linewidth]{strips/c_row" + str(i) + r".png}\end{minipage}\par\vspace{1mm}" "\n")
        out.append(r"\end{landscape}" "\n")
    return "\n".join(out)


def shape_rows():
    cs = COL["summary"]["shape"]
    pct = lambda x: f"{100 * x:.0f}\\%"
    rows = [("Ground-truth \\Mf", cs["GT, all 43"]), ("Ours (predictor only)", cs["ours no colour, all 43"]),
            ("Ours + colour rule", cs["ours+colour, all 43"]),
            ("\\quad rows where it succeeds", cs["ours+colour, succeeds"]), ("\\quad rows where it fails", cs["ours+colour, fails"])]
    return "\n".join(f"{a} & {v['n']} & {pct(v['one_piece'])} & {pct(v['detached'])} & {pct(v['far_rec'])} \\\\" for a, v in rows)


def per_task_table():
    pt = s["per_task"]
    rows = []
    for t, c in sorted(pt.items(), key=lambda x: (x[1]["ours"] - x[1]["gtmf"], x[0])):
        d = c["ours"] - c["gtmf"]
        rows.append(f"{task(t)} & {c['n']} & {c['ours_nocolour']} & {c['ours']} & {c['gtmf']} & {c['flux']} & "
                    f"{c['real']} & {'+' if d > 0 else ''}{d} \\\\")
    return "\n".join(rows)


# ------------------------------------------------------------------------------------------------- document
doc = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.8cm]{geometry}
\usepackage{graphicx,booktabs,pdflscape,xcolor,caption,longtable,array,amsmath,float}
\usepackage[hidelinks]{hyperref}
\definecolor{notecol}{RGB}{40,40,140}
\let\olditemize\itemize\renewcommand{\itemize}{\olditemize\setlength{\itemsep}{1pt}\setlength{\topsep}{3pt}}
\captionsetup{font=small}
\newcommand{\Mi}{$M_i$}\newcommand{\Mf}{$M_f$}
\title{Predicting the final edit region (\Mf) for SGE-Goal on CALVIN:\\ success rates, failure cases, and the deterministic predictor}
\date{4 December 2026}
\author{}
\begin{document}
\maketitle
\vspace{-8mm}

\section*{Summary}
\begin{itemize}
\item SGE-Goal makes a goal image for a robot policy in three steps: where things are now (\Mi), where they will be
  (\Mf), and a generated goal image. We replace the released FLUX-Kontext Step~2 that predicts \Mf{} with a small
  \textbf{deterministic} mask predictor. Everything else (learned \Mi, released Step~3, frozen GR-MG policy) is unchanged.
\item On all """ + str(N) + r""" CALVIN test rows (one rollout each) the policy succeeds on \textbf{""" + f"{r['ours_nocolour']:.2f}" + r"""\%} of rows with our
  masks (\textbf{""" + f"{r['ours']:.2f}" + r"""\%} with a colour rule on 43 rows; the two variants are defined in Section~\ref{sec:ours}), against \textbf{""" + f"{r['flux']:.2f}" + r"""\%} with FLUX's masks, """ + f"{r['gtmf']:.2f}" + r"""\% with ground-truth masks
  (the paper's setting) and """ + f"{r['real']:.2f}" + r"""\% with the real end frames as goals.
\item Ours + colour rule vs FLUX: ours succeeds on """ + str(D) + r""" rows where FLUX fails, FLUX on """ + str(E) + r""" where ours fails.
  Counting each of the 78 distinct actions once (predictor only), ours is better on 46 and worse on 8.
\item Ours + colour rule vs ground-truth masks: """ + str(Cc) + r""" vs """ + str(A) + r""" rows, a small difference.
  On the """ + str(N - 171) + r""" rows whose instruction is unambiguous the two are tied (""" + f"{ca['ours']['clean']:.2f} vs {ca['gtmf']['clean']:.2f}" + r"""\%). The remaining
  gap is in the 171 rows whose instruction names no colour while several blocks are visible (""" + f"{ca['ours']['amb']:.1f} vs {ca['gtmf']['amb']:.1f}" + r"""\%). 11 of the
  14 missing rows are \texttt{push\_into\_drawer} even with the colour named; the colour-free rows of other tasks,
  which the rule does not touch, account for 3 (Table~\ref{tab:amb}).
\item In the failure cases, the most common visible pattern in our goals is an \emph{arm-only} change: the arm moves
  but the object does not (or the held object disappears). A controlled test (Section~\ref{sec:caveats}) shows that
  pasting the missed ground-truth region back into our mask does not fix these rows, so the mask shape alone does not
  explain them.
\item \textbf{Conclusion (Section~\ref{sec:conclusion}).} FLUX's problem is \emph{where}: its masks are in the
  wrong place. Ours is roughly in the right place, but draws the arm and the moved object as one blob (one piece in
  """ + f"{100 * SHAPE['all']['ours']['one_piece']:.0f}" + r"""\% of rows, against """ + f"{100 * SHAPE['all']['gtmf']['one_piece']:.0f}" + r"""\% for the ground truth), so its goals tend to get the
  arm right and leave the block out.
\item Most rows where both ours and the ground-truth mask fail (""" + str(B - C['B_both_fail']['real_ok']) + r""" of """ + str(B) + r""") also fail with the
  real end frame: these are start states the policy cannot handle, not goal-image errors.
\end{itemize}

\section{Setup and how to read the comparisons}

\begin{center}\small
\newcommand{\bx}[1]{\fbox{\begin{tabular}{@{}c@{}}#1\end{tabular}}}
\bx{start image\\+ instruction} $\to$ \bx{Step 1: \Mi\\learned EVF-SAM\\(shared by all)} $\to$
\colorbox{yellow!25}{\bx{Step 2: \Mf\\ours / FLUX /\\ground truth}} $\to$ \bx{Step 3: goal image\\released FLUX-\\Kontext LoRA} $\to$
\bx{GR-MG policy\\(frozen) $\to$\\rollout success}
\end{center}

\begin{itemize}
\item \textbf{\Mi} (initial edit region): the arm and the objects that will move, where they are now.
  \textbf{\Mf} (final edit region): where they will be after the action. Step~3 receives the start image, \Mi, \Mf{}
  and the instruction, and paints the goal image. The policy receives the start image, the goal image and the
  original instruction.
\item \textbf{The four goal sources compared} all use the same start states, the same policy and one rollout per row:
  \begin{itemize}
  \item \textbf{Ours}: learned \Mi{} $\to$ our deterministic \Mf{} $\to$ Step~3, in two variants (Section~\ref{sec:ours}).
  \item \textbf{FLUX} (the released pipeline): learned \Mi{} $\to$ released FLUX-Kontext Step~2 \Mf{} $\to$ Step~3.
  \item \textbf{Ground-truth \Mf}: learned \Mi{} $\to$ the dataset's \Mf{} $\to$ Step~3. The authors confirmed that this is
    the setting of the paper's headline number.
  \item \textbf{Real end frame}: the dataset's real final image, no generation.
  \end{itemize}
\item \textbf{Which comparison isolates our mask?} The goal made from the \emph{ground-truth \Mf}.
  It differs from ours only in \Mf: same \Mi, same Step~3 generator, same seed, same start state and same policy.
  So any difference between the two is caused by our mask. The real end frame also differs in everything Step~3
  does (and is a perfect image), so a gap to it mixes mask errors with generator errors. We therefore sort the failure
  cases by ours vs the ground-truth-\Mf{} goal, and show the real end frame as an extra column for context: if the
  real frame fails too, the start state is hard for the policy whatever the goal.
\end{itemize}

\subsection{What ``ours'' means: two variants}
\label{sec:ours}
\begin{itemize}
\item \textbf{Ours (predictor only)}: learned \Mi{} $\to$ our deterministic \Mf{} predictor $\to$ Step~3, with the
  dataset's instruction unchanged on every row. This is the method itself.
\item \textbf{Ours + colour rule}: identical, except on the 43 \texttt{push\_into\_drawer} test rows. Their instruction
  usually names no block (``push the block into the drawer'') while two or three blocks are visible. A fixed rule looks
  at the start image and the robot state only (no future information) and names one block: the one nearest the
  gripper, ignoring blocks already in the drawer, held, or on top of a stack. It agrees with the block that actually
  moved on 41 of 43 rows. The named instruction (``push the blue block into the drawer'') goes to our mask predictor
  and to Step~3; the policy still gets the original instruction.
\item The other """ + str(N - 43) + r""" rows are the same in both variants. In particular, the colour-free rows of other tasks
  (\texttt{place\_in\_drawer}, \texttt{stack\_block}, \texttt{unstack\_block}, \texttt{place\_in\_slider}) are not named.
\item The tables show both variants. The paired comparisons and the failure-case examples use ours + colour rule,
  our best result.
\end{itemize}

\subsection{Which instructions count as colour-free (the 171 rows)}
\label{sec:amb}
Several tables split the rows into ``unambiguous'' and ``colour-free''. The split is a fixed rule applied once to
all """ + str(N) + r""" test rows. It uses only the instruction and the start image, and it is used only to report results;
no method sees it. A row is counted as colour-free when all three hold:
\begin{enumerate}
\item the instruction names no block colour (none of ``red'', ``blue'', ``pink'');
\item it is about a block: it contains one of \emph{block(s), object(s), cube, one, tower, stack}, and none of
  \emph{light, LED, lamp, button, switch, bulb};
\item the start image shows at least two block colours. Each colour is found with fixed RGB thresholds and counts if
  it covers at least 30 pixels.
\end{enumerate}
This gives 171 of """ + str(N) + r""" rows (15.7\%): \texttt{push\_into\_drawer} 42, \texttt{place\_in\_drawer} 36,
\texttt{unstack\_block} 34, \texttt{stack\_block} 30, \texttt{place\_in\_slider} 29. A second rule built from CALVIN's
task labels instead of the instruction words selects exactly the same 171 rows.

\begin{figure}[H]\centering
\includegraphics[width=0.82\linewidth]{strips/amb_examples.png}
\caption{Start images and instructions. The first five are counted as colour-free (one per task type); the last two
are not: the sixth names a colour, and in the seventh the rule sees only one block.}
\end{figure}
\begin{itemize}
\item \textbf{The rule is deliberately broad.} ``Colour-free'' does not always mean a person could not tell which
  block is meant. In ``place the grasped block on top of another block'' only one block is in the gripper, and in
  ``remove the top block'' only one block sits on top. The genuinely unclear cases are mainly
  \texttt{push\_into\_drawer} (``sweep the object into the drawer'' with three blocks on the table) and some
  \texttt{place\_in\_drawer} rows. This fits the results: \texttt{unstack\_block} succeeds on 34 of 34 rows with every
  goal source, while \texttt{push\_into\_drawer} has the largest gap (Table~\ref{tab:amb}).
\item \textbf{The 43rd \texttt{push\_into\_drawer} row (row 792, last image) is not counted.} The pink block held in
  the gripper is mostly hidden, so the rule sees only the blue block. It is also the row on which the colour rule
  picks no block.
\end{itemize}

\section{Success rates}

\begin{table}[H]\centering\small
\caption{Policy success on the """ + str(N) + r""" CALVIN test rows (frozen GR-MG, one rollout per row, corrected test mapping).
CL$n$ is the success rate over chains of $n$ consecutive tasks, computed from the per-row results over the test
set's chain skeletons; it is not a separate multi-step rollout. CL5 intervals are about $\pm10$ points. The two ``ours'' variants have
the same CL2--5 because none of the 11 \texttt{push\_into\_drawer} rows that lie in chains changes outcome.}
\begin{tabular}{lccccc}\toprule
Goal source & CL1 & CL2 & CL3 & CL4 & CL5\\\midrule
Real end frame & 89.33 & 84.65 & 76.52 & 71.08 & 67.24\\
Ground-truth \Mf{} (paper's setting) & 87.86 & 78.53 & 68.12 & 60.94 & 55.42\\
Ours (predictor only) & 85.65 & 79.76 & 70.87 & 62.08 & 54.58\\
\textbf{Ours + colour rule} & \textbf{86.66} & \textbf{79.76} & \textbf{70.87} & \textbf{62.08} & \textbf{54.58}\\
FLUX Step 2 (released) & 71.76 & 47.53 & 31.36 & 21.58 & 14.13\\
FLUX Step 2 + colour rule & 72.13 & 47.17 & 30.88 & 20.97 & 13.60\\\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]\centering\small
\caption{CL1 on rows with an unambiguous instruction vs rows whose instruction names no colour while two or more
blocks are visible (e.g.\ ``push the block into the drawer''; Section~\ref{sec:amb}).}
\begin{tabular}{lccc}\toprule
Goal source & All (""" + str(N) + r""") & Unambiguous (""" + str(N - 171) + r""") & Colour-free (171)\\\midrule
Real end frame & """ + f"{r['real']:.2f} & {ca['real']['clean']:.2f} & {ca['real']['amb']:.2f}" + r"""\\
Ground-truth \Mf & """ + f"{r['gtmf']:.2f} & {ca['gtmf']['clean']:.2f} & {ca['gtmf']['amb']:.2f}" + r"""\\
Ours (predictor only) & """ + f"{r['ours_nocolour']:.2f} & {ca['ours_nocolour']['clean']:.2f} & {ca['ours_nocolour']['amb']:.2f}" + r"""\\
Ours + colour rule & """ + f"{r['ours']:.2f} & {ca['ours']['clean']:.2f} & {ca['ours']['amb']:.2f}" + r"""\\
FLUX Step 2 & """ + f"{r['flux']:.2f} & {ca['flux']['clean']:.2f} & {ca['flux']['amb']:.2f}" + r"""\\\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]\centering\small
\caption{The 171 colour-free rows by task: successful rows. The colour rule names a block only on
\texttt{push\_into\_drawer}. Last column: ours + colour rule minus ground-truth \Mf.}
\label{tab:amb}
\begin{tabular}{lrcrrrrr}\toprule
Task & Rows & Colour named & Ours (predictor only) & Ours + colour rule & GT \Mf & Real frame & Diff.\\\midrule
""" + amb_table() + r"""
\bottomrule
\end{tabular}
\end{table}
\begin{itemize}
\item \textbf{\texttt{push\_into\_drawer}:} the rule recovers 11 rows (16 $\to$ 27), but 11 are still missing against
  the ground-truth mask (38). Even with the best colour chosen for each row, ours reaches 34 of 43, so what is left
  is where our predictor places the mask, not which block it picks.
\item \textbf{The task types without a colour} net only $-3$ (\texttt{place\_in\_drawer} $-4$, \texttt{stack\_block}
  $-1$, \texttt{unstack\_block} 0, \texttt{place\_in\_slider} $+2$). There the moved block is usually already in
  the gripper, so \Mi{} marks it and a colour name adds little; on \texttt{place\_in\_drawer} and
  \texttt{stack\_block} even the real frame succeeds on only about half the rows. Extending the rule to these tasks
  could recover at most about 3--5 rows (0.3--0.5 CL1 points).
\end{itemize}

\begin{table}[H]\centering\small
\caption{Paired comparisons. Both goal sources are run on the same rows; most rows succeed or fail with both,
so only the rows where exactly one succeeds tell them apart, and those are counted here. Rows come in groups of about
15 shifted windows of one demonstrated action, so the action rows count each of the 78 actions once (better or worse
in mean success; ties not shown).}
\begin{tabular}{lcc}\toprule
Comparison & Only the first succeeds & Only the second succeeds\\\midrule
Ours + colour rule vs FLUX, rows & """ + f"{D} & {E}" + r"""\\
Ours (predictor only) vs FLUX, actions (78) & 46 & 8\\
Ours + colour rule vs ground-truth \Mf, rows & """ + f"{Cc} & {A}" + r"""\\
Ours (predictor only) vs ground-truth \Mf, actions & 18 & 11\\
Ground-truth \Mf{} vs FLUX, actions & 46 & 10\\\bottomrule
\end{tabular}
\end{table}

\begin{table}[H]\centering\small
\caption{Mask quality and the separate validation set. IoU = overlap with the ground-truth \Mf. Language test: 96
validation rows, the instruction swapped for its opposite (e.g.\ left $\to$ right), same image and \Mi; agreement is
the IoU between the two predicted masks (lower means the instruction matters more; real masks for opposite tasks
agree about 0.3--0.4). Counterfactual hit: 115 held-out pairs with the same scene and different instructions; the
share where the prediction is closer to the right one of the two true masks (0.5 = chance).
\texttt{va\_val}: 300 held-out CALVIN contexts $\times$ 2 rollouts.}
\begin{tabular}{lcc}\toprule
 & Ours (predictor only) & FLUX Step 2\\\midrule
\Mf{} IoU, """ + str(N) + r""" test rows & \textbf{0.525} & 0.341\\
Opposite-instruction agreement & \textbf{0.78} & 0.975\\
Counterfactual hit (held-out pairs) & \textbf{0.62} & 0.47 (best variant)\\
\texttt{va\_val} success (600 rollouts) & \textbf{80.8} & 64.2\\\bottomrule
\end{tabular}
\end{table}
\noindent On \texttt{va\_val} the gain is $+16.7$ points (95\% CI $+11.5$, $+21.8$; 140 wins, 40 losses), in every task
family: articulated 58.6 $\to$ 84.0, push 56.1 $\to$ 75.5, lift/place/stack 67.9 $\to$ 79.9, rotate 71.7 $\to$ 83.0.

\section{How the final masks are generated}

\subsection{FLUX Step 2 (released)}
\begin{itemize}
\item An image-editing diffusion model (FLUX.1-Kontext-dev, 12B parameters, with the authors' LoRA). It receives the
  start image, \Mi{} as a second image, and a text prompt: the instruction followed by a fixed paragraph describing
  the task. It \emph{draws} \Mf{} as an image in 10 denoising steps from random noise, and we threshold it.
\item Each seed gives a different mask: two samples for the same input overlap only 0.42 (IoU). A vote over 8
  samples scores better than a single sample (0.411 vs 0.349 on validation), and a single sample is no better than
  copying \Mi{} (0.341 vs 0.343 on test).
\item It barely uses the instruction: swapping the instruction for its opposite changes the mask less (agreement
  0.975) than changing the seed does (0.42). The image and \Mi{} drive the output.
\end{itemize}

\subsection{Our deterministic predictor}
\begin{itemize}
\item \textbf{Architecture.} EVF-SAM, the same model as our Step~1: a BEiT-3 encoder reads the image and the
  instruction together (early fusion) and produces a prompt embedding for SAM's mask decoder; SAM's ViT-H image
  encoder is frozen. New for Step~2: \Mi{} enters through SAM's dense mask-prompt input (as logits $\pm10$), so the model sees
  where the arm and objects are now. One output mask (a per-pixel probability), thresholded at 0.5.
\item \textbf{Training.} Initialised from our Step~1 checkpoint (\Mi{} IoU 0.715). 14,888 training tuples (image,
  instruction, \Mi{} $\to$ \Mf), loss BCE + Dice, 2 epochs (4,382 updates, batch 8, about 6~h on one A6000).
  \Mi{} is our learned prediction half of the time and the ground truth otherwise, and is randomly damaged (shifted,
  grown, shrunk, cut) a quarter of the time, so the model does not trust it blindly. 537 counterfactual pairs (same
  scene, different instruction, different \Mf) are oversampled to about 15\% of the items, to force it to use the
  instruction. The checkpoint was chosen on validation IoU; the test set was evaluated once.
\item \textbf{Inference.} One forward pass per row, no sampling, so the same input always gives the same mask.
\end{itemize}

\subsection{Why deterministic and not generative}
The natural objection is that \Mf{} is about the future, so it needs ``imagination'', which suggests a generative
model. Two things separate here:
\begin{itemize}
\item \textbf{The imagining is still generative, in Step~3.} \Mf{} only says \emph{where} the arm and the moved object
  end up; what the scene looks like there is painted by Step~3, which remains the FLUX-Kontext generator.
\item \textbf{Where things end up is nearly determined by the inputs.} CALVIN is one fixed scene and camera, and each
  instruction has one outcome: ``open the drawer'' puts the drawer front at its open position, ``push the blue block
  left'' shifts that block left by about the usual distance. Given the start image, the instruction and \Mi{} (which
  marks what will move), little real uncertainty is left: the exact arm pose, the exact distance. That residual
  uncertainty is better expressed as a per-pixel probability than as one random guess.
\item \textbf{The evidence agrees.} FLUX's samples disagree with each other (0.42), and their average beats any single
  one (0.349 $\to$ 0.411 with 8 samples); a vote over 25 retrieved training masks reaches 0.50. BCE + Dice learns
  that average directly, and reaches 0.525 on test in a single pass. Downstream, Step~3 and the policy need one mask,
  not a distribution. The diffusion noise also hides the small region where two instructions differ, which is why
  FLUX ignores the text; a per-pixel loss gets a direct gradient from the counterfactual pairs (opposite-instruction
  agreement 0.78 vs 0.975).
\item \textbf{Where a generative model would be the right choice:} when the outcome is genuinely multimodal, e.g.\
  several valid places to put an object, or an instruction that does not say which object. A deterministic model then
  averages the possibilities into one hedged mask. We see exactly this on the colour-free ``push the block into the
  drawer'' rows (next subsection). On CALVIN these are 171 of """ + str(N) + r""" rows, so deterministic is the better
  trade-off here; on open-ended tasks it may not be.
\end{itemize}

\subsection{What the models do with colour}
It is tempting to say that our model uses colour and FLUX does not. The data say something narrower:
\begin{itemize}
\item \textbf{Neither model reliably reads a colour word.} We retrained our predictor with colour names added to the
  2,594 colour-free training instructions where the moved block is clear (2026-12-01). It learned to \emph{tolerate}
  colour words (they no longer make masks worse), but not to \emph{use} them: on validation, naming the colour changed
  its IoU by +0.006 (0.491 $\to$ 0.496). FLUX's mask hardly reacts to any change of instruction (agreement 0.975), colour included.
\item \textbf{Where colour matters is ambiguity in the data.} 43 test rows are ``push the block into the drawer''
  with two or three blocks visible. Without a colour, our deterministic model hedges between the blocks, and its goals
  succeed on only 16 of 43; FLUX's single sample commits to something and succeeds on 28 of 43 (ground-truth \Mf: 39).
\item \textbf{A test-time rule fixes most of it.} The rule names the block nearest the gripper, excluding blocks in the
  drawer, held or stacked (start image and robot state only; it matches the true block on 41 of 43). With it ours goes
  16 $\to$ 27 of 43, FLUX 28 $\to$ 32 (not significant). For ours the gain comes from the mask: given an unfamiliar colour
  word it drops the hedge on the drawer floor and keeps the arm region, so Step~3 no longer drops the held block into
  the drawer. That is a side effect, not colour grounding, which is why retraining on colour words removed it.
\end{itemize}

\section{Failure cases}
\label{sec:failures}
Rows are sorted by which goals succeeded. Each example shows, from left to right: the start image; the shared
learned \Mi; then for ours, the ground-truth \Mf{} and FLUX: the mask (red, over the start image) and the goal image
made from it; and finally the real end frame. A green frame means the rollout with that goal succeeded, red means
it failed. ``IoU with GT \Mf'' is the overlap of each predicted mask with the ground-truth one.
Examples are drawn at random (seed 0), at most one per task and per action, and the notes describe what is visible.
``Ours'' here is ours + colour rule; on the \texttt{push\_into\_drawer} rows the label shows the named instruction
that the masks and Step~3 received.

\begin{table}[H]\centering\small
\caption{The five groups of rows. ``Real frame OK'': the real end frame succeeds on that row. ``Colour-free'': the
instruction names no colour while several blocks are visible.}
\begin{tabular}{>{\raggedright\arraybackslash}p{4.6cm}rrr>{\raggedright\arraybackslash}p{6.3cm}}\toprule
Group & Rows & Real frame OK & Colour-free & Most common tasks\\\midrule
""" + cat_table() + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{itemize}
\item \textbf{Ground-truth-mask goal succeeds, ours fails (""" + str(A) + r""").} The real frame succeeds on
  """ + str(C['A_gtmf_only']['real_ok']) + r""" of them, so these are real losses. The visible pattern is an arm-only goal: our mask
  covers the arm and the object's current place but not where it ends up, so Step~3 moves the arm but not the object,
  or removes a held object without drawing it anywhere. They cluster in a few actions (\texttt{push\_into\_drawer},
  \texttt{close\_drawer}, \texttt{push\_blue\_block\_right}).
\item \textbf{Both fail (""" + str(B) + r""").} The real frame fails on """ + str(B - C['B_both_fail']['real_ok']) + r""" of these: mostly
  start states the policy cannot handle (\texttt{place\_in\_drawer}, \texttt{place\_in\_slider}, \texttt{stack\_block}).
  Some show Step~3 errors that no mask fixes, such as a spurious block painted in the gripper.
\item \textbf{Ours succeeds, ground-truth-mask goal fails (""" + str(Cc) + r""").} Several are noisy ground-truth labels:
  masks covering most of the desk, or missing the moved block, so Step~3 repaints the scene or erases the block. Ours
  averages over many training examples and is tighter. The real frame fails on """ + str(Cc - C['C_ours_only']['real_ok']) + r""" of these, so part of this
  group is rollout luck.
\item \textbf{Ours succeeds, FLUX fails (""" + str(D) + r""").} FLUX's masks are often scattered fragments, or stay where
  the objects are now (close to \Mi), so its goals show the drawer still open, the arm in the wrong place, or objects
  that are not in the scene. Largest gains: \texttt{turn\_off\_lightbulb} (5 $\to$ 30 of 30), \texttt{move\_slider\_right}
  (5 $\to$ 21), \texttt{place\_in\_slider} (5 $\to$ 17), \texttt{turn\_on\_led} (18 $\to$ 30).
\item \textbf{FLUX succeeds, ours fails (""" + str(E) + r""").} The same arm-only pattern as the first group, plus the
  colour-free push rows, where Step~3 sometimes moves the wrong block.
\end{itemize}

""" + example_pages() + r"""

\section{The push-into-drawer rows: before and after naming the colour}
\label{sec:colour}
These 43 rows are the only ones the colour rule changes. Ours (predictor only) succeeds on 16 of them, ours + colour
rule on 27: """ + str(COL['summary']['counts']['fixed']) + r""" rows are fixed by the colour, """ + str(COL['summary']['counts']['broke']) + r""" is broken, and """ + str(COL['summary']['counts']['fail']) + r""" still fail (on one of
them the rule picks no block). The two example pages below show both of our masks and goals side by side, to check
whether the remaining failures come from our mask merging the arm and the block.

\begin{table}[H]\centering\small
\caption{Shape of the masks on the 43 push-into-drawer rows. A ``piece'' is a connected region of at least 20 pixels
(at $200\times200$). ``Separate piece'': the mask has a piece lying entirely more than 8 pixels from \Mi{} (for
these rows, typically the block in the drawer). ``Destination covered'': the share of the ground-truth \Mf{} pixels
lying more than 8 pixels from \Mi{} that the mask covers.}
\begin{tabular}{lrccc}\toprule
Mask & Rows & One piece & Separate piece & Destination covered\\\midrule
""" + shape_rows() + r"""
\bottomrule
\end{tabular}
\end{table}
\begin{itemize}
\item \textbf{Ours is one blob on these rows, with or without the colour.} The ground-truth mask has a separate piece
  in the drawer on 86\% of the rows; ours + colour rule on 2\%.
\item \textbf{Where ours + colour still fails, the visible reason is the one this shape suggests:} the
  mask covers the arm, nothing marks the drawer, and the goal keeps the block at the gripper or erases it instead of
  showing it in the drawer (first page below). The goal from the ground-truth mask, with its separate drawer piece,
  shows the block in the drawer and succeeds on these rows.
\item \textbf{But the same arm-only mask is also what fixed the """ + str(COL['summary']['counts']['fixed']) + r""" rows} (second page). Without the
  colour, our mask hedges with a tail down to the drawer front, and Step~3 uses it to drop a block there, often the
  wrong one. Naming the colour removes the tail; the goal changes little, and the rollout succeeds. The rows ours +
  colour wins cover even less of the destination (8\%) than the rows it loses (19\%).
\item So on these rows an arm-only goal succeeds about 6 times in 10 (27 of 43), while the ground-truth mask, which
  marks the destination as its own piece, succeeds on 39 of 43. What is missing is not the merging itself but a
  correctly placed separate piece for where the block ends up.
\end{itemize}

""" + colour_pages() + r"""

\section{Caveats and what we tested about the failures}
\label{sec:caveats}
\begin{itemize}
\item \textbf{One rollout and one Step~3 seed per row.} Step~3 is not fully deterministic: 4 of 41 rows flipped
  between two runs with identical inputs. Differences of a few rows are within noise.
\item \textbf{Rows are not independent.} Each action appears as about 15 shifted windows, so a group of failures
  often comes from one or two actions. At the action level ours ties the ground-truth mask (18 better, 11 worse).
\item \textbf{The arm-only pattern is not fixed by repairing the mask.} On the 45 rows of our three worst actions
  (\texttt{close\_drawer}, \texttt{move\_slider\_left}, \texttt{push\_blue\_block\_right}) we replaced our mask with
  (a) ours plus the ground-truth pixels it missed, and (b) ours trimmed to within 8 pixels of the ground truth.
  Success: ours 14, (a) 14, (b) 20 (within noise), ground-truth \Mf{} 38. So the missing region alone does not explain
  these failures; how Step~3 and the policy react to small differences in the mask matters too. Our masks are also
  not copies of \Mi: rows where ours stays close to \Mi{} succeed 86\% of the time, more than the ground-truth
  mask on the same rows (72\%).
\item \textbf{CL2--5} are computed from CL1 results, not from real chained rollouts, and the CL5 gap between the
  ground-truth mask and the real frame (55 vs 67) comes mostly from two actions counted in many windows.
\end{itemize}

\section{Conclusion}
\label{sec:conclusion}
\begin{itemize}
\item \textbf{FLUX Step~2: the masks are in the wrong place.} In shape they resemble the ground truth (about 2.7
  pieces per mask, and a separate piece away from \Mi{} in """ + f"{100 * SHAPE['all']['flux']['detached']:.0f}" + r"""\% of rows, against """ + f"{100 * SHAPE['all']['gtmf']['detached']:.0f}" + r"""\% for the ground
  truth), but the pieces are scattered: they cover only """ + f"{100 * SHAPE['all']['flux']['far_rec']:.0f}" + r"""\% of the region where the moved objects end up,
  the IoU (0.341) is no better than copying \Mi, two seeds agree only 0.42, and swapping the instruction for its
  opposite barely changes the mask. Its goals therefore show the drawer still open, the arm in the wrong place, or
  objects that are not in the scene (group D in Section~\ref{sec:failures}).
\item \textbf{Ours: roughly the right place, but one blob.} Ours covers twice as much of the destination
  (""" + f"{100 * SHAPE['all']['ours']['far_rec']:.0f}" + r"""\% against """ + f"{100 * SHAPE['all']['flux']['far_rec']:.0f}" + r"""\%) and reaches IoU 0.525, but it draws the arm and the moved object as one region: one piece in
  """ + f"{100 * SHAPE['all']['ours']['one_piece']:.0f}" + r"""\% of rows, and a separate piece away from \Mi{} in only """ + f"{100 * SHAPE['all']['ours']['detached']:.0f}" + r"""\% (ground truth: """ + f"{100 * SHAPE['all']['gtmf']['one_piece']:.0f}" + r"""\% and
  """ + f"{100 * SHAPE['all']['gtmf']['detached']:.0f}" + r"""\%). The visible result in our losses is the arm-only goal: Step~3 moves the arm to the right place but
  leaves the block where it was, or removes a held block without drawing it at its destination (groups A and E, and
  the push-into-drawer rows in Section~\ref{sec:colour}).
\item \textbf{How far the evidence goes.} The blob shape is a good description of our losses but does not by itself
  predict them: it is just as common where ours succeeds (one piece in """ + f"{100 * SHAPE['rest']['ours']['one_piece']:.0f}" + r"""\% of the other rows, """ + f"{100 * SHAPE['A_gtmf_ok_ours_fail']['ours']['one_piece']:.0f}" + r"""\% in the
  losses). What differs in the losses is how much of the destination is covered (""" + f"{100 * SHAPE['A_gtmf_ok_ours_fail']['ours']['far_rec']:.0f}" + r"""\% against """ + f"{100 * SHAPE['rest']['ours']['far_rec']:.0f}" + r"""\%). Pasting
  the missed ground-truth region back into our mask on our three worst actions did not recover them (14 of 45 before
  and after), and on the push-into-drawer rows an arm-only mask fixed 12 rows as well as failing 16. So the missing
  ingredient is a separate, correctly placed piece for the object's destination, together with how Step~3 reacts to
  it, rather than the merging alone.
\item \textbf{Overall.} Ours + colour rule reaches 86.66\% CL1 against 87.86\% with ground-truth masks and 71.76\%
  with FLUX, and ties the ground-truth mask on the """ + str(N - 171) + r""" unambiguous rows (91.27 vs 91.16\%).
\item \textbf{A direction this suggests (not tested):} predict the arm and the moved object as separate outputs, e.g.\
  a second head for the object supervised with block masks taken from the goal image by colour segmentation, so
  that the object's destination becomes a piece of its own.
\end{itemize}

\clearpage
\appendix
\section{Success by task}
\small
\begin{longtable}{lrrrrrrr}
\caption{Successful rows per task (of $n$), sorted by ours + colour rule minus ground-truth \Mf. The two ours
columns differ only on \texttt{push\_into\_drawer}.}\\\toprule
Task & $n$ & Ours (pred.\ only) & Ours + rule & GT \Mf & FLUX & Real frame & Diff.\\\midrule\endhead
""" + per_task_table() + r"""
\bottomrule
\end{longtable}
\end{document}
"""
open(f"{HERE}/report.tex", "w").write(doc)
for _ in range(2):
    p = subprocess.run(["pdflatex", "-interaction=nonstopmode", "report.tex"], cwd=HERE, capture_output=True, text=True)
print(p.stdout[-1500:] if p.returncode else "compiled", p.returncode)
