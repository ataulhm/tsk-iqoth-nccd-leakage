"""Paper 2: rebuild the summary tables and Fig_naive_vs_grouped.png from the run outputs.

Run from D:\\Paper2\\paper2_ct\\results\\analysis :   python analyse_results.py
Reads ..\\audit, ..\\stageA-C, ..\\ablations, ..\\explain ; writes tables\\ and figures\\ next to this file.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

HERE = Path(__file__).resolve().parent
R = HERE.parent
(HERE / "tables").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)
P = ["p0", "p1", "p2"]
ORDER = ["TSK-R4", "TSK-R8", "TSK-R16", "LogReg", "SVM", "RF", "MLP", "densenet_ft", "densenet_tsk"]
# Stage E (class weights "-cw", gentler fine-tuning "_gentle"), used when results\stageE exists
ORDER_E = ["TSK-R4-cw", "TSK-R8-cw", "TSK-R16-cw", "LogReg-cw", "SVM-cw", "densenet_ft_gentle", "densenet_ft_gentle_cw", "densenet_tsk_gentle"]
FIG_ORDER = ["TSK-R4", "TSK-R8", "TSK-R16", "TSK-R8-cw", "TSK-R16-cw", "LogReg", "LogReg-cw", "SVM", "SVM-cw", "RF", "MLP",
             "densenet_ft", "densenet_ft_gentle_cw", "densenet_tsk"]

man = pd.read_csv(R / "audit" / "manifest.csv")
grp = pd.read_csv(R / "audit" / "groups.csv")
STAGES = "ABCE" if (R / "stageE" / "oof_stageE.csv").exists() else "ABC"
oof = pd.concat([pd.read_csv(R / f"stage{s}" / f"oof_stage{s}.csv") for s in STAGES], ignore_index=True)
if STAGES == "ABC":
    ORDER_E, FIG_ORDER = [], ORDER
ALL = ORDER + ORDER_E
oof["g"] = grp.g.values[oof.idx]


def mets(y, p):
    pr = p.argmax(1)
    r = recall_score(y, pr, average=None, labels=[0, 1, 2])
    return dict(acc=accuracy_score(y, pr), macroF1=f1_score(y, pr, average="macro"), rec_Normal=r[0],
                rec_Benign=r[1], rec_Malig=r[2], AUC=roc_auc_score(y, p, multi_class="ovr", average="macro"))


def by_patient(d, gcol="g"):
    gg = grp[gcol].values[d.idx.values]
    return d.assign(gg=gg).groupby("gg").agg(y=("y", "first"), p0=("p0", "mean"), p1=("p1", "mean"), p2=("p2", "mean"))


# per-fold image metrics and per-seed patient metrics
img = pd.DataFrame([dict(model=m, protocol=pt, seed=s, fold=f, **mets(d.y.values, d[P].values))
                    for (m, pt, s, f), d in oof.groupby(["model", "protocol", "seed", "fold"])])
pat = pd.DataFrame([dict(model=m, protocol=pt, seed=s, **mets(x.y.values, x[P].values))
                    for (m, pt, s), d in oof.groupby(["model", "protocol", "seed"]) for x in [by_patient(d)]])
img.to_csv(HERE / "tables" / "perfold_image_metrics.csv", index=False)
pat.to_csv(HERE / "tables" / "perseed_patient_metrics.csv", index=False)

# seed-pooled patient level with class-stratified bootstrap CIs
preds, rows, res = {}, [], {}
for pt in ["grouped", "naive"]:
    for m in ALL:
        if not ((oof.model == m) & (oof.protocol == pt)).any():
            continue
        x = by_patient(oof[(oof.model == m) & (oof.protocol == pt)]); preds[(m, pt)] = x
        y, pr = x.y.values, x[P].values.argmax(1)
        rng = np.random.default_rng(0); idxc = [np.where(y == c)[0] for c in range(3)]
        bs = []
        for _ in range(2000):
            b = np.concatenate([rng.choice(ic, len(ic)) for ic in idxc])
            bs.append([accuracy_score(y[b], pr[b]), f1_score(y[b], pr[b], average="macro"),
                       recall_score(y[b], pr[b], average=None, labels=[0, 1, 2])[1]])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); mm = mets(y, x[P].values)
        res[(m, pt)] = (mm["macroF1"] * 100, lo[1] * 100, hi[1] * 100, int(((pr == 1) & (y == 1)).sum()))
        rows.append(dict(protocol=pt, model=m,
                         acc=f"{mm['acc']*100:.1f} [{lo[0]*100:.1f}, {hi[0]*100:.1f}]",
                         macroF1=f"{mm['macroF1']*100:.1f} [{lo[1]*100:.1f}, {hi[1]*100:.1f}]",
                         benign_recall=f"{mm['rec_Benign']*100:.1f} [{lo[2]*100:.1f}, {hi[2]*100:.1f}]",
                         benign_correct=f"{res[(m, pt)][3]}/15", AUC=round(mm["AUC"] * 100, 1)))
pd.DataFrame(rows).to_csv(HERE / "tables" / "patient_level_seedpooled_CI.csv", index=False)

# exact McNemar, TSK-R8 vs others, grouped, patient level, Holm
ref = preds[("TSK-R8", "grouped")]; cr = ref[P].values.argmax(1) == ref.y.values
mc = []
for m in ORDER:   # main comparison, as pre-planned: unweighted TSK-R8 vs the Stage A-C models
    if m == "TSK-R8":
        continue
    x = preds[(m, "grouped")]; c = x[P].values.argmax(1) == x.y.values
    b, cc = int((cr & ~c).sum()), int((~cr & c).sum())
    mc.append(dict(comparison=f"TSK-R8 vs {m}", TSK_only_correct=b, other_only_correct=cc,
                   p_exact=binomtest(b, b + cc, 0.5).pvalue if b + cc else 1.0))
mc = pd.DataFrame(mc)
o = np.argsort(mc.p_exact.values); adj = np.empty(len(mc)); run = 0
for k, i in enumerate(o):
    run = max(run, (len(mc) - k) * mc.p_exact.values[i]); adj[i] = min(1, run)
mc["p_holm"] = adj
mc.to_csv(HERE / "tables" / "mcnemar_patient_grouped.csv", index=False)

# ablations (patient level always on the main 110 groups)
ab = pd.read_csv(R / "ablations" / "oof_ablations.csv")
out = []
for (a, st, m, pt), d in ab.groupby(["ablation", "setting", "model", "protocol"]):
    im = pd.DataFrame([mets(dd.y.values, dd[P].values) for _, dd in d.groupby(["seed", "fold"])]).mean()
    pm = pd.DataFrame([mets(x.y.values, x[P].values) for _, ds in d.groupby("seed") for x in [by_patient(ds)]]).mean()
    out.append(dict(ablation=a, setting=st, protocol=pt, model=m, img_acc=im.acc * 100, img_F1=im.macroF1 * 100,
                    pat_acc=pm.acc * 100, pat_F1=pm.macroF1 * 100, pat_benign=pm.rec_Benign * 100))
pd.DataFrame(out).round(1).to_csv(HERE / "tables" / "ablations_summary.csv", index=False)

# figure (one journal page width, 7.2 in)
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
labels = {"TSK-R4": "TSK, 4 rules", "TSK-R8": "TSK, 8 rules", "TSK-R16": "TSK, 16 rules", "LogReg": "Logistic regression",
          "SVM": "SVM (RBF)", "RF": "Random forest", "MLP": "MLP", "densenet_ft": "DenseNet121 fine-tuned",
          "densenet_tsk": "DenseNet121 + TSK head", "TSK-R8-cw": "TSK, 8 rules, class-weighted",
          "TSK-R16-cw": "TSK, 16 rules, class-weighted", "LogReg-cw": "Logistic regression, class-weighted",
          "SVM-cw": "SVM, class-weighted", "densenet_ft_gentle_cw": "DenseNet121 gentle FT, class-weighted"}
cN, cG = "#9A9A9A", "#1F5FA8"
ypos = np.arange(len(FIG_ORDER))[::-1]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 0.3 * len(FIG_ORDER) + 0.6), gridspec_kw=dict(width_ratios=[1.6, 1], wspace=0.08), sharey=True)
for yy, m in zip(ypos, FIG_ORDER):
    g = res[(m, "grouped")]
    if (m, "naive") in res:
        n = res[(m, "naive")]
        a1.plot([g[0], n[0]], [yy, yy], color="#C8C8C8", lw=1, zorder=1)
        a1.errorbar(n[0], yy, xerr=[[n[0] - n[1]], [n[2] - n[0]]], fmt="o", mfc="white", mec=cN, ecolor=cN, ms=5, lw=1, zorder=2)
    a1.errorbar(g[0], yy, xerr=[[g[0] - g[1]], [g[2] - g[0]]], fmt="s", color=cG, ms=5, lw=1, zorder=3)
a1.set_yticks(ypos); a1.set_yticklabels([labels[m] for m in FIG_ORDER]); a1.set_ylim(-0.6, len(FIG_ORDER) - 0.1)
a1.set_xlabel("Macro-F1 per pseudo-patient (%)"); a1.set_xlim(50, 102)
a1.set_title("Patient-disjoint splits cost 24–34 points")
top = ypos[0] + 0.55
a1.text(res[("TSK-R4", "grouped")][0], top, "grouped split", color=cG, fontsize=8, ha="center", va="bottom")
a1.text(res[("TSK-R4", "naive")][0], top, "naive split", color="#6B6B6B", fontsize=8, ha="right", va="bottom")
a1.text(-0.18, 1.02, "a", transform=a1.transAxes, fontweight="bold", fontsize=10, va="bottom")
bg = [res[(m, "grouped")][3] for m in FIG_ORDER]
a2.barh(ypos, bg, color=[cG if m.startswith("TSK") else "#8FA9C8" for m in FIG_ORDER], height=0.6,
        hatch=["////" if "cw" in m else "" for m in FIG_ORDER], edgecolor="white", linewidth=0)
for yy, v in zip(ypos, bg):
    a2.text(v + 0.2, yy, f"{v}/15", va="center", fontsize=7)
a2.set_xlim(0, 15); a2.set_xticks([0, 5, 10, 15]); a2.set_xlabel("Benign pseudo-patients found (of 15)")
a2.set_title("Benign cases, grouped split"); a2.tick_params(axis="y", length=0)
a2.text(-0.06, 1.02, "b", transform=a2.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(HERE / "figures" / "Fig_naive_vs_grouped.png")
print("Tables and figure written to", HERE)
print(json.load(open(R / "ablations" / "size_probe.json")))
