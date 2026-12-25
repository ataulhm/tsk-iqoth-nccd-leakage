"""Paper 2: draw Figs 1, 3, 4 and 5 of the manuscript from the saved results.

Run from results/analysis :   python make_figures.py
Figs 4 and 5 also read CT images from data/IQ-OTH_NCCD (see data/README.md).
Fig 2 is drawn by analyse_results.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
RES = HERE.parent
ROOT = RES.parent
DATA = ROOT / "data" / "IQ-OTH_NCCD"
OUTD = ROOT / "figures"
OUTD.mkdir(exist_ok=True)
LABS = ["Normal", "Benign", "Malignant"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})

man = pd.read_csv(RES / "audit" / "manifest.csv")
grp = pd.read_csv(RES / "audit" / "groups.csv")


def load_pad(path):
    """Grey image padded to a square with black borders, resized to 224 x 224 (as in features.py)."""
    im = Image.open(path).convert("L")
    w, h = im.size
    s = max(w, h)
    canvas = Image.new("L", (s, s), 0)
    canvas.paste(im, ((s - w) // 2, (s - h) // 2))
    return np.asarray(canvas.resize((224, 224), Image.BILINEAR)) / 255.0


def patient_predictions(model):
    """Grouped protocol: mean probability per image over seeds, then per pseudo-patient; argmax = patient class."""
    oof = pd.concat([pd.read_csv(RES / "stageA" / "oof_stageA.csv"), pd.read_csv(RES / "stageE" / "oof_stageE.csv")])
    d = oof[(oof.protocol == "grouped") & (oof.model == model)].merge(grp[["idx", "g"]], on="idx")
    img = d.groupby(["idx", "g", "y"])[["p0", "p1", "p2"]].mean().reset_index()
    pt = img.groupby(["g", "y"])[["p0", "p1", "p2"]].mean().reset_index()
    pt["pred"] = pt[["p0", "p1", "p2"]].to_numpy().argmax(1)
    return pt


def confusion(y, p):
    c = np.zeros((3, 3), int)
    for a, b in zip(y, p):
        c[a, b] += 1
    return c


def macro_f1(c):
    f = []
    for k in range(3):
        tp, fp, fn = c[k, k], c[:, k].sum() - c[k, k], c[k, :].sum() - c[k, k]
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


# Fig 1: pipeline
def box(ax, x, y, w, h, txt, fc="#F2F2F2", ec="#555555"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333"))


fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.set_xlim(-1, 101); ax.set_ylim(0, 46); ax.axis("off")
W, H, Y, Y2 = 18.4, 17, 27, 3
xs = [0, 20.4, 40.8, 61.2, 81.6]
top = ["1,097 CT slices\nNormal 416\nBenign 120\nMalignant 561", "Audit\n43 duplicates\nremoved\n→ 1,054 images",
       "Pad to square\n224 × 224", "DenseNet121\n(frozen)\n1,024-d\nfeatures", "Pseudo-\npatients: Ward\nclustering\n→ 110"]
bot = ["Patient class\n(110): macro-F1,\nBenign recall,\nMcNemar", "Average over\nseeds, then\nover each\npatient's images",
       "First-order\nTSK, 16 rules,\nclass-\nweighted", "Per fold:\nscale → PCA 64\n→ scale", "Group 5-fold\nby pseudo-\npatient,\n3 seeds"]
fcs = ["#F2F2F2", "#F2F2F2", "#FCEBD3", "#E8EEF6", "#E8EEF6"]
ecs = ["#555555", "#555555", "#E08A00", "#3B6EA8", "#3B6EA8"]
for x, t in zip(xs, top):
    box(ax, x, Y, W, H, t)
for x, t, fc, ec in zip(xs, bot, fcs, ecs):
    box(ax, x, Y2, W, H, t, fc, ec)
for i in range(4):
    arrow(ax, xs[i] + W + 0.5, Y + H / 2, xs[i + 1] - 0.5, Y + H / 2)
    arrow(ax, xs[i + 1] - 0.5, Y2 + H / 2, xs[i] + W + 0.5, Y2 + H / 2)
arrow(ax, xs[4] + W / 2, Y - 0.7, xs[4] + W / 2, Y2 + H + 0.7)
fig.savefig(OUTD / "Fig1_pipeline.png", bbox_inches="tight")
plt.close(fig)

# Fig 3: patient-level confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
for ax, (model, title), letter in zip(axes, [("TSK-R16-cw", "Class-weighted TSK, 16 rules"), ("SVM", "SVM (RBF, tuned)")], "ab"):
    pt = patient_predictions(model)
    c = confusion(pt.y, pt.pred)
    frac = c / c.sum(1, keepdims=True)
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(c[i, j]), ha="center", va="center", color="white" if frac[i, j] > 0.6 else "black")
    ax.set_xticks(range(3), LABS); ax.set_yticks(range(3), LABS)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.set_title(f"{title}\npatient accuracy {100 * np.trace(c) / c.sum():.1f}%, macro-F1 {100 * macro_f1(c):.1f}%", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.colorbar(im, ax=axes, shrink=0.8).set_label("Share of true class")
fig.savefig(OUTD / "Fig3_confusion_patient.png")
plt.close(fig)

# Fig 4: rule prototypes of the unweighted 8-rule TSK fitted on all de-duplicated images
rp = pd.read_csv(RES / "explain" / "rule_prototypes.csv")
r8 = rp[rp.source == "frozen_TSK-R8_all"].reset_index(drop=True)
cls_of = dict(zip(man.idx, man.cls))
path_of = dict(zip(man.idx, man.path))
fig = plt.figure(figsize=(7.2, 6.0), constrained_layout=True)
gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 0.9])
for k, row in r8.iterrows():
    ax = fig.add_subplot(gs[k // 4, k % 4])
    idx = int(row.top1)
    ax.imshow(load_pad(DATA / path_of[idx]), cmap="gray"); ax.axis("off")
    ax.set_title(f"Rule {k + 1} → {row.class_at_centre}\nprototype is {cls_of[idx]}", loc="left")
ax = fig.add_subplot(gs[2, :])
colours = {"Normal": "#9E9E9E", "Benign": "#E08A00", "Malignant": "#3B6EA8"}
left = np.zeros(len(r8)); y = np.arange(len(r8))[::-1]
for c in LABS:
    v = r8[f"share_{c}"].to_numpy() * 100
    ax.barh(y, v, left=left, color=colours[c], edgecolor="white", linewidth=0.6, label=c, hatch="///" if c == "Benign" else None)
    left += v
ax.set_yticks(y, [f"Rule {k + 1}" for k in range(len(r8))]); ax.set_xlim(0, 100)
ax.set_xlabel("Share of rule firing by true class (%)")
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.savefig(OUTD / "Fig4_tsk_rules.png")
plt.close(fig)

# Fig 5: Grad-CAM examples (DenseNet121 + TSK head, grouped protocol)
gc = pd.read_csv(RES / "explain" / "gradcam_scores.csv")
z = np.load(RES / "explain" / "gradcam_maps_56.npz")      # made by explain.py
lm = np.load(RES / "explain" / "lung_masks_224.npz")      # made by explain.py
mask_of = {int(k): i for i, k in enumerate(lm["idx"])}
mod = "densenet_tsk"
cam_of = {int(z["idx"][i]): i for i in range(len(z["idx"])) if z["model"][i] == mod}
ok = gc[(gc.model == mod) & (gc.y == gc.pred) & (gc.square == 1)]
picks = []
for yc in [0, 1, 2]:
    s = ok[ok.y == yc]
    picks.append(int(s.iloc[(s.focus - s.focus.median()).abs().argsort().iloc[0]].idx))
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), constrained_layout=True)
for j, (idx, name) in enumerate(zip(picks, LABS)):
    img = load_pad(DATA / path_of[idx])
    mask = lm["mask"][mask_of[idx]]
    cam = np.asarray(Image.fromarray(z["cam"][cam_of[idx]].astype(np.float32)).resize((224, 224), Image.BILINEAR))
    cam = (cam - cam.min()) / (np.ptp(cam) + 1e-9)
    focus = float(gc[(gc.model == mod) & (gc.idx == idx)].focus.iloc[0])
    for row, overlay in [(0, False), (1, True)]:
        ax = axes[row, j]
        ax.imshow(img, cmap="gray")
        if overlay:
            ax.imshow(cam, cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        ax.contour(mask, levels=[0.5], colors="#FFD400", linewidths=0.8)
        ax.set_title(f"Grad-CAM, share in lungs {focus:.2f}" if overlay else f"{name} (correct)", loc="left")
        ax.axis("off")
fig.savefig(OUTD / "Fig5_gradcam_examples.png")
plt.close(fig)
print("Figures written to", OUTD)
