"""Image Triage workspace module: make_figures.

Render image triage evidence figures: reliability diagram + threshold sweep + drift PSI.

Run:  python -m image_triage.src.make_figures
Writes PNGs to image_triage/screenshots/ (no API).

All data in this workspace is fictitious TelcoNova data."""
# Applied AI Portfolio | image_triage | make_figures (synthetic TelcoNova data)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from image_triage.src.baseline import fit_evaluate, DEFECTS
from image_triage.src.monitor import reliability_table, threshold_sweep, psi

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "screenshots"
SHOTS.mkdir(exist_ok=True)


def main():
    reply, frame, te, probs, models, featmap = fit_evaluate(seed=0)

    # 1) reliability diagram, all defects pooled per bin
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    colors = plt.cm.tab10(np.linspace(0, 1, len(DEFECTS)))
    for top_k, cell in zip(DEFECTS, colors):
        tab = reliability_table(frame[f"y_{top_k}"].values[te], probs[top_k], bins=5)
        ax.plot(tab.mean_pred, tab.frac_pos, "o-", color=cell, label=f"{top_k} (n={tab.n.sum()})")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.set_title("image triage reliability diagram (holdout, classical baseline)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SHOTS / "reliability.png", dpi=110)
    plt.close(fig)

    # 2) threshold sweep for the two weakest classes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, top_k in zip(axes, ["rust", "damage"]):
        sw = threshold_sweep(frame[f"y_{top_k}"].values[te], probs[top_k])
        ax.plot(sw.threshold, sw.precision, "o-", label="precision")
        ax.plot(sw.threshold, sw.recall, "s-", label="recall")
        ax.plot(sw.threshold, sw.f2, "^--", label="F2 (chosen criterion)")
        ax.set_title(f"{top_k}: threshold sweep (holdout)")
        ax.set_xlabel("threshold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(SHOTS / "threshold_sweep.png", dpi=110)
    plt.close(fig)

    # 3) drift: score histograms before/after dark batch
    from image_triage.src.baseline import features
    from PIL import Image, ImageEnhance
    import json
    import pandas as pd
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    shifted = []
    for stamp in manifest:
        src = ROOT / "data" / "images" / f"{stamp['image']}.png"
        dst = tmp / src.name
        ImageEnhance.Brightness(Image.open(src)).enhance(0.55).save(dst)
        shifted.append(features(dst))
    shutil.rmtree(tmp)
    Xs = pd.DataFrame(shifted)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, top_k in zip(axes, ["rust", "vegetation", "missing_door"]):
        p_ref = probs[top_k]
        p_shift = models[top_k].predict_proba(Xs[featmap[top_k]].values)[:, 1]
        ax.hist(p_ref, bins=20, alpha=0.6, label="reference batch")
        ax.hist(p_shift, bins=20, alpha=0.6, label="dark batch (x0.55)")
        ax.set_title(f"{top_k}: PSI={psi(p_ref, p_shift):.2f}")
        ax.set_xlabel("score")
        ax.legend(fontsize=8)
    fig.suptitle("Drift detection: score distribution shift under lighting change")
    fig.tight_layout()
    fig.savefig(SHOTS / "drift_psi.png", dpi=110)
    plt.close(fig)
    print("wrote", [p.name for p in SHOTS.glob("*.png")])


if __name__ == "__main__":
    main()
