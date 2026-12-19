"""Prompt 08 figures for CLIP Vision RFEM (summary plots PNG + PDF; representative overlays PNG + one PDF book).

Colours (validated with the dataviz palette checker): K ramp #86b6ef/#3987e5/#1c5cab/#0d366b, SHAP reference #eb6834.
Empty maps rank patches by index (0, 1, 2, ...) and point at patch 0; every figure says so.

Run (from rfem_500_experiments/):
    & '__RFEM_PYTHON__' clip_vision_rfem_500\\src\\make_plots.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP / "src"))

import generate as gen  # noqa: E402
from model_wrapper import load_rgb, prepare_model_input  # noqa: E402
from p01_paths import read_json, utc_now, write_json  # noqa: E402

METRICS = EXP / "outputs" / "metrics"
PLOTS = EXP / "outputs" / "plots"
SHAP_OUT = gen.VISION_METRICS_SRC.parent / "outputs"
BOXES = gen.VISION_METRICS_SRC.parent / "annotations" / "pointing_game_boxes.csv"
SHAP_SUMMARY = gen.VISION_SRC.parent / "outputs" / "values" / "clip_vision_coco_500" / "image_summary.csv"
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
K_RAMP = {"0.0": "#86b6ef", "0.3": "#3987e5", "0.5": "#1c5cab", "1.0": "#0d366b"}
SHAP, RFEM = "#eb6834", "#2a78d6"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
FR = ["f10", "f20", "f30", "f50"]
METRIC_LIST = [("deletion_auc", "Deletion AUC", "lower"), ("insertion_auc", "Insertion AUC", "higher"),
               ("aopc", "AOPC", "higher"), ("pointing_hit", "Pointing accuracy, 15 px", "higher"),
               ("pointing_hit_strict", "Pointing accuracy, strict 0 px", "higher")]
NOTE = ("Empty maps (14.8% at K=0, 99.8-100% at K>=0.3) rank patches by index and point at patch 0; "
        "K>=0.3 results therefore measure the index-order fallback, not RFEM.")
BOOT, SEED = 2000, 20261003

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "savefig.bbox": "tight", "savefig.dpi": 200,
    "lines.linewidth": 2, "lines.markersize": 7,
})


def read(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def arrow(d):
    return "↓ lower is better" if d == "lower" else "↑ higher is better"


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(PLOTS / f"{stem}.{ext}")
    plt.close(fig)
    return [f"{stem}.png", f"{stem}.pdf"]


def note(fig, y=-0.03, text=NOTE):
    fig.text(0.01, y, text, color=INK2, fontsize=8.5)


def mean_curves(rows, key=None):
    by = {}
    for r in rows:
        if key is not None and r["k"] != key:
            continue
        by.setdefault(int(r["step"]), {"d": [], "i": []})
        by[int(r["step"])]["d"].append(float(r["deletion_score"]))
        by[int(r["step"])]["i"].append(float(r["insertion_score"]))
    steps = sorted(by)
    return (np.asarray(steps) / 49, np.asarray([np.mean(by[s]["d"]) for s in steps]),
            np.asarray([np.mean(by[s]["i"]) for s in steps]))


def fig_curves(curve_rows, shap_curve_rows, summary, shap_ref):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x, d, i = mean_curves(shap_curve_rows)
    for ax, ys, name, metric in ((axes[0], d, "Deletion", "deletion_auc"), (axes[1], i, "Insertion", "insertion_auc")):
        ax.plot(x, ys, color=SHAP, label=f"SHAP (AUC {shap_ref[metric]:.3f})")
    for k in K_KEYS:
        x, d, i = mean_curves(curve_rows, k)
        s = next(r for r in summary if r["k"] == str(float(k)))
        style = "-" if k == "0.0" else (0, (2 + K_KEYS.index(k), 2))
        axes[0].plot(x, d, color=K_RAMP[k], linestyle=style, label=f"RFEM K={k} (AUC {float(s['deletion_auc']):.3f})")
        axes[1].plot(x, i, color=K_RAMP[k], linestyle=style, label=f"RFEM K={k} (AUC {float(s['insertion_auc']):.3f})")
    axes[0].set_title("Mean deletion curve (↓ lower AUC is better)", loc="left", color=INK)
    axes[1].set_title("Mean insertion curve (↑ higher AUC is better)", loc="left", color=INK)
    for ax in axes:
        ax.set_xlabel("fraction of the 49 patches blurred / restored")
        ax.set_ylabel("cosine to the original CLIP embedding")
        ax.legend(fontsize=8, labelcolor=INK)
    axes[0].text(0.98, 0.02, "K=0.3, 0.5, 1.0 curves coincide (index order)", transform=axes[0].transAxes,
                 ha="right", fontsize=8, color=INK2)
    fig.tight_layout()
    note(fig)
    return save(fig, "fig1_mean_deletion_insertion_curves")


def fig_summary(per_image, shap_rows, summary, ci_rows):
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.3))
    x = np.arange(len(K_KEYS))
    shap_col = {"deletion_auc": "deletion_auc", "insertion_auc": "insertion_auc", "aopc": "aopc",
                "pointing_hit": "pointing_game_hit", "pointing_hit_strict": "pointing_game_hit_no_tolerance"}
    for ax, (col, label, direction) in zip(axes, METRIC_LIST):
        means, lo, hi = [], [], []
        for j, k in enumerate(K_KEYS):
            v = np.asarray([float(r[col]) for r in per_image if r["k"] == k])
            rng = np.random.default_rng(SEED + j)
            boots = v[rng.integers(0, v.size, size=(BOOT, v.size))].mean(axis=1)
            c = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
            means.append(v.mean())
            lo.append(v.mean() - c[0])
            hi.append(c[1] - v.mean())
            ci_rows.append({"k": float(k), "metric": col, "n": v.size, "mean": v.mean(), "ci95_low": c[0],
                            "ci95_high": c[1], "bootstrap_resamples": BOOT})
        ax.errorbar(x, means, yerr=[lo, hi], color=RFEM, marker="o", markeredgecolor=SURF, markeredgewidth=1.5,
                    capsize=3, elinewidth=1, label="RFEM (mean, 95% CI)")
        s = np.mean([float(r[shap_col[col]]) for r in shap_rows])
        ax.axhline(s, color=SHAP, linestyle=":", linewidth=2, label="SHAP (reference)")
        ax.annotate(f"SHAP {s:.3f}", xy=(x[-1] + 0.2, s), xytext=(0, 4), textcoords="offset points", ha="right",
                    fontsize=8, color=INK2)
        ax.set_xticks(x, [f"K={k}" for k in K_KEYS])
        ax.set_xlim(-0.4, len(K_KEYS) - 0.6)
        ax.set_title(f"{label}\n{arrow(direction)}", loc="left", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), labelcolor=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    note(fig, y=-0.09)
    return save(fig, "fig2_five_metrics_by_k")


def fig_aopc(summary, shap_drops):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = [10, 20, 30, 50]
    ax.plot(xs, [shap_drops[f] for f in FR], color=SHAP, marker="o", markeredgecolor=SURF, label="SHAP (reference)")
    for k in K_KEYS:
        s = next(r for r in summary if r["k"] == str(float(k)))
        style = "-" if k == "0.0" else (0, (2 + K_KEYS.index(k), 2))
        ax.plot(xs, [float(s[f"aopc_drop_{f}"]) for f in FR], color=K_RAMP[k], marker="o", markeredgecolor=SURF,
                linestyle=style, label=f"RFEM K={k}")
    ax.set_xticks(xs, ["10% (5)", "20% (10)", "30% (15)", "50% (25)"])
    ax.set_xlabel("patches blurred (count)")
    ax.set_ylabel("mean drop f(x) − f(D_k)")
    ax.set_title("AOPC components: score drop by fraction (↑ higher is better)", loc="left", color=INK)
    ax.legend(fontsize=8, labelcolor=INK)
    fig.tight_layout()
    note(fig)
    return save(fig, "fig3_aopc_drops_by_fraction")


def fig_pointing(summary, shap_ref):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, col, hits_col, label in ((axes[0], "pointing_hit", "pointing_hits", "15 px tolerance"),
                                     (axes[1], "pointing_hit_strict", "pointing_hits_strict", "strict 0 px")):
        names = ["SHAP"] + [f"RFEM\nK={k}" for k in K_KEYS]
        vals = [shap_ref[col]] + [float(next(r for r in summary if r["k"] == str(float(k)))[col]) for k in K_KEYS]
        hits = [int(round(shap_ref[col] * 500))] + [int(next(r for r in summary if r["k"] == str(float(k)))[hits_col])
                                                    for k in K_KEYS]
        ax.bar(range(5), vals, 0.6, color=[SHAP] + [K_RAMP[k] for k in K_KEYS], edgecolor=SURF)
        for xi, v, h in zip(range(5), vals, hits):
            ax.text(xi, v + 0.015, f"{v:.1%}\n{h}/500", ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_xticks(range(5), names)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("share of images with a hit")
        ax.set_title(f"Pointing accuracy, {label} (↑ higher is better)", loc="left", color=INK)
    fig.tight_layout()
    note(fig, text="Empty maps point at patch 0 (top-left); at K>=0.3 (99.8-100% empty) the bars show how often the "
                   "top-left patch touches the target.")
    return save(fig, "fig4_pointing_by_k")


def fig_sparsity(summary, per_image):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(4)
    rows = [next(r for r in summary if r["k"] == str(float(k))) for k in K_KEYS]
    rates = [float(r["empty_map_rate"]) for r in rows]
    axes[0].bar(x, rates, 0.6, color=[K_RAMP[k] for k in K_KEYS], edgecolor=SURF)
    for xi, r, s in zip(x, rates, rows):
        axes[0].text(xi, r + 0.02, f"{r:.1%}\n({s['empty_maps']}/500)", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[0].set_ylim(0, 1.18)
    axes[0].set_title("Empty-map rate (all 49 patches = 0)", loc="left", color=INK)
    k0 = np.asarray([int(r["n_nonzero_patches"]) for r in per_image if r["k"] == "0.0"])
    counts = np.bincount(k0, minlength=13)
    axes[1].bar(range(counts.size), counts, 0.8, color=K_RAMP["0.0"], edgecolor=SURF)
    axes[1].set_xlabel("non-zero patches out of 49 (K = 0)")
    axes[1].set_ylabel("images")
    axes[1].set_title(f"Retained patches at K=0 (mean {k0.mean():.2f}/49)\n(K>=0.3: at most 1 patch in 1 image)",
                      loc="left", color=INK)
    zr = [float(r["zero_score_removed_fraction_mean"]) for r in rows]
    axes[2].bar(x, zr, 0.6, color=[K_RAMP[k] for k in K_KEYS], edgecolor=SURF)
    for xi, v in zip(x, zr):
        axes[2].text(xi, v + 0.02, f"{v:.1%}", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[2].set_ylim(0, 1.12)
    axes[2].set_title("Patches removed at AOPC cut-offs with zero\nRFEM score (chosen by patch-index tie-break)",
                      loc="left", color=INK)
    for ax in (axes[0], axes[2]):
        ax.set_xticks(x, [f"K={k}" for k in K_KEYS])
    fig.tight_layout()
    note(fig, text="CLS-self share of the CLS-row RFEM mass: "
                   + ", ".join(f"K={k} {float(r['cls_sink_mass_mean']):.1%}" for k, r in zip(K_KEYS, rows))
                   + "; pre-filter CLS-self ≈ " + f"{float(rows[0]['prefilter_cls_self_mean']):.2f} per head.")
    return save(fig, "fig5_empty_map_and_retained_patches")


def boxes_for(iid):
    return [[float(r[k]) for k in ("x0", "y0", "x1", "y1")] for r in read(BOXES)
            if r["image_id"] == iid and r["status"] == "approved"]


def overlay_sheet(rec, row, metrics_by_k, processor, crop):
    pil = load_rgb(row["path"])
    crop_img = prepare_model_input(pil, processor)
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.8))
    ax = axes[0]
    ax.imshow(pil)
    l, t, r, b = crop
    ax.add_patch(Rectangle((l, t), r - l, b - t, fill=False, edgecolor=RFEM, linewidth=2))
    for x0, y0, x1, y1 in boxes_for(rec["image_id"]):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=SHAP, linewidth=1.4, linestyle="--"))
    m0 = metrics_by_k["0.0"]
    ax.plot(float(m0["top_centre_x_original_image"]), float(m0["top_centre_y_original_image"]), marker="x",
            color=INK, markersize=10, mew=2.5)
    ax.set_title(f"{rec['image_id']}\nblue: CLIP crop; orange: target ({m0['pointing_target']}); x: K=0 top patch",
                 fontsize=8, loc="left")
    ax.axis("off")
    block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
    vmax = max(max(block[k]["patch_values"]) for k in K_KEYS) or 1.0
    for ax, k in zip(axes[1:], K_KEYS):
        e, m = block[k], metrics_by_k[k]
        grid = np.asarray(e["patch_grid"])
        ax.imshow(crop_img * 0.55)
        ov = np.kron(grid / vmax, np.ones((32, 32)))
        rgba = plt.get_cmap("Blues")(ov)
        rgba[..., 3] = np.where(ov > 0, 0.35 + 0.6 * ov, 0.0)
        ax.imshow(rgba)
        for g in rec["patch_geometry"]:
            v = e["patch_values"][g["index"]]
            if v > 0:
                ax.text(*g["input_centre"], f"{v:.3f}", ha="center", va="center", fontsize=6.5, color=INK,
                        bbox={"boxstyle": "round,pad=0.12", "fc": SURF, "ec": "none", "alpha": 0.85})
        top = int(m["top_patch_index"])
        tr, tc = divmod(top, 7)
        ax.add_patch(Rectangle((tc * 32 - 0.5, tr * 32 - 0.5), 32, 32, fill=False, linewidth=2.2,
                               edgecolor="#0ca30c" if m["pointing_hit"] == "1" else "#d03b3b"))
        status = "EMPTY MAP (index fallback)" if e["is_empty"] else f"{e['n_nonzero_patches']}/49 patches > 0"
        verdict = "HIT" if m["pointing_hit"] == "1" else "MISS"
        ax.set_title(f"K={k}: {status}\ntop patch {top}: pointing {verdict} (15 px); DAUC {float(m['deletion_auc']):.3f} "
                     f"IAUC {float(m['insertion_auc']):.3f}", fontsize=8, loc="left", color=INK)
        ax.axis("off")
    fig.tight_layout()
    return fig


def representative_ids(per_image):
    """Pre-registered smoke images plus, by manifest order, the first K=0 hit, K=0 miss and K=0 empty map."""
    smoke = read_json(EXP / "config" / "smoke_set.json")["ids"]
    k0 = [r for r in per_image if r["k"] == "0.0"]
    picks, rules = list(smoke), {"smoke_set": list(smoke)}
    for name, cond in (("first_k0_hit_nonempty", lambda r: r["pointing_hit"] == "1" and r["is_empty"] == "0"),
                       ("first_k0_miss_nonempty", lambda r: r["pointing_hit"] == "0" and r["is_empty"] == "0"),
                       ("first_k0_empty_map", lambda r: r["is_empty"] == "1")):
        pick = next(r["image_id"] for r in k0 if cond(r) and r["image_id"] not in picks)
        picks.append(pick)
        rules[name] = pick
    order = [r["image_id"] for r in k0]
    return sorted(picks, key=order.index), rules


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    per_image = read(METRICS / "per_image_metrics.csv")
    summary = read(METRICS / "summary_by_k.csv")
    curve_rows = read(METRICS / "curve_points.csv")
    checks = read_json(METRICS / "metric_checks.json")
    shap_rows = read(SHAP_OUT / "per_image_metrics.csv")
    shap_curve_rows = read(SHAP_OUT / "curve_points.csv")
    ci_rows: list[dict] = []
    produced = []
    produced += fig_curves(curve_rows, shap_curve_rows, summary, checks["shap_reference"])
    produced += fig_summary(per_image, shap_rows, summary, ci_rows)
    produced += fig_aopc(summary, checks["shap_reference_aopc_drops"])
    produced += fig_pointing(summary, checks["shap_reference"])
    produced += fig_sparsity(summary, per_image)
    with (METRICS / "bootstrap_ci_by_k.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ci_rows[0]))
        writer.writeheader()
        writer.writerows(ci_rows)

    ids, rules = representative_ids(per_image)
    write_json(EXP / "config" / "representative_overlays.json",
               {"purpose": "Representative 7x7 RFEM overlays", "created_utc": utc_now(), "rules": rules, "ids": ids,
                "note": "smoke set is pre-registered (Prompt 07); the three extra picks depend on K=0 results and "
                        "are chosen by manifest order to show a hit, a miss and an empty map"})
    processor = gen.load_models(gen.load_settings("cpu"))["processor"]
    rows = {r["image_id"]: r for r in gen.image_rows(ids)}
    crops = {r["image_id"]: [float(v) for v in r["crop_box_original"].split(";")] for r in read(SHAP_SUMMARY)}
    by_image = {}
    for r in per_image:
        by_image.setdefault(r["image_id"], {})[r["k"]] = r
    folder = PLOTS / "overlays"
    folder.mkdir(exist_ok=True)
    with PdfPages(PLOTS / "representative_overlays.pdf") as pdf:
        for iid in ids:
            rec = read_json(EXP / "outputs" / "values" / "full" / "records" / f"{iid}.json")
            fig = overlay_sheet(rec, rows[iid], by_image[iid], processor, crops[iid])
            fig.savefig(folder / f"{iid}.png")
            pdf.savefig(fig)
            plt.close(fig)
            produced.append(f"overlays/{iid}.png")
    produced.append("representative_overlays.pdf")
    write_json(PLOTS / "plot_manifest.json", {"files": produced, "representative": rules,
                                              "bootstrap": {"resamples": BOOT, "seed": SEED},
                                              "per_image_sheets": "not generated (optional); per-image curves are in "
                                                                  "outputs/metrics/curve_points.csv"})
    print(len(produced), "files;", rules)
    return 0


if __name__ == "__main__":
    sys.exit(main())
