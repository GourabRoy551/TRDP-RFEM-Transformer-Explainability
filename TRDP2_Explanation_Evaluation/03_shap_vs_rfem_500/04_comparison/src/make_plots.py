"""Prompt 09 figures: SHAP-vs-RFEM overviews, paired improvement vs K, sparsity, vision curves, paired explanations
and overlays, runtime/cost. Summary figures as PNG + PDF; paired explanation pages as PNG + one PDF book each.

Colours (validated with the dataviz palette checker on the light surface): SHAP #eb6834; RFEM K ramp
#86b6ef/#3987e5/#1c5cab/#0d366b; model identity (fig3, fig7) blue #2a78d6, orange #eb6834, aqua #1baf7a in that fixed
order with direct labels; SHAP signed values use the blue <-> red diverging pair with a grey midpoint.

Run (from rfem_500_experiments/):
    & '__RFEM_PYTHON__' comparison\\src\\make_plots.py
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COMP, EXPERIMENTS, K_KEYS, MODEL_LABEL, SHAP_TEXT_KEY, TEXT_METRICS, TEXT_SHAP,  # noqa: E402
                    VISION_METRICS, VISION_SHAP_METRICS, VISION_SHAP_VALUES, jsonl, read_csv, read_json, write_json)

PLOTS = COMP / "plots"
SHAP_C = "#eb6834"
K_RAMP = {"0.0": "#86b6ef", "0.3": "#3987e5", "0.5": "#1c5cab", "1.0": "#0d366b"}
MODEL_C = {"bert": "#2a78d6", "clip_text": "#eb6834", "clip_vision": "#1baf7a"}
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#d03b3b", "#f0efec", "#2a78d6"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "savefig.bbox": "tight", "savefig.dpi": 200,
})
FOOT = {"bert": "RFEM = literal_trdp1 (binary filter). Empty maps: 3% / 10% / 17% / 51% at K = 0 / 0.3 / 0.5 / 1.0.",
        "clip_text": "All 500 RFEM maps are empty at every K: RFEM columns are the positional fallback (not RFEM evidence). "
                     "AOPC means unstable (73 margins < 1e-3).",
        "clip_vision": "Empty maps: 15% at K = 0, 99.8-100% at K >= 0.3 (patch-index fallback; pointing uses patch 0)."}


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(PLOTS / f"{stem}.{ext}")
    plt.close(fig)
    return [f"{stem}.png", f"{stem}.pdf"]


def arrow(direction):
    return "↑ higher is better" if direction == "higher" else "↓ lower is better"


def fig_overview(model, table):
    metrics = TEXT_METRICS if model != "clip_vision" else VISION_METRICS
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.9))
    cols = ["SHAP"] + [f"RFEM K={k}" for k in K_KEYS]
    colors = [SHAP_C] + [K_RAMP[k] for k in K_KEYS]
    for ax, (col, label, direction) in zip(axes, metrics):
        row = next(r for r in table if r["model"] == model and r["row"] == col)
        vals = [float(row[c]) for c in cols]
        ax.bar(range(5), vals, 0.7, color=colors, edgecolor=SURF)
        lo = min(0.0, min(vals))
        span = max(vals) - lo
        for x, v in zip(range(5), vals):
            ax.text(x, v + span * 0.02 if v >= 0 else v - span * 0.02, f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
        ax.axhline(0, color=AXIS, linewidth=1)
        top = max(0.0, max(vals))
        span = top - lo
        ax.set_ylim(lo - (span * 0.12 if lo < 0 else 0), top + span * 0.15)  # zero always on the axis
        ax.set_xticks(range(5), ["SHAP", "K=0", "K=0.3", "K=0.5", "K=1"], fontsize=8)
        unstable = "\n(mean unstable: near-zero margins)" if model == "clip_text" and col == "deletion_aopc" else ""
        ax.set_title(f"{label}\n{arrow(direction)}{unstable}", loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    fig.suptitle(f"{MODEL_LABEL[model]}: SHAP vs RFEM (means over 500{' / 468' if model != 'clip_vision' else ''})",
                 x=0.01, ha="left", color=INK, y=1.02)
    fig.tight_layout()
    fig.text(0.01, -0.04, FOOT[model], fontsize=8.5, color=INK2)
    return save(fig, f"fig1_overview_{model}")


def fig_paired(model, paired):
    metrics = TEXT_METRICS if model != "clip_vision" else VISION_METRICS
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics), 3.7))
    x = np.arange(4)
    for ax, (col, label, direction) in zip(axes, metrics):
        for variant, style, marker, name in (("literal_trdp1", "-", "o", "literal_trdp1"),
                                             ("bert_value_preserving", "--", "s", "value-preserving (sensitivity)")):
            rows = [next((p for p in paired if p["model"] == model and p["metric"] == col and p["rfem_variant"] == variant
                          and p["k"] == k), None) for k in K_KEYS]
            if rows[0] is None:
                continue
            m = np.asarray([float(r["improvement_mean"]) for r in rows])
            lo = np.asarray([float(r["improvement_ci95_low"]) for r in rows])
            hi = np.asarray([float(r["improvement_ci95_high"]) for r in rows])
            off = -0.05 if variant == "literal_trdp1" else 0.05
            ax.errorbar(x + off, m, yerr=[m - lo, hi - m], color="#2a78d6" if variant == "literal_trdp1" else "#1baf7a",
                        linestyle=style, marker=marker, markeredgecolor=SURF, capsize=3, elinewidth=1, label=name)
        ax.axhline(0, color=INK2, linewidth=1)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, max(y1, 0.0) + 0.12 * (max(y1, 0.0) - y0))  # headroom above zero
        ax.set_xticks(x, ["K=0", "K=0.3", "K=0.5", "K=1"])
        ax.set_title(f"{label}\nimprovement ({'RFEM−SHAP' if direction == 'higher' else 'SHAP−RFEM'})", loc="left", color=INK)
        ax.text(0.98, 0.98, "↑ RFEM better", transform=ax.transAxes, va="top", ha="right", fontsize=7.5, color=MUTED)
    if model == "bert":
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower right", ncol=2, fontsize=8, labelcolor=INK, bbox_to_anchor=(1.0, -0.08))
    fig.suptitle(f"{MODEL_LABEL[model]}: paired per-sample improvement of RFEM over SHAP vs K (mean, 95% bootstrap CI; "
                 f"below 0 = SHAP better)", x=0.01, ha="left", color=INK, y=1.03)
    fig.tight_layout()
    fig.text(0.01, -0.05, FOOT[model], fontsize=8.5, color=INK2)
    return save(fig, f"fig2_paired_improvement_vs_k_{model}")


def fig_sparsity(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(4)
    markers = {"bert": ("o", 7, "-"), "clip_text": ("s", 9, "--"), "clip_vision": ("^", 7, "-")}
    for model in ("bert", "clip_text", "clip_vision"):
        marker, size, style = markers[model]
        for ax, row in zip(axes, ("empty_map_rate", "retained_fraction")):
            r = next(t for t in table if t["model"] == model and t["row"] == row)
            v = [float(r[f"RFEM K={k}"]) for k in K_KEYS]
            ax.plot(x, v, color=MODEL_C[model], marker=marker, markersize=size, linestyle=style,
                    markeredgecolor=SURF, label=MODEL_LABEL[model])
    axes[0].set_title("Empty-map rate (SHAP: 0 for all models)", loc="left", color=INK)
    axes[1].set_title("Mean retained fraction (SHAP: 1.0 for all models)", loc="left", color=INK)
    for ax, loc in zip(axes, ("lower right", "upper right")):
        ax.set_xticks(x, ["K=0", "K=0.3", "K=0.5", "K=1"])
        ax.set_ylim(-0.03, 1.08)
        ax.legend(fontsize=8, labelcolor=INK, loc=loc)
    fig.tight_layout()
    fig.text(0.01, -0.03, "Retained = share of content words (text) or of the 49 patches (vision) with a non-zero score. "
                          "CLIP Text (dashed, squares) is 1.0 empty / 0.0 retained at every K and overlaps CLIP Vision at K>=0.3.",
             fontsize=8.5, color=INK2)
    return save(fig, "fig3_empty_map_and_sparsity")


def mean_curve(rows, key=None):
    by = {}
    for r in rows:
        if key is not None and r["k"] != key:
            continue
        s = int(r["step"])
        by.setdefault(s, ([], []))
        by[s][0].append(float(r["deletion_score"]))
        by[s][1].append(float(r["insertion_score"]))
    steps = sorted(by)
    return np.asarray(steps) / 49, np.asarray([np.mean(by[s][0]) for s in steps]), np.asarray([np.mean(by[s][1]) for s in steps])


def fig_vision_curves(table):
    shap_rows = read_csv(VISION_SHAP_METRICS / "outputs" / "curve_points.csv")
    rfem_rows = read_csv(EXPERIMENTS["clip_vision"] / "outputs" / "metrics" / "curve_points.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x, d, i = mean_curve(shap_rows)
    get = lambda row, c: float(next(t for t in table if t["model"] == "clip_vision" and t["row"] == row)[c])  # noqa: E731
    axes[0].plot(x, d, color=SHAP_C, label=f"SHAP (AUC {get('deletion_auc', 'SHAP'):.3f})")
    axes[1].plot(x, i, color=SHAP_C, label=f"SHAP (AUC {get('insertion_auc', 'SHAP'):.3f})")
    for k in K_KEYS:
        x, d, i = mean_curve(rfem_rows, k)
        style = "-" if k == "0.0" else (0, (2 + K_KEYS.index(k), 2))
        axes[0].plot(x, d, color=K_RAMP[k], linestyle=style, label=f"RFEM K={k} (AUC {get('deletion_auc', f'RFEM K={k}'):.3f})")
        axes[1].plot(x, i, color=K_RAMP[k], linestyle=style, label=f"RFEM K={k} (AUC {get('insertion_auc', f'RFEM K={k}'):.3f})")
    axes[0].set_title("CLIP Vision mean deletion curve (↓ lower AUC is better)", loc="left", color=INK)
    axes[1].set_title("CLIP Vision mean insertion curve (↑ higher AUC is better)", loc="left", color=INK)
    for ax in axes:
        ax.set_xlabel("fraction of the 49 patches blurred / restored")
        ax.set_ylabel("cosine to the original image embedding")
        ax.legend(fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.text(0.01, -0.03, FOOT["clip_vision"], fontsize=8.5, color=INK2)
    return save(fig, "fig4_vision_mean_faithfulness_curves")


def text_panel(ax, words, content, values, title, signed):
    y = np.arange(len(words))
    vmax = max(abs(v) for v in values) or 1.0
    if signed:
        colors = [DIVERGING(TwoSlopeNorm(0, -vmax, vmax)(v)) if c else GRID for v, c in zip(values, content)]
    else:
        colors = [K_RAMP["0.0"] if c else GRID for c in content]
    ax.barh(y, values, 0.7, color=colors, edgecolor=SURF, linewidth=0.6)
    for yi, v in zip(y, values):
        if v != 0:
            ax.text(v + (vmax * 0.02 if v >= 0 else -vmax * 0.02), yi, f"{v:.3g}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=6.5, color=INK)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(y, [w if c else f"{w} (punct.)" for w, c in zip(words, content)], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-vmax * 1.35 if signed else 0, vmax * 1.35)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, symmetric=signed))
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.grid(axis="y", visible=False)


def fig_paired_text(ids):
    pages = []
    folder = PLOTS / "paired_text"
    folder.mkdir(exist_ok=True)
    shap_records = {key: {r["sentence_id"]: r for r in jsonl(TEXT_SHAP / "outputs" / "checkpoints" /
                                                             f"{SHAP_TEXT_KEY[key]}_shap_records.jsonl")}
                    for key in ("bert", "clip_text")}
    with PdfPages(PLOTS / "fig5_paired_text_explanations.pdf") as pdf:
        for sid in ids:
            n = len(shap_records["bert"][sid]["words"])
            fig, axes = plt.subplots(1, 4, figsize=(17, max(3.4, 0.2 * n + 1.8)))
            for j, key in enumerate(("bert", "clip_text")):
                s = shap_records[key][sid]
                rec = read_json(EXPERIMENTS[key] / "outputs" / "values" / "full" / "records" / f"{sid}.json")
                words, content = s["words"], s["is_content"]
                phi = [v[2] for v in s["word_values"]]
                rfem = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["word_scores"]
                empty = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["is_empty"]
                text_panel(axes[2 * j], words, content, phi,
                           f"{MODEL_LABEL[key]} SHAP φ (POS−NEG margin)\nblue supports POS, red supports NEG", True)
                text_panel(axes[2 * j + 1], words, content, rfem,
                           f"{MODEL_LABEL[key]} RFEM K=0" + ("\nEMPTY MAP (all content scores 0)" if empty else
                                                             "\nword score (≥ 0, sign-free)"), False)
            rec = read_json(EXPERIMENTS["bert"] / "outputs" / "values" / "full" / "records" / f"{sid}.json")
            clip_rec = read_json(EXPERIMENTS["clip_text"] / "outputs" / "values" / "full" / "records" / f"{sid}.json")
            fig.suptitle(f"{sid} gold {rec['gold_label']}; BERT predicts {rec['model_output']['prediction']}, CLIP "
                         f"predicts {clip_rec['model_output']['prediction']}\n\"" + "\n".join(textwrap.wrap(rec['text'], 160)) + "\"",
                         x=0.01, ha="left", fontsize=9.5, color=INK)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fig.savefig(folder / f"{sid}.png")
            pdf.savefig(fig)
            plt.close(fig)
            pages.append(f"paired_text/{sid}.png")
    return pages + ["fig5_paired_text_explanations.pdf"]


def fig_paired_vision(ids):
    sys.path.insert(0, str(EXPERIMENTS["clip_vision"] / "src"))
    import generate as vgen  # noqa: E402
    from model_wrapper import load_rgb, prepare_model_input  # noqa: E402

    processor = vgen.load_models(vgen.load_settings("cpu"))["processor"]
    arrays = np.load(VISION_SHAP_VALUES / "shap_arrays.npz")
    rows = {r["image_id"]: r for r in vgen.image_rows(ids)}
    rfem_metrics = {(r["image_id"], r["k"]): r for r in read_csv(EXPERIMENTS["clip_vision"] / "outputs" / "metrics" / "per_image_metrics.csv")}
    shap_metrics = {r["image_id"]: r for r in read_csv(VISION_SHAP_METRICS / "outputs" / "per_image_metrics.csv")}
    folder = PLOTS / "paired_vision"
    folder.mkdir(exist_ok=True)
    pages = []
    with PdfPages(PLOTS / "fig6_paired_vision_overlays.pdf") as pdf:
        for iid in ids:
            crop = prepare_model_input(load_rgb(rows[iid]["path"]), processor)
            shap_grid = np.asarray(arrays[f"{iid}_patch_shap"]).reshape(7, 7)
            rec = read_json(EXPERIMENTS["clip_vision"] / "outputs" / "values" / "full" / "records" / f"{iid}.json")
            rfem_grid = np.asarray(rec["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["patch_grid"])
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
            axes[0].imshow(crop)
            axes[0].set_title(f"{iid}\nmodel input (224×224 crop)", loc="left", fontsize=8.5)
            for ax, grid, name, top, hit, cmap, norm in (
                    (axes[1], shap_grid, "SHAP patch values", int(shap_metrics[iid]["max_shap_patch_index"]),
                     shap_metrics[iid]["pointing_game_hit"] == "1", DIVERGING,
                     TwoSlopeNorm(0, -max(abs(shap_grid).max(), 1e-9), max(abs(shap_grid).max(), 1e-9))),
                    (axes[2], rfem_grid, "RFEM K=0 patch values", int(rfem_metrics[(iid, "0.0")]["top_patch_index"]),
                     rfem_metrics[(iid, "0.0")]["pointing_hit"] == "1", plt.get_cmap("Blues"),
                     plt.Normalize(0, max(rfem_grid.max(), 1e-9)))):
                ax.imshow(crop * 0.5)
                rgba = cmap(norm(np.kron(grid, np.ones((32, 32)))))
                rgba[..., 3] = 0.65 if name.startswith("SHAP") else np.where(np.kron(grid, np.ones((32, 32))) > 0, 0.75, 0.0)
                ax.imshow(rgba)
                for p in range(49):
                    v = grid.reshape(-1)[p]
                    if v != 0 and (name.startswith("RFEM") or abs(v) >= np.sort(np.abs(grid.reshape(-1)))[-5]):
                        ax.text((p % 7) * 32 + 16, (p // 7) * 32 + 16, f"{v:.3f}", ha="center", va="center", fontsize=6.5,
                                color=INK, bbox={"boxstyle": "round,pad=0.1", "fc": SURF, "ec": "none", "alpha": 0.85})
                tr, tc = divmod(top, 7)
                ax.add_patch(Rectangle((tc * 32 - 0.5, tr * 32 - 0.5), 32, 32, fill=False, linewidth=2.4,
                                       edgecolor="#0ca30c" if hit else "#d03b3b"))
                extra = " (EMPTY: index fallback)" if name.startswith("RFEM") and rec["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["is_empty"] else ""
                ax.set_title(f"{name}{extra}\ntop patch {top}: pointing {'HIT' if hit else 'MISS'} (15 px)", loc="left", fontsize=8.5)
            for ax in axes:
                ax.axis("off")
            fig.text(0.01, 0.01, "SHAP: blue = patch supports the original embedding, red = opposes (top-5 |values| labelled); "
                                 "RFEM: values ≥ 0. Green/red square = top patch hit/miss.", fontsize=7.5, color=INK2)
            fig.tight_layout(rect=(0, 0.04, 1, 1))
            fig.savefig(folder / f"{iid}.png")
            pdf.savefig(fig)
            plt.close(fig)
            pages.append(f"paired_vision/{iid}.png")
    return pages + ["fig6_paired_vision_overlays.pdf"]


def fig_runtime(runtime):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    models = ["bert", "clip_text", "clip_vision"]
    x = np.arange(3)
    w = 0.36
    for ax, stage, field, title, log in (
            (axes[0], "explanation_generation", "per_sample_mean_s", "Explanation generation: seconds per sample", True),
            (axes[1], "explanation_generation", "model_evaluations_per_sample_mean", "Explanation generation: model evaluations per sample", True),
            (axes[2], "metric_rescoring", "total_s", "Metric re-scoring only: total seconds (500 samples)", False)):
        shap = [float(next(r for r in runtime if r["model"] == m and r["stage"] == stage and r["method"].startswith("SHAP"))[field]) for m in models]
        rfem = [float(next(r for r in runtime if r["model"] == m and r["stage"] == stage and r["method"].startswith("RFEM"))[field]) for m in models]
        ax.bar(x - w / 2, shap, w, color=SHAP_C, label="SHAP", edgecolor=SURF)
        ax.bar(x + w / 2, rfem, w, color="#2a78d6", label="RFEM", edgecolor=SURF)
        for xi, a, b in zip(x, shap, rfem):
            ax.text(xi - w / 2, a, f"{a:.3g}", ha="center", va="bottom", fontsize=7.5, color=INK2)
            ax.text(xi + w / 2, b, f"{b:.3g}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        if log:
            ax.set_yscale("log")
        ax.set_xticks(x, [MODEL_LABEL[m] for m in models])
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.text(0.01, -0.05, "Devices differ: SHAP explanations ran on CUDA, RFEM generation on CPU (TRDP1 reference device); "
                          "model evaluations per sample are device-independent. RFEM re-scoring covers 4 K + the SHAP "
                          "reproduction harness (repeated K≥0.3 rankings re-used for vision).", fontsize=8.5, color=INK2)
    return save(fig, "fig7_runtime_and_cost")


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    table = read_csv(COMP / "summary_tables.csv")
    paired = read_csv(COMP / "paired_comparisons.csv")
    runtime = read_csv(COMP / "data" / "runtime_comparison.csv")
    produced = []
    for model in ("bert", "clip_text", "clip_vision"):
        produced += fig_overview(model, table)
        produced += fig_paired(model, paired)
    produced += fig_sparsity(table)
    produced += fig_vision_curves(table)
    text_ids = read_json(EXPERIMENTS["bert"] / "config" / "representative_sentences.json")["ids"]
    vision_ids = read_json(EXPERIMENTS["clip_vision"] / "config" / "representative_overlays.json")["ids"]
    produced += fig_paired_text(text_ids)
    produced += fig_paired_vision(vision_ids)
    produced += fig_runtime(runtime)
    write_json(PLOTS / "plot_manifest.json", {"files": produced, "text_ids": text_ids, "vision_ids": vision_ids})
    print(len(produced), "files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
