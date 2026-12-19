"""Prompt 04 figures for BERT RFEM (summary plots as PNG + PDF; token bars as PNG + one multi-page PDF per set).

Colours (validated with the dataviz palette checker, light surface): K is ordinal -> one blue ramp
(#86b6ef, #3987e5, #1c5cab, #0d366b); categorical identity: RFEM primary blue #2a78d6, SHAP reference orange
#eb6834, sensitivity variant aqua #1baf7a (always with a dashed line + distinct marker + legend).

Run:
    & '__RFEM_PYTHON__' bert_rfem_500\\src\\make_plots.py
"""

from __future__ import annotations

import csv
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "shared" / "src"))
from p01_paths import read_json, write_json  # noqa: E402

METRICS = EXP / "outputs" / "metrics"
PLOTS = EXP / "outputs" / "plots"
SHAP_METRICS = ROOT.parent / "bert_clip_shap_faithfulness_metrics" / "outputs" / "per_sentence_metrics.csv"
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
K_RAMP = {"0.0": "#86b6ef", "0.3": "#3987e5", "0.5": "#1c5cab", "1.0": "#0d366b"}
RFEM, SHAP, SENS = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FRACTIONS = ["f10", "f20", "f30", "f50"]
HEADLINE = [("comprehensiveness", "Comprehensiveness", "higher"), ("sufficiency", "Sufficiency", "lower"),
            ("deletion_aopc", "Deletion AOPC", "higher"), ("rationale_precision", "Rationale precision", "higher"),
            ("rationale_recall", "Rationale recall", "higher"), ("rationale_f1", "Rationale F1", "higher")]
BOOT = 2000
SEED = 20261003

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb", "savefig.bbox": "tight", "savefig.dpi": 200,
    "lines.linewidth": 2, "lines.markersize": 7,
})


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def arrow(direction: str) -> str:
    return "↑ higher is better" if direction == "higher" else "↓ lower is better"


def values(rows, variant, k, col, evaluated_only=False):
    out = []
    for r in rows:
        if r["variant"] == variant and r["k"] == k and r[col] != "NA":
            if evaluated_only and r["rationale_evaluated"] != "1":
                continue
            out.append(float(r[col]))
    return np.asarray(out)


def shap_values(shap_rows, col):
    return np.asarray([float(r[col]) for r in shap_rows if r[col] != "NA"])


def bootstrap_ci(x: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(BOOT, len(x)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def save(fig, stem: str) -> list[str]:
    paths = [PLOTS / f"{stem}.png", PLOTS / f"{stem}.pdf"]
    for p in paths:
        fig.savefig(p)
    plt.close(fig)
    return [p.name for p in paths]


def fig_metric_by_k(rows, shap_rows, ci_rows) -> list[str]:
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    x = np.arange(len(K_KEYS))
    for ax, (col, label, direction) in zip(axes.flat, HEADLINE):
        for variant, color, style, marker, name in (("literal_trdp1", RFEM, "-", "o", "RFEM literal_trdp1 (binary)"),
                                                    ("bert_value_preserving", SENS, "--", "s",
                                                     "RFEM value-preserving (sensitivity)")):
            means, lo, hi = [], [], []
            for i, k in enumerate(K_KEYS):
                v = values(rows, variant, k, col)
                ci = bootstrap_ci(v, SEED + i)
                means.append(v.mean())
                lo.append(v.mean() - ci[0])
                hi.append(ci[1] - v.mean())
                ci_rows.append({"variant": variant, "k": float(k), "metric": col, "n": len(v), "mean": v.mean(),
                                "ci95_low": ci[0], "ci95_high": ci[1], "bootstrap_resamples": BOOT})
            offset = -0.06 if variant == "literal_trdp1" else 0.06
            ax.errorbar(x + offset, means, yerr=[lo, hi], color=color, linestyle=style, marker=marker,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5, capsize=3, elinewidth=1, label=name)
        s = shap_values(shap_rows, col)
        ax.axhline(s.mean(), color=SHAP, linestyle=":", linewidth=2, label="SHAP (reference)")
        ax.annotate(f"SHAP {s.mean():.3f}", xy=(x[-1] + 0.15, s.mean()), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", color=INK2, fontsize=8)
        ax.set_xticks(x, [f"K={k}" for k in K_KEYS])
        ax.set_title(f"{label}\n{arrow(direction)}", color=INK, loc="left")
        ax.set_xlim(-0.4, len(K_KEYS) - 0.6)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), labelcolor=INK)
    fig.suptitle("BERT RFEM text metrics by K (means over 500 sentences; rationale over 468; 95% bootstrap CI)",
                 color=INK, x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return save(fig, "fig1_metric_by_k")


def fig_distributions(rows, shap_rows) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (col, label, direction) in zip(axes, HEADLINE[:2]):
        data = [shap_values(shap_rows, col)] + [values(rows, "literal_trdp1", k, col) for k in K_KEYS]
        colors = [SHAP] + [K_RAMP[k] for k in K_KEYS]
        parts = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                           medianprops={"color": INK, "linewidth": 1.5},
                           flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": MUTED,
                                       "markeredgecolor": "none", "alpha": 0.6},
                           whiskerprops={"color": INK2}, capprops={"color": INK2})
        for patch, c in zip(parts["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_edgecolor("#fcfcfb")
        for i, d in enumerate(data, start=1):
            ax.plot(i, d.mean(), marker="D", color="#fcfcfb", markeredgecolor=INK, markersize=6)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(range(1, 6), ["SHAP"] + [f"RFEM\nK={k}" for k in K_KEYS])
        ax.set_title(f"{label} per sentence ({arrow(direction)})", loc="left", color=INK)
        ax.set_ylabel("score / S_model (BERT S = 6.06 logits)")
    fig.text(0.01, -0.02, "Boxes: quartiles; line: median; diamond: mean; literal_trdp1 filter. "
             "Empty RFEM maps are included (positional fallback ranking).", color=INK2, fontsize=8)
    fig.tight_layout()
    return save(fig, "fig2_comprehensiveness_sufficiency_distributions")


def fig_aopc(rows, shap_rows, by_fraction) -> list[str]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    data = [shap_values(shap_rows, "deletion_aopc")] + [values(rows, "literal_trdp1", k, "deletion_aopc") for k in K_KEYS]
    parts = ax1.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": INK, "linewidth": 1.5}, whiskerprops={"color": INK2},
                        capprops={"color": INK2})
    for patch, c in zip(parts["boxes"], [SHAP] + [K_RAMP[k] for k in K_KEYS]):
        patch.set_facecolor(c)
        patch.set_edgecolor("#fcfcfb")
    for i, d in enumerate(data, start=1):
        ax1.plot(i, d.mean(), marker="D", color="#fcfcfb", markeredgecolor=INK, markersize=6)
    ax1.axhline(0, color=AXIS, linewidth=1)
    ax1.set_xticks(range(1, 6), ["SHAP"] + [f"RFEM\nK={k}" for k in K_KEYS])
    ax1.set_title("Deletion AOPC per sentence (↑ higher is better)", loc="left", color=INK)
    ax1.set_ylabel("mean normalized decision-score drop")
    ax1.text(0.01, 0.01, "outliers beyond whiskers not drawn", transform=ax1.transAxes, color=MUTED, fontsize=8)
    fr = [0.1, 0.2, 0.3, 0.5]
    shap_curve = [np.mean([float(r[f"deletion_normalized_drop_{f}"]) for r in shap_rows]) for f in FRACTIONS]
    ax2.plot(fr, shap_curve, color=SHAP, marker="o", markeredgecolor="#fcfcfb", label="SHAP (reference)")
    for k in K_KEYS:
        curve = [float(r["deletion_normalized_drop"]) for r in by_fraction
                 if r["variant"] == "literal_trdp1" and r["k"] == k]
        ax2.plot(fr, curve, color=K_RAMP[k], marker="o", markeredgecolor="#fcfcfb", label=f"RFEM K={k}")
    ax2.set_xticks(fr, ["10%", "20%", "30%", "50%"])
    ax2.set_xlabel("fraction of content words deleted")
    ax2.set_ylabel("mean normalized drop")
    ax2.set_title("Deletion curve by fraction (↑ higher is better)", loc="left", color=INK)
    ax2.legend(loc="upper left", fontsize=8, labelcolor=INK)
    ax2.set_xlim(0.07, 0.53)
    fig.tight_layout()
    return save(fig, "fig3_deletion_aopc")


def fig_rationale(summary, shap_rows) -> list[str]:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    metrics = [("rationale_precision", "Precision"), ("rationale_recall", "Recall"), ("rationale_f1", "F1")]
    width = 0.15
    x = np.arange(len(metrics))
    series = [("SHAP (reference)", SHAP, [shap_values(shap_rows, m).mean() for m, _ in metrics])]
    for k in K_KEYS:
        s = next(r for r in summary if r["variant"] == "literal_trdp1" and r["k"] == str(float(k)))
        series.append((f"RFEM K={k}", K_RAMP[k], [float(s[m]) for m, _ in metrics]))
    for i, (name, color, vals) in enumerate(series):
        pos = x + (i - 2) * (width + 0.01)
        ax.bar(pos, vals, width, color=color, label=name, edgecolor="#fcfcfb", linewidth=1)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [m for _, m in metrics])
    ax.set_ylabel("mean over 468 sentences")
    ax.set_title("SST lexical-proxy rationale agreement by K (↑ higher is better)", loc="left", color=INK)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, labelcolor=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return save(fig, "fig4_rationale_by_k")


def fig_sparsity(rows, summary) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    prim = [next(r for r in summary if r["variant"] == "literal_trdp1" and r["k"] == str(float(k))) for k in K_KEYS]
    x = np.arange(len(K_KEYS))
    rates = [float(s["empty_map_rate"]) for s in prim]
    axes[0].bar(x, rates, 0.6, color=[K_RAMP[k] for k in K_KEYS], edgecolor="#fcfcfb")
    for xi, r, s in zip(x, rates, prim):
        axes[0].text(xi, r + 0.01, f"{r:.1%}\n({s['empty_maps']}/500)", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[0].set_ylim(0, max(rates) * 1.3)
    axes[0].set_title("Empty-map rate (no content word survives)", loc="left", color=INK)
    data = [values(rows, "literal_trdp1", k, "retained_word_fraction") for k in K_KEYS]
    parts = axes[1].boxplot(data, widths=0.55, patch_artist=True, medianprops={"color": INK, "linewidth": 1.5},
                            whiskerprops={"color": INK2}, capprops={"color": INK2},
                            flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": MUTED,
                                        "markeredgecolor": "none"})
    for patch, k in zip(parts["boxes"], K_KEYS):
        patch.set_facecolor(K_RAMP[k])
        patch.set_edgecolor("#fcfcfb")
    for i, d in enumerate(data, start=1):
        axes[1].plot(i, d.mean(), marker="D", color="#fcfcfb", markeredgecolor=INK, markersize=6)
    axes[1].set_title("Retained-word fraction per sentence", loc="left", color=INK)
    zeros = [float(s["mean_zero_score_selected_fraction"]) for s in prim]
    axes[2].bar(x, zeros, 0.6, color=[K_RAMP[k] for k in K_KEYS], edgecolor="#fcfcfb")
    for xi, z in zip(x, zeros):
        axes[2].text(xi, z + 0.01, f"{z:.1%}", ha="center", va="bottom", fontsize=8, color=INK2)
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title("Selected top-k words with zero RFEM score\n(chosen by positional tie-break)", loc="left",
                      color=INK)
    for ax in (axes[0], axes[2]):
        ax.set_xticks(x, [f"K={k}" for k in K_KEYS])
    axes[1].set_xticks(range(1, 5), [f"K={k}\nmean {d.mean():.3f}" for k, d in zip(K_KEYS, data)])
    fig.tight_layout()
    return save(fig, "fig5_empty_map_and_retained_words")


def token_bar_page(rec: dict, title_prefix: str):
    units = rec["units"]
    words, content = units["words"], units["is_content"]
    n = len(words)
    fig, axes = plt.subplots(1, 4, figsize=(15, max(3.2, 0.24 * n + 1.6)), sharey=True)
    block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
    vmax = max(max(block[k]["word_scores"]) for k in K_KEYS) or 1.0
    y = np.arange(n)
    for ax, k in zip(axes, K_KEYS):
        e = block[k]
        scores = e["word_scores"]
        colors = [K_RAMP[k] if c else GRID for c in content]
        ax.barh(y, scores, 0.7, color=colors, edgecolor="#fcfcfb", linewidth=0.8)
        for yi, s, c in zip(y, scores, content):
            if s > 0:
                ax.text(s + vmax * 0.02, yi, f"{s:.3f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0, vmax * 1.32)
        d = e["word_diagnostics"]
        status = "EMPTY MAP (all content scores 0)" if e["is_empty"] else f"{d['n_nonzero']}/{d['n_units']} content words > 0"
        ax.set_title(f"K = {k}\n{status}", loc="left", fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("RFEM word score (Σ head weights)")
    axes[0].set_yticks(y, [w if c else f"{w}  (punct.)" for w, c in zip(words, content)], fontsize=8)
    axes[0].invert_yaxis()
    mo = rec["model_output"]
    text = "\n".join(textwrap.wrap(rec["text"], 150))
    fig.suptitle(f"{title_prefix}{rec['sentence_id']}  gold {rec['gold_label']}, BERT predicts {mo['prediction']} "
                 f"(margin {mo['margin']:+.2f})\n\"{text}\"", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def token_bars(records: list[dict], stem: str, prefix: str) -> list[str]:
    folder = PLOTS / "token_bars"
    folder.mkdir(exist_ok=True)
    names = []
    with PdfPages(PLOTS / f"{stem}.pdf") as pdf:
        for rec in records:
            fig = token_bar_page(rec, prefix)
            png = folder / f"{stem}_{rec['sentence_id']}.png"
            fig.savefig(png)
            pdf.savefig(fig)
            plt.close(fig)
            names.append(f"token_bars/{png.name}")
    return names + [f"{stem}.pdf"]


def main() -> int:
    PLOTS.mkdir(parents=True, exist_ok=True)
    rows = read(METRICS / "per_sentence_metrics.csv")
    summary = read(METRICS / "summary_by_k.csv")
    by_fraction = read(METRICS / "aggregate_by_fraction.csv")
    by_fraction = [dict(r, k=K_KEYS[[0.0, 0.3, 0.5, 1.0].index(float(r["k"]))]) for r in by_fraction]
    shap_rows = [r for r in read(SHAP_METRICS) if r["model"] == "bert"]
    ci_rows: list[dict] = []
    produced = []
    produced += fig_metric_by_k(rows, shap_rows, ci_rows)
    produced += fig_distributions(rows, shap_rows)
    produced += fig_aopc(rows, shap_rows, by_fraction)
    produced += fig_rationale(summary, shap_rows)
    produced += fig_sparsity(rows, summary)
    with (METRICS / "bootstrap_ci_by_k.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ci_rows[0]))
        writer.writeheader()
        writer.writerows(ci_rows)

    reg_dir = EXP / "outputs" / "values" / "smoke" / "regression_S1_S10" / "records"
    regression = [read_json(reg_dir / f"S{i}.json") for i in range(1, 11)]
    reps = read_json(EXP / "config" / "representative_sentences.json")["ids"]
    full = EXP / "outputs" / "values" / "full" / "records"
    representative = [read_json(full / f"{sid}.json") for sid in reps]
    produced += token_bars(regression, "token_bars_S1_S10", "TRDP1 regression ")
    produced += token_bars(representative, "token_bars_representative", "")
    write_json(PLOTS / "plot_manifest.json", {"files": produced, "representative_ids": reps,
                                              "bootstrap": {"resamples": BOOT, "seed": SEED}})
    for name in produced:
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
