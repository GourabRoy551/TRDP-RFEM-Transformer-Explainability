"""Prompt 06 figures for CLIP Text RFEM (summary plots PNG + PDF; token bars PNG + one multi-page PDF per set).

Same plot families as BERT plus a BOS-sink / empty-map diagnostic. Colours as in the BERT figures (validated with
the dataviz palette checker): K ramp #86b6ef/#3987e5/#1c5cab/#0d366b, RFEM #2a78d6, SHAP reference #eb6834.
Every RFEM map is empty, so every RFEM ranking is the positional fallback; the figures state this explicitly.

Run (from rfem_500_experiments/):
    & '__RFEM_PYTHON__' clip_text_rfem_500\\src\\make_plots.py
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
FULL = EXP / "outputs" / "values" / "full"
SHAP_METRICS = ROOT.parent / "bert_clip_shap_faithfulness_metrics" / "outputs" / "per_sentence_metrics.csv"
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
K_RAMP = {"0.0": "#86b6ef", "0.3": "#3987e5", "0.5": "#1c5cab", "1.0": "#0d366b"}
RFEM, SHAP = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
FRACTIONS = ["f10", "f20", "f30", "f50"]
HEADLINE = [("comprehensiveness", "Comprehensiveness", "higher"), ("sufficiency", "Sufficiency", "lower"),
            ("deletion_aopc", "Deletion AOPC", "higher"), ("rationale_precision", "Rationale precision", "higher"),
            ("rationale_recall", "Rationale recall", "higher"), ("rationale_f1", "Rationale F1", "higher")]
EMPTY_NOTE = "All 500 RFEM maps are empty at every K: RFEM rankings = positional fallback (identical across K)."
BOOT, SEED = 2000, 20261003

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "savefig.bbox": "tight", "savefig.dpi": 200,
    "lines.linewidth": 2, "lines.markersize": 7,
})


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def arrow(direction: str) -> str:
    return "↑ higher is better" if direction == "higher" else "↓ lower is better"


def values(rows, k, col):
    return np.asarray([float(r[col]) for r in rows if r["k"] == k and r[col] != "NA"])


def shap_values(shap_rows, col):
    return np.asarray([float(r[col]) for r in shap_rows if r[col] != "NA"])


def bootstrap_ci(x, seed):
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(BOOT, len(x)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(PLOTS / f"{stem}.{ext}")
    plt.close(fig)
    return [f"{stem}.png", f"{stem}.pdf"]


def note(fig, text=EMPTY_NOTE, y=-0.02):
    fig.text(0.01, y, text, color=INK2, fontsize=8.5)


def boxes(ax, data, colors, showfliers=True):
    parts = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=showfliers,
                       medianprops={"color": INK, "linewidth": 1.5}, whiskerprops={"color": INK2},
                       capprops={"color": INK2}, flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": MUTED,
                                                             "markeredgecolor": "none", "alpha": 0.6})
    for patch, c in zip(parts["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_edgecolor(SURF)
    for i, d in enumerate(data, start=1):
        ax.plot(i, d.mean(), marker="D", color=SURF, markeredgecolor=INK, markersize=6)


def fig_metric_by_k(rows, shap_rows, ci_rows):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8))
    x = np.arange(len(K_KEYS))
    for ax, (col, label, direction) in zip(axes.flat, HEADLINE):
        means, lo, hi, medians = [], [], [], []
        for i, k in enumerate(K_KEYS):
            v = values(rows, k, col)
            ci = bootstrap_ci(v, SEED + i)
            means.append(v.mean())
            lo.append(v.mean() - ci[0])
            hi.append(ci[1] - v.mean())
            medians.append(np.median(v))
            ci_rows.append({"k": float(k), "metric": col, "n": len(v), "mean": v.mean(), "median": float(np.median(v)),
                            "ci95_low": ci[0], "ci95_high": ci[1], "bootstrap_resamples": BOOT})
        ax.errorbar(x, means, yerr=[lo, hi], color=RFEM, marker="o", markeredgecolor=SURF, markeredgewidth=1.5,
                    capsize=3, elinewidth=1, label="RFEM mean (positional fallback)")
        s = shap_values(shap_rows, col)
        ax.axhline(s.mean(), color=SHAP, linestyle=":", linewidth=2, label="SHAP mean (reference)")
        if col == "deletion_aopc":
            ax.plot(x, medians, color=RFEM, linestyle="none", marker="x", markersize=8, label="RFEM median")
            ax.axhline(np.median(s), color=SHAP, linestyle="--", linewidth=1.2, label="SHAP median")
        ax.annotate(f"SHAP {s.mean():.3f}", xy=(x[-1] + 0.15, s.mean()), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", color=INK2, fontsize=8)
        ax.set_xticks(x, [f"K={k}" for k in K_KEYS])
        ax.set_xlim(-0.4, len(K_KEYS) - 0.6)
        extra = " (means unstable: 73 margins < 1e-3)" if col == "deletion_aopc" else ""
        ax.set_title(f"{label}\n{arrow(direction)}{extra}", color=INK, loc="left")
    handles, labels = axes.flat[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), labelcolor=INK)
    fig.suptitle("CLIP Text RFEM metrics by K (means over 500; rationale over 468; 95% bootstrap CI)", color=INK,
                 x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    note(fig, y=-0.04)
    return save(fig, "fig1_metric_by_k")


def fig_distributions(rows, shap_rows):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (col, label, direction) in zip(axes, HEADLINE[:2]):
        data = [shap_values(shap_rows, col)] + [values(rows, k, col) for k in K_KEYS]
        boxes(ax, data, [SHAP] + [K_RAMP[k] for k in K_KEYS])
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(range(1, 6), ["SHAP"] + [f"RFEM\nK={k}" for k in K_KEYS])
        ax.set_title(f"{label} per sentence ({arrow(direction)})", loc="left", color=INK)
        ax.set_ylabel("score / S_model (CLIP S = 0.00462 cosine)")
    fig.tight_layout()
    note(fig, "Boxes: quartiles; line: median; diamond: mean. " + EMPTY_NOTE)
    return save(fig, "fig2_comprehensiveness_sufficiency_distributions")


def fig_aopc(rows, shap_rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
    data = [shap_values(shap_rows, "deletion_aopc")] + [values(rows, k, "deletion_aopc") for k in K_KEYS]
    boxes(ax1, data, [SHAP] + [K_RAMP[k] for k in K_KEYS], showfliers=False)
    lo = min(np.quantile(d, 0.05) for d in data)
    hi = max(np.quantile(d, 0.95) for d in data)
    pad = (hi - lo) * 0.25
    ax1.set_ylim(lo - pad, hi + pad)
    outside = [int(np.sum((d < lo - pad) | (d > hi + pad))) for d in data]
    for i, (d, n) in enumerate(zip(data, outside), start=1):
        if not (lo - pad <= d.mean() <= hi + pad):
            ax1.annotate(f"mean {d.mean():.2f}\n(off scale)", xy=(i, hi + pad), xytext=(0, -4), textcoords="offset points",
                         ha="center", va="top", fontsize=7, color=INK2)
    ax1.axhline(0, color=AXIS, linewidth=1)
    ax1.set_xticks(range(1, 6), [f"SHAP\n({outside[0]} off scale)"] + [f"RFEM K={k}\n({n} off scale)" for k, n in zip(K_KEYS, outside[1:])],
                   fontsize=8)
    ax1.set_title("Deletion AOPC per sentence (↑ higher is better)", loc="left", color=INK)
    ax1.set_ylabel("mean normalized decision-score drop")
    fr = [0.1, 0.2, 0.3, 0.5]
    shap_curve = [np.median([float(r[f"deletion_normalized_drop_{f}"]) for r in shap_rows]) for f in FRACTIONS]
    ax2.plot(fr, shap_curve, color=SHAP, marker="o", markeredgecolor=SURF, label="SHAP (reference)")
    for k in K_KEYS:
        curve = [np.median([float(r[f"deletion_normalized_drop_{f}"]) for r in rows if r["k"] == k]) for f in FRACTIONS]
        ax2.plot(fr, curve, color=K_RAMP[k], marker="o", markeredgecolor=SURF, label=f"RFEM K={k}",
                 linestyle="-" if k == "0.0" else (0, (4, 3 + 2 * K_KEYS.index(k))))
    ax2.set_xticks(fr, ["10%", "20%", "30%", "50%"])
    ax2.set_xlabel("fraction of content words deleted")
    ax2.set_ylabel("median normalized drop (robust)")
    ax2.set_title("Deletion curve by fraction, medians (↑ higher is better)", loc="left", color=INK)
    ax2.legend(loc="upper left", fontsize=8, labelcolor=INK)
    ax2.text(0.98, 0.03, "RFEM curves coincide (all maps empty)", transform=ax2.transAxes, ha="right", fontsize=8,
             color=INK2)
    fig.tight_layout()
    note(fig, "Near-zero-margin warning: AOPC divides by each sentence's |margin|; 73 CLIP margins < 1e-3, so means "
              "are unstable and medians are shown.\nAll 500 RFEM maps are empty at every K (positional fallback).",
         y=-0.06)
    return save(fig, "fig3_deletion_aopc")


def fig_rationale(summary, shap_rows):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    metrics = [("rationale_precision", "Precision"), ("rationale_recall", "Recall"), ("rationale_f1", "F1")]
    width = 0.15
    x = np.arange(len(metrics))
    series = [("SHAP (reference)", SHAP, [shap_values(shap_rows, m).mean() for m, _ in metrics])]
    for k in K_KEYS:
        s = next(r for r in summary if r["k"] == str(float(k)))
        series.append((f"RFEM K={k}", K_RAMP[k], [float(s[m]) for m, _ in metrics]))
    for i, (name, color, vals) in enumerate(series):
        pos = x + (i - 2) * (width + 0.01)
        ax.bar(pos, vals, width, color=color, label=name, edgecolor=SURF, linewidth=1)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.set_xticks(x, [m for _, m in metrics])
    ax.set_ylabel("mean over 468 sentences")
    ax.set_title("SST lexical-proxy rationale agreement by K (↑ higher is better)", loc="left", color=INK)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, labelcolor=INK)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    note(fig, EMPTY_NOTE, y=-0.08)
    return save(fig, "fig4_rationale_by_k")


def fig_sparsity(summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    prim = [next(r for r in summary if r["k"] == str(float(k))) for k in K_KEYS]
    x = np.arange(len(K_KEYS))
    for ax, col, title, fmt in ((axes[0], "empty_map_rate", "Empty-map rate (no content word survives)", "{:.0%}"),
                                (axes[1], "retained_word_fraction_mean", "Mean retained-word fraction", "{:.3f}"),
                                (axes[2], "mean_zero_score_selected_fraction",
                                 "Selected top-k words with zero RFEM score\n(chosen by positional tie-break)", "{:.0%}")):
        vals = [float(s[col]) for s in prim]
        ax.bar(x, vals, 0.6, color=[K_RAMP[k] for k in K_KEYS], edgecolor=SURF)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.02, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_ylim(0, 1.12)
        ax.set_xticks(x, [f"K={k}" for k in K_KEYS])
        ax.set_title(title, loc="left", color=INK)
    fig.tight_layout()
    note(fig, "500/500 maps empty at every K; retained-word fraction is exactly 0 for every sentence.", y=-0.03)
    return save(fig, "fig5_empty_map_and_retained_words")


def fig_bos_sink(records):
    """Why every map is empty: the EOS row's whole non-BOS mass is below the K-sigma threshold of its head."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    pre = np.asarray([np.mean(r["rfem"]["prefilter_eos_row_bos_mass_per_head"]) for r in records])
    axes[0].hist(pre, bins=30, color=RFEM, edgecolor=SURF)
    axes[0].set_title("EOS-row mass on BOS before filtering\n(mean over 8 heads, 500 sentences)", loc="left", color=INK)
    axes[0].set_xlabel("share of EOS-row mass on <|startoftext|>")
    axes[0].set_ylabel("sentences")
    axes[0].text(0.03, 0.92, f"min {pre.min():.4f}\nmedian {np.median(pre):.4f}", transform=axes[0].transAxes,
                 va="top", fontsize=8, color=INK2)
    per_head = np.asarray([r["rfem"]["prefilter_eos_row_bos_mass_per_head"] for r in records])
    boxes(axes[1], [per_head[:, h] for h in range(per_head.shape[1])], [RFEM] * per_head.shape[1])
    axes[1].set_xticks(range(1, per_head.shape[1] + 1), [f"H{h + 1}" for h in range(per_head.shape[1])])
    axes[1].set_title("EOS-row BOS mass per head (before filtering)", loc="left", color=INK)
    axes[1].set_ylabel("share of EOS-row mass on BOS")
    ax = axes[2]
    lim_hi = 0.0
    for k in K_KEYS:
        tau = np.asarray([r["rfem"]["variants"]["literal_trdp1"]["per_k"][k]["thresholds"] for r in records]).ravel()
        rest = (1.0 - per_head).ravel()
        lim_hi = max(lim_hi, tau.max(), rest.max())
        ax.scatter(tau, rest, s=6, color=K_RAMP[k], alpha=0.55, label=f"K={k}", edgecolors="none")
    lim_lo = min(float((1.0 - per_head).min()), 0.01) * 0.7
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot([lim_lo, lim_hi * 1.3], [lim_lo, lim_hi * 1.3], color=INK2, linewidth=1, linestyle="--")
    ax.text(0.05, 0.065, "y = x", color=INK2, fontsize=8, rotation=0)
    ax.set_xlim(lim_lo, lim_hi * 1.3)
    ax.set_ylim(lim_lo, lim_hi * 1.3)
    ax.set_xlabel("head threshold τ_h(K) = μ_h + Kσ_h (lower triangle)")
    ax.set_ylabel("total non-BOS mass of the EOS row (1 − BOS)")
    ax.set_title("Every point below y = x: no non-BOS entry\ncan reach the threshold (500 sentences × 8 heads)",
                 loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=8, labelcolor=INK, markerscale=2)
    fig.tight_layout()
    below = all(((1.0 - per_head) < np.asarray([r["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["thresholds"]
                                                for r in records])).ravel())
    note(fig, f"After filtering, BOS holds 100% of every EOS-row readout; all head weights w_h = 1 (BOS row of a causal "
              f"rollout is e0). Non-BOS EOS-row mass below τ_h at K=0 for all head-sentence pairs: {below}.", y=-0.03)
    return save(fig, "fig6_bos_sink_and_empty_map_diagnostic"), below


def token_bar_page(rec, title_prefix):
    tokens = [t.replace("</w>", "") for t in rec["tokens"]]
    tokens[0], tokens[-1] = "<BOS>", "<EOS>"
    n = len(tokens)
    block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
    fig, axes = plt.subplots(1, 4, figsize=(15, max(3.4, 0.22 * n + 1.8)), sharey=True)
    vmax = max(max(block[k]["token_scores"]) for k in K_KEYS) or 1.0
    y = np.arange(n)
    for ax, k in zip(axes, K_KEYS):
        e = block[k]
        scores = e["token_scores"]
        colors = [MUTED if i in (0, n - 1) else K_RAMP[k] for i in range(n)]
        ax.barh(y, scores, 0.7, color=colors, edgecolor=SURF, linewidth=0.8)
        for yi, s in zip(y, scores):
            ax.text(s + vmax * 0.02, yi, f"{s:.3f}", va="center", fontsize=7, color=INK if s > 0 else MUTED)
        ax.set_xlim(0, vmax * 1.35)
        status = "EMPTY MAP (all content scores 0)" if e["is_empty"] else f"{e['word_diagnostics']['n_nonzero']} words > 0"
        ax.set_title(f"K = {k}\n{status}; BOS share {e['bos_sink_mass_fraction']:.0%}", loc="left", fontsize=9, color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("RFEM EOS-row score (Σ_h w_h Ā_h)")
    axes[0].set_yticks(y, tokens, fontsize=8)
    axes[0].invert_yaxis()
    mo = rec["model_output"]
    text = "\n".join(textwrap.wrap(rec["text"], 150))
    fig.suptitle(f"{title_prefix}{rec['sentence_id']}  gold {rec['gold_label']}, CLIP zero-shot predicts {mo['prediction']} "
                 f"(margin {mo['margin']:+.2e})\n\"{text}\"", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def token_bars(records, stem, prefix):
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
    shap_rows = [r for r in read(SHAP_METRICS) if r["model"] == "clip"]
    ids = [r["sentence_id"] for r in read(EXP / "data" / "evaluation_500.csv")]
    records = [read_json(FULL / "records" / f"{sid}.json") for sid in ids]
    ci_rows: list[dict] = []
    produced = []
    produced += fig_metric_by_k(rows, shap_rows, ci_rows)
    produced += fig_distributions(rows, shap_rows)
    produced += fig_aopc(rows, shap_rows)
    produced += fig_rationale(summary, shap_rows)
    produced += fig_sparsity(summary)
    files, below = fig_bos_sink(records)
    produced += files
    with (METRICS / "bootstrap_ci_by_k.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ci_rows[0]))
        writer.writeheader()
        writer.writerows(ci_rows)
    reg_dir = EXP / "outputs" / "values" / "smoke" / "regression_S1_S10" / "records"
    produced += token_bars([read_json(reg_dir / f"S{i}.json") for i in range(1, 11)], "token_bars_S1_S10", "TRDP1 regression ")
    reps = read_json(EXP / "config" / "representative_sentences.json")["ids"]
    produced += token_bars([read_json(FULL / "records" / f"{sid}.json") for sid in reps], "token_bars_representative", "")
    write_json(PLOTS / "plot_manifest.json", {"files": produced, "representative_ids": reps,
                                              "bootstrap": {"resamples": BOOT, "seed": SEED},
                                              "non_bos_mass_below_threshold_all_pairs_k0": bool(below)})
    print(f"{len(produced)} files; non-BOS mass below threshold for all head-sentence pairs at K=0: {below}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
