"""Visual-inspection sheets for the smoke images: original (+ CLIP crop and approved target boxes), the exact
224x224 model input with the 7x7 patch grid and indices, and the RFEM 7x7 patch map for every K with raw values.

Writes outputs/plots/smoke/<image_id>.png and outputs/plots/smoke/smoke_overlays.pdf (one page per image).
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
from p01_paths import read_json  # noqa: E402

K_KEYS = ["0.0", "0.3", "0.5", "1.0"]
INK, INK2, SURF, BOX, CROP = "#0b0b0b", "#52514e", "#fcfcfb", "#eb6834", "#2a78d6"
BOXES = gen.VISION_METRICS_SRC.parent / "annotations" / "pointing_game_boxes.csv"
plt.rcParams.update({"font.size": 9, "figure.facecolor": SURF, "savefig.facecolor": SURF, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})


def boxes_for(image_id: str) -> list[list[float]]:
    with BOXES.open(encoding="utf-8", newline="") as stream:
        return [[float(r[k]) for k in ("x0", "y0", "x1", "y1")] for r in csv.DictReader(stream)
                if r["image_id"] == image_id and r["status"] == "approved"]


def sheet(rec: dict, row: dict, processor):
    pil = load_rgb(row["path"])
    crop_img = prepare_model_input(pil, processor)
    pre = rec["preprocessing"]
    fig, axes = plt.subplots(1, 6, figsize=(24, 4.6))
    ax = axes[0]
    ax.imshow(pil)
    l, t, r, b = pre["crop_box_original"]
    ax.add_patch(Rectangle((l, t), r - l, b - t, fill=False, edgecolor=CROP, linewidth=2.2))
    for x0, y0, x1, y1 in boxes_for(rec["image_id"]):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=BOX, linewidth=1.4, linestyle="--"))
    top = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["top_patch"]
    g = rec["patch_geometry"][top]
    ax.plot(*g["original_centre"], marker="x", color="#fcfcfb", markersize=11, mew=3)
    ax.plot(*g["original_centre"], marker="x", color=INK, markersize=9, mew=1.5)
    ax.set_title(f"original {pre['original_size'][0]}x{pre['original_size'][1]}\nblue: CLIP crop ({pre['crop_fraction_kept']:.0%} kept)\n"
                 "orange: targets; x: K=0 top patch", fontsize=8, loc="left")
    ax.axis("off")
    ax = axes[1]
    ax.imshow(crop_img)
    for i in range(1, 7):
        ax.axhline(i * 32 - 0.5, color="#fcfcfb", linewidth=0.6)
        ax.axvline(i * 32 - 0.5, color="#fcfcfb", linewidth=0.6)
    for gg in rec["patch_geometry"]:
        ax.text(*gg["input_centre"], str(gg["index"]), ha="center", va="center", fontsize=6, color="#fcfcfb",
                bbox={"boxstyle": "round,pad=0.1", "fc": "#0b0b0b", "ec": "none", "alpha": 0.45})
    ax.set_title("model input 224x224 (exact SHAP crop)\n7x7 patches, index = row*7 + col", fontsize=8, loc="left")
    ax.axis("off")
    block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
    vmax = max(max(block[k]["patch_values"]) for k in K_KEYS) or 1.0
    for ax, k in zip(axes[2:], K_KEYS):
        e = block[k]
        grid = np.asarray(e["patch_grid"])
        ax.imshow(crop_img * 0.55)
        overlay = np.kron(grid / vmax, np.ones((32, 32)))
        rgba = plt.get_cmap("Blues")(overlay)
        rgba[..., 3] = np.where(overlay > 0, 0.35 + 0.6 * overlay, 0.0)
        ax.imshow(rgba)
        for gg in rec["patch_geometry"]:
            v = e["patch_values"][gg["index"]]
            if v > 0:
                ax.text(*gg["input_centre"], f"{v:.3f}", ha="center", va="center", fontsize=6.5, color=INK,
                        bbox={"boxstyle": "round,pad=0.12", "fc": "#fcfcfb", "ec": "none", "alpha": 0.85})
        status = "EMPTY MAP (all 49 patches = 0)" if e["is_empty"] else f"{e['n_nonzero_patches']}/49 patches > 0"
        ax.set_title(f"RFEM K={k}: {status}\nCLS-self share of CLS row {e['cls_sink_mass_fraction']:.1%}", fontsize=8,
                     loc="left", color=INK)
        ax.axis("off")
    fig.suptitle(f"{rec['image_id']}  (manifest row {rec['row_index']})", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    return fig


def main() -> int:
    settings = gen.load_settings("cpu")
    processor = gen.load_models(settings)["processor"]
    ids = read_json(EXP / "config" / "smoke_set.json")["ids"]
    rows = gen.image_rows(ids)
    out = EXP / "outputs" / "plots" / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    with PdfPages(out / "smoke_overlays.pdf") as pdf:
        for row in rows:
            rec = read_json(EXP / "outputs" / "values" / "smoke" / "records" / f"{row['image_id']}.json")
            fig = sheet(rec, row, processor)
            fig.savefig(out / f"{row['image_id']}.png")
            pdf.savefig(fig)
            plt.close(fig)
            print(row["image_id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
