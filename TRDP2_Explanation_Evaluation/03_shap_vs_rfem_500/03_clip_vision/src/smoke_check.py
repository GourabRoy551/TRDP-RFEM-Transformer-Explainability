"""Prompt 07 smoke gates for CLIP Vision RFEM; writes outputs/values/smoke/smoke_checks.json.

Expects: generate.py --ids-file config/smoke_set.json --out outputs/values/smoke
Determinism, resume and failure-record tests run in throwaway folders under ../tmp/ (removed afterwards).
"""

from __future__ import annotations

import copy
import csv
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent
sys.path.insert(0, str(EXP / "src"))

import generate as gen  # noqa: E402
import attention_extraction as ex  # noqa: E402
import rfem_core as core  # noqa: E402
from model_wrapper import ClipImageSimilarity, load_rgb, prepare_model_input  # noqa: E402
from pointing_geometry import patch_centre  # noqa: E402
from p01_paths import read_json, sha256_file, utc_now, write_json  # noqa: E402

SMOKE = EXP / "outputs" / "values" / "smoke"
FIXTURES = ROOT / "shared" / "tests" / "fixtures"
SHAP_SUMMARY = gen.VISION_SRC.parent / "outputs" / "values" / "clip_vision_coco_500" / "image_summary.csv"
K_KEYS = ["0.0", "0.3", "0.5", "1.0"]


def strip(record: dict) -> dict:
    record = copy.deepcopy(record)
    for key in gen.VOLATILE_KEYS:
        record.pop(key, None)
    return record


def load_records(folder: Path, rows: list[dict]) -> list[dict]:
    return [read_json(folder / "records" / f"{r['image_id']}.json") for r in rows]


def check_records(records, rows, settings, failures) -> dict:
    def fail(msg):
        failures.setdefault("records", []).append(msg)

    with SHAP_SUMMARY.open(encoding="utf-8") as stream:
        shap = {r["image_id"]: r for r in csv.DictReader(stream)}
    out = {"max_crop_box_diff_vs_shap": 0.0, "max_crop_fraction_diff_vs_shap": 0.0}
    if [r["image_id"] for r in records] != [r["image_id"] for r in rows]:
        fail("record order differs from manifest order")
    for rec, row in zip(records, rows):
        iid = rec["image_id"]
        if rec["settings_signature"] != settings["signature"]:
            fail(f"{iid}: signature mismatch")
        if not (rec["sha256_verified_before_inference"] and rec["image_sha256"] == row["sha256"]
                and sha256_file(Path(row["path"])) == row["sha256"] and rec["image_path"] == row["relative_path"]):
            fail(f"{iid}: hash/path validation")
        pre = rec["preprocessing"]
        if pre["model_input_shape"] != [224, 224, 3] or pre["pixel_values_shape"] != [1, 3, 224, 224]:
            fail(f"{iid}: model input is not exactly 224x224")
        if pre["original_size"] != [int(row["width"]), int(row["height"])]:
            fail(f"{iid}: original size")
        ref = shap[iid]
        shap_box = [float(v) for v in ref["crop_box_original"].split(";")]
        out["max_crop_box_diff_vs_shap"] = max(out["max_crop_box_diff_vs_shap"],
                                               max(abs(a - b) for a, b in zip(pre["crop_box_original"], shap_box)))
        out["max_crop_fraction_diff_vs_shap"] = max(out["max_crop_fraction_diff_vs_shap"],
                                                    abs(pre["crop_fraction_kept"] - float(ref["crop_fraction_kept"])))
        att = rec["attention"]
        if (att["layers"], att["heads"], att["tokens"], att["attn_implementation"]) != (12, 12, 50, "eager"):
            fail(f"{iid}: attention shape")
        geometry = rec["patch_geometry"]
        if len(geometry) != 49:
            fail(f"{iid}: geometry is not 49 patches")
        for g in geometry:
            (r, c), centre, point = patch_centre(g["index"], (7, 7), 32, pre["crop_box_original"])
            if (g["row"], g["col"]) != (r, c) != divmod(g["index"], 7) or g["input_centre"] != list(centre) \
                    or g["original_centre"] != list(point):
                fail(f"{iid}: patch {g['index']} geometry differs from the SHAP mapping")
                break
        block = rec["rfem"]["variants"]["literal_trdp1"]["per_k"]
        if sorted(block) != K_KEYS:
            fail(f"{iid}: missing K")
            continue
        numbers = list(rec["rfem"]["head_weights"])
        for key in K_KEYS:
            e = block[key]
            v = np.asarray(e["patch_values"])
            numbers += e["patch_values"] + e["thresholds"]
            if v.size != 49 or np.asarray(e["patch_grid"]).shape != (7, 7):
                fail(f"{iid}/K{key}: not 49 patch values / 7x7 grid")
            if not np.array_equal(np.asarray(e["patch_grid"]).reshape(-1), v):
                fail(f"{iid}/K{key}: grid is not row-major")
            if e["is_empty"] != bool(np.all(v == 0)) or e["n_nonzero_patches"] != int(np.count_nonzero(v)):
                fail(f"{iid}/K{key}: empty/non-zero diagnostics")
            if e["ranking"] != sorted(range(49), key=lambda i: (-v[i], i)):
                fail(f"{iid}/K{key}: ranking is not descending with patch-index ties")
            if len(e["thresholds"]) != 12:
                fail(f"{iid}/K{key}: thresholds")
        if not all(math.isfinite(x) for x in numbers):
            fail(f"{iid}: non-finite values")
    if out["max_crop_box_diff_vs_shap"] > 0.005 or out["max_crop_fraction_diff_vs_shap"] > 1e-12:
        fail(f"crop metadata differs from the SHAP run: {out}")
    return out


def token_order_check(models) -> dict:
    """ViT token i+1 is the conv patch at (i // 7, i % 7): verified on the model's own embedding layer."""
    model = models["model"]
    torch.manual_seed(0)
    pixels = torch.randn(1, 3, 224, 224)
    emb = model.vision_model.embeddings
    with torch.no_grad():
        conv = emb.patch_embedding(pixels)  # (1, 768, 7, 7)
        tokens = emb(pixels)[0, 1:] - emb.position_embedding.weight[1:]
    expected = torch.stack([conv[0, :, i // 7, i % 7] for i in range(49)])
    diff = float((tokens - expected).abs().max())
    return {"token_vs_conv_patch_max_abs_diff": diff, "passed": diff < 1e-4}


def marker_mapping_check(models) -> dict:
    """Paint a marker in the original image where patch p's centre maps; the crop must place it in patch p."""
    from PIL import Image

    processor = models["processor"]
    results = []
    for (w, h) in ((640, 360), (360, 640), (500, 500), (640, 159)):
        crop = gen.crop_box_in_original(w, h, processor)
        for p in (0, 6, 24, 30, 42, 48):
            (_, _), _, (ox, oy) = patch_centre(p, (7, 7), 32, crop)
            img = np.zeros((h, w, 3), dtype=np.uint8)
            rx, ry = max(2, int(0.03 * (crop[2] - crop[0]))), max(2, int(0.03 * (crop[3] - crop[1])))
            img[max(0, int(oy) - ry):int(oy) + ry, max(0, int(ox) - rx):int(ox) + rx] = 255
            hwc = prepare_model_input(Image.fromarray(img), processor)
            grid = hwc.sum(axis=2).reshape(7, 32, 7, 32).sum(axis=(1, 3)).reshape(-1)
            results.append({"size": [w, h], "patch": p, "found": int(np.argmax(grid))})
    return {"cases": len(results), "mismatches": [r for r in results if r["found"] != r["patch"]],
            "passed": all(r["found"] == r["patch"] for r in results)}


def shap_input_parity(rows, models) -> dict:
    """Our pixel tensor gives exactly the SHAP wrapper's image embedding, and its crop equals SHAP's input."""
    from transformers import CLIPVisionModelWithProjection

    proj = CLIPVisionModelWithProjection.from_pretrained(ex.CLIP_MODEL, local_files_only=True,
                                                         revision=ex.CLIP_REVISION).eval()
    sim = ClipImageSimilarity(proj, models["processor"], torch.device("cpu"))
    worst = 0.0
    for row in rows:
        hwc = prepare_model_input(load_rgb(row["path"]), models["processor"])
        theirs = sim.embed(hwc)
        with torch.no_grad():
            ours = torch.nn.functional.normalize(proj(pixel_values=gen.shap_pixel_values(hwc, models["normalizer"])).image_embeds.float(), dim=-1)
        worst = max(worst, float((theirs - ours).abs().max()))
    weights_equal = all(torch.equal(p, dict(proj.vision_model.named_parameters())[n])
                        for n, p in models["model"].vision_model.named_parameters())
    return {"max_abs_embedding_diff": worst, "vision_weights_identical_to_shap_model": weights_equal,
            "passed": worst == 0.0 and weights_equal}


def trdp1_checks(rows, models) -> dict:
    """TRDP1 fixtures (TRDP1 preprocessing path) and the SHAP-vs-TRDP1 normalization difference on smoke images."""
    out = {"fixture_exact": {}, "smoke_trdp1_path": []}
    provenance = read_json(FIXTURES / "provenance.json")
    for sid in ("I1", "I2"):
        meta = next(s for s in provenance["samples"] if s["sample_id"] == sid and s["adapter"] == "clip_vision")
        with np.load(FIXTURES / f"clip_vision_{sid}.npz") as data:
            pixels = ex.clip_pixel_values(models["processor"], meta["image_path"])
            att = ex.clip_vision_attentions(models["model"], pixels)["attentions"]
            res = core.compute_rfem(att, adapter="clip_vision", filter_behavior="value_preserving", k_values=core.K_VALUES)
            exact = all(np.array_equal(res.per_k[k].readout.numpy(), data[f"k{i}_readout_row"][1:])
                        for i, k in enumerate(core.K_VALUES)) and np.array_equal(pixels.numpy(), data["pixel_values"])
        out["fixture_exact"][sid] = bool(exact)
    for row in rows:
        pil = load_rgb(row["path"])
        p_shap = gen.shap_pixel_values(prepare_model_input(pil, models["processor"]), models["normalizer"])
        p_trdp1 = models["processor"](images=pil, return_tensors="pt")["pixel_values"]
        a = ex.clip_vision_attentions(models["model"], p_shap)["attentions"]
        b = ex.clip_vision_attentions(models["model"], p_trdp1)["attentions"]
        ra = core.compute_rfem(a, adapter="clip_vision", filter_behavior="value_preserving", k_values=core.K_VALUES)
        rb = core.compute_rfem(b, adapter="clip_vision", filter_behavior="value_preserving", k_values=core.K_VALUES)
        out["smoke_trdp1_path"].append({
            "image_id": row["image_id"],
            "pixel_max_abs_diff": float((p_shap - p_trdp1).abs().max()),
            "attention_max_abs_diff": max(float((x - y).abs().max()) for x, y in zip(a, b)),
            "patch_survival_pattern_identical_all_k": all(torch.equal(ra.per_k[k].readout != 0, rb.per_k[k].readout != 0)
                                                          for k in core.K_VALUES),
            "patch_ranking_identical_all_k": all(core.stable_rank(ra.per_k[k].readout) == core.stable_rank(rb.per_k[k].readout)
                                                 for k in core.K_VALUES),
            "max_patch_value_diff": max(float((ra.per_k[k].readout - rb.per_k[k].readout).abs().max()) for k in core.K_VALUES)})
    return out


def rerun_and_resume(rows, reference, settings, models, failures) -> dict:
    (ROOT / "tmp").mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="vision_smoke_", dir=ROOT / "tmp"))
    out = {}
    try:
        gen.run(rows, work / "rerun", settings, tag="rerun", models=models)
        out["deterministic_rerun_equal"] = [strip(a) for a in load_records(work / "rerun", rows)] == [strip(b) for b in reference]
        first = gen.run(rows, work / "resume", settings, tag="p1", limit=3, fail_ids=[rows[1]["image_id"]], models=models)
        out["interrupted_status"] = first["status"]
        fpath = work / "resume" / "failures" / f"{rows[1]['image_id']}.json"
        out["failure_record_written"] = fpath.exists()
        out["failure_record_has_traceback"] = "Traceback" in read_json(fpath)["traceback"]
        second = gen.run(rows, work / "resume", settings, tag="p2", models=models)
        out["resumed_from_existing_records"] = second["resumed_from_existing_records"]
        out["resume_status"] = second["status"]
        out["failure_record_cleared_after_success"] = not any((work / "resume" / "failures").iterdir())
        out["resumed_equal_to_uninterrupted"] = [strip(a) for a in load_records(work / "resume", rows)] == [strip(b) for b in reference]
        bad = dict(rows[0], sha256="0" * 64)
        third = gen.run([bad], work / "badhash", settings, tag="badhash", models=models)
        out["hash_mismatch_becomes_failure_record"] = third["failures"] == [rows[0]["image_id"]] and \
            "SHA-256 mismatch" in read_json(work / "badhash" / "failures" / f"{rows[0]['image_id']}.json")["error"]
        tampered = read_json(work / "resume" / "records" / f"{rows[0]['image_id']}.json")
        tampered["settings_signature"] = "0" * 64
        write_json(work / "resume" / "records" / f"{rows[0]['image_id']}.json", tampered)
        try:
            gen.run(rows, work / "resume", settings, tag="p3", models=models)
            out["foreign_signature_refused"] = False
        except RuntimeError:
            out["foreign_signature_refused"] = True
    finally:
        shutil.rmtree(work, ignore_errors=True)
    expected = {"deterministic_rerun_equal": True, "interrupted_status": "incomplete", "failure_record_written": True,
                "failure_record_has_traceback": True, "resumed_from_existing_records": 2, "resume_status": "complete",
                "failure_record_cleared_after_success": True, "resumed_equal_to_uninterrupted": True,
                "hash_mismatch_becomes_failure_record": True, "foreign_signature_refused": True}
    for key, value in expected.items():
        if out.get(key) != value:
            failures.setdefault("rerun_resume", []).append(f"{key}={out.get(key)!r}")
    return out


def main() -> int:
    settings = gen.load_settings("cpu")
    ids = read_json(EXP / "config" / "smoke_set.json")["ids"]
    rows = gen.image_rows(ids)
    records = load_records(SMOKE, rows)
    models = gen.load_models(settings)
    failures: dict = {}
    record_checks = check_records(records, rows, settings, failures)
    order = token_order_check(models)
    marker = marker_mapping_check(models)
    parity = shap_input_parity(rows, models)
    trdp1 = trdp1_checks(rows, models)
    rerun = rerun_and_resume(rows, records, settings, models, failures)
    for name, block in (("token_order", order), ("marker_mapping", marker), ("shap_input_parity", parity)):
        if not block["passed"]:
            failures.setdefault(name, []).append(json.dumps(block))
    if not all(trdp1["fixture_exact"].values()):
        failures.setdefault("trdp1_fixtures", []).append(json.dumps(trdp1["fixture_exact"]))
    progress = read_json(SMOKE / "progress.json")
    if progress["status"] != "complete" or progress["failures"]:
        failures.setdefault("progress", []).append(json.dumps(progress))
    summary = {
        "created_utc": utc_now(), "settings_signature": settings["signature"], "smoke_ids": ids,
        "record_checks": record_checks, "token_order": order, "marker_mapping": marker, "shap_input_parity": parity,
        "trdp1": trdp1, "rerun_and_resume": rerun,
        "per_image": [{
            "image_id": r["image_id"], "size": r["preprocessing"]["original_size"],
            "aspect_ratio": r["preprocessing"]["aspect_ratio"], "crop_fraction_kept": r["preprocessing"]["crop_fraction_kept"],
            "nonzero_patches_by_k": {k: r["rfem"]["variants"]["literal_trdp1"]["per_k"][k]["n_nonzero_patches"] for k in K_KEYS},
            "empty_by_k": {k: r["rfem"]["variants"]["literal_trdp1"]["per_k"][k]["is_empty"] for k in K_KEYS},
            "top_patch_k0": r["rfem"]["variants"]["literal_trdp1"]["per_k"]["0.0"]["top_patch"],
            "cls_sink_mass_fraction_by_k": {k: r["rfem"]["variants"]["literal_trdp1"]["per_k"][k]["cls_sink_mass_fraction"] for k in K_KEYS},
            "prefilter_cls_self_mean": float(np.mean(r["rfem"]["prefilter_cls_self_per_head"])),
            "prefilter_max_patch_entry": max(r["rfem"]["prefilter_max_patch_entry_per_head"]),
            "head_weights_range": [min(r["rfem"]["head_weights"]), max(r["rfem"]["head_weights"])],
            "runtime_s": r["runtime"]["total_s"]} for r in records],
        "failures": failures, "all_checks_passed": not failures,
    }
    write_json(SMOKE / "smoke_checks.json", summary)
    print(json.dumps({k: summary[k] for k in ("record_checks", "token_order", "marker_mapping", "shap_input_parity",
                                              "rerun_and_resume", "failures", "all_checks_passed")}, indent=1))
    print(json.dumps(trdp1, indent=1))
    return 0 if summary["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
