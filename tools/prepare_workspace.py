"""Create a fresh, isolated tree for the original experiment entry points."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import stat
import sys

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = Path(__file__).with_name("layout.json")
RFEM = "rfem_500_experiments"
BERT = "RFEM_BERT_explanation_study"


def below(parent, relative):
    path = (parent / relative).resolve()
    if not path.is_relative_to(parent) or path == parent:
        raise ValueError(f"Path outside the workspace: {relative}")
    return path


# The analysis scripts consume specific notebook runs. Inside a new workspace,
# use deterministic local IDs instead of referring to the original run dates.
RUN_IDS = {
    "ours_20261019T113925_919912Z": "ours_sst2",
    "meghna_20261019T120943_277132Z": "meghna_sst2",
    "comparison_20261019T130547_262107Z": "comparison_sst2",
    "ours_20261102T144811_141572Z": "ours_agnews",
    "meghna_20261102T160209_339660Z": "meghna_agnews",
}


def configure_bert(data, dst):
    if dst.suffix == ".py":
        for previous, local in RUN_IDS.items():
            data = data.replace(previous.encode(), local.encode())
    if dst.suffix == ".ipynb":
        notebook = json.loads(data)
        dataset = "agnews" if "bert_rfem_agnews" in dst.parts else "sst2"
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            for i, line in enumerate(cell["source"]):
                if line.startswith("RUN_ID = RESUME_RUN_ID or datetime.now("):
                    method = re.search(r"strftime\(.([a-z]+)_", line)
                    if method is None:
                        raise ValueError(f"Unknown notebook run format in {dst}")
                    run = method[1] + "_" + dataset
                    if run not in RUN_IDS.values():
                        raise ValueError(f"Unknown run ID {run}")
                    cell["source"][i] = f"RUN_ID = RESUME_RUN_ID or {run!r}\n"
        data = json.dumps(notebook, ensure_ascii=False, indent=2).encode("utf-8")
    return data


def supply_images(folder, manifest, work, image_root=None):
    """Copy only the images named by the manifest, checking each input first."""
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            base = image_root if image_root is not None else manifest.parent.parent
            target = below(work, base / record["image_path"])
            src = below(folder, target.name)
            data = src.read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError(f"Image hash mismatch: {src}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                output.write(data)


def prepare(name, sst2=None, trdp1=None, coco_images=None, pilot_images=None, trdp1_images=None):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Choose a simple run name, such as pilot_01.")
    runs = below(ROOT, ".runs")
    work = below(runs, name)
    layout = json.loads(LAYOUT.read_text(encoding="utf-8"))
    pairs = [(below(ROOT, src), below(work, dst)) for dst, src in layout.items()]
    for src, _ in pairs:
        if not src.is_file():
            raise FileNotFoundError(src)
    if work.exists():
        raise FileExistsError(f"{work} already exists. Choose a new --name to keep previous results.")
    paths = {
        "__WORK__": work,
        "__RFEM_PYTHON__": Path(sys.executable).absolute(),
        "__HOME__": Path.home(),
        "__SST2__": Path(sst2).resolve() if sst2 else work / "inputs/SST-2",
        "__TRDP1__": Path(trdp1).resolve() if trdp1 else work / "inputs/TRDP1",
    }
    work.mkdir(parents=True, exist_ok=False)
    for src, dst in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if src.suffix != ".npz":
            for marker, path in paths.items():
                if marker.encode() not in data:
                    continue
                value = path.as_posix()
                if src.suffix in {".json", ".ipynb"}:
                    value = json.dumps(value, ensure_ascii=False)[1:-1]
                data = data.replace(marker.encode(), value.encode("utf-8"))
        if dst.is_relative_to(work / BERT) and "references" not in dst.parts:
            data = configure_bert(data, dst)
        dst.write_bytes(data)
        if dst.suffix in {".json", ".ipynb"}:
            json.loads(data)
        if (dst.is_relative_to(work / RFEM / "references/trdp1_snapshot")
                or (dst.is_relative_to(work / RFEM) and dst.parent.name == "data")):
            dst.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)

    for model in ("bert", "clip_text", "clip_vision"):
        for sub in ("checkpoints", "outputs/values", "outputs/metrics", "outputs/plots",
                    "outputs/logs", "reports"):
            (work / RFEM / f"{model}_rfem_500" / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("inputs/SST-2", "inputs/TRDP1", "clip_vision_images/images",
                "clip_vision_shap_500_coco/clip_vision_shap_500/data/images",
                f"{BERT}/abslrp_bert/logs", f"{BERT}/abslrp_bert/outputs",
                f"{BERT}/bert_rfem_agnews/final_logs"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    # The TRDP I runners use paths relative to their original sibling directories.
    first = work / "inputs/TRDP1"
    (first / "input_images/images").mkdir(parents=True, exist_ok=True)
    data = first / "sst2_quantitative_analysis/data/SST-2"
    data.mkdir(parents=True, exist_ok=True)
    if sst2:
        for split in ("train.tsv", "dev.tsv"):
            original = below(Path(sst2).resolve(), split)
            if original.is_file():
                (data / split).write_bytes(original.read_bytes())
    if trdp1_images:
        supply_images(trdp1_images.resolve(), first / "image_manifest.csv", first,
                      image_root=first)
    if coco_images:
        manifest = work / "clip_vision_shap_500_coco/clip_vision_shap_500/data/images.csv"
        supply_images(coco_images.resolve(), manifest, work)
    if pilot_images:
        supply_images(pilot_images.resolve(), work / "clip_vision_shap/data/images.csv", work)
    print(f"Prepared {len(pairs)} files in {work}")
    print("No models were run or downloaded. See docs/reproducibility.md for the run order.")
    return work


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="local", help="New directory name under .runs/")
    parser.add_argument("--sst2", type=Path, help="Local SST-2 directory with train.tsv and dev.tsv")
    parser.add_argument("--trdp1", type=Path, help="Optional original TRDP I project for provenance checks")
    parser.add_argument("--coco-images", type=Path, help="COCO val2017 JPEG directory")
    parser.add_argument("--pilot-images", type=Path, help="Directory holding I1.jpg through I10.jpg")
    parser.add_argument("--trdp1-images", type=Path, help="TRDP I JPEGs from input_images/images")
    args = parser.parse_args()
    try:
        prepare(args.name, args.sst2, args.trdp1, args.coco_images, args.pilot_images, args.trdp1_images)
    except (OSError, ValueError) as error:
        parser.error(str(error))
