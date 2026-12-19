"""Show the ten-method comparison from the saved tables. No ML libraries needed."""
import csv
from math import isclose
from pathlib import Path

RESULTS = (Path(__file__).resolve().parents[1] / "TRDP2_Explanation_Evaluation" /
           "04_bert_explanation_study" / "10_combined_evaluation" / "results")


def load(dataset, full):
    name = "ten_methods/ABS" if full else "seven_methods/ALL"
    file = RESULTS / f"{name}_main_table_{dataset}.csv"
    with file.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = {row["method"]: row for row in rows}
    if len(index) != len(rows) or len(index) != (10 if full else 7):
        raise ValueError(f"Unexpected methods in {file}")
    for method, row in index.items():
        n = 872 if dataset == "sst2" else 1000
        if row["dataset"] != dataset or int(row["n_texts"]) != n or int(row["used"]) + int(row["excluded"]) != n:
            raise ValueError(f"Incorrect sample counts for {dataset}, {method}")
        if not isclose(float(row["iauc"]) - float(row["dauc"]), float(row["delta_af"]), abs_tol=1e-10):
            raise ValueError(f"Inconsistent AUCs for {dataset}, {method}")
    return index


def compare():
    tables = {}
    for ds in ("sst2", "agnews"):
        tables[ds] = load(ds, True)
        for method, row in load(ds, False).items():
            for column in ("dauc", "iauc", "delta_af", "used", "excluded"):
                if not isclose(float(row[column]), float(tables[ds][method][column]), abs_tol=1e-12):
                    raise ValueError(f"Baseline changed: {ds}, {method}, {column}")
    if tables["sst2"].keys() != tables["agnews"].keys():
        raise ValueError("The method sets differ across datasets")
    print("Insertion AUC minus deletion AUC (eligible texts in parentheses)")
    print(f"{'Method':<32} {'SST-2':>18} {'AG News':>18}")
    for method, row in tables["sst2"].items():
        values = []
        for ds in ("sst2", "agnews"):
            result = tables[ds][method]
            values.append(f"{float(result['delta_af']):+.4f} ({result['used']})")
        print(f"{row['label']:<32} {values[0]:>18} {values[1]:>18}")


if __name__ == "__main__":
    compare()
