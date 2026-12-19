# SPEC_AMENDMENT_01: BERT value-preserving sensitivity analysis

Approved by the author on 2026-10-03, before any 500-sentence RFEM result existed. The machine-readable version is [SPEC_AMENDMENT_01.json](SPEC_AMENDMENT_01.json). [SPEC_LOCK.md](SPEC_LOCK.md) itself is unchanged and stays frozen.

## What stays the same

`literal_trdp1` remains the **primary** baseline for every model. The primary BERT filter is still the executable TRDP1 behavior, `binary_indicator` (`rfem_pipeline.py:424`).

## What is added

One secondary BERT analysis, named `bert_value_preserving` and labelled "(sensitivity)" wherever it appears:

- **Filter:** Ā_h(i,j) = Â_h(i,j) if Â_h(i,j) ≥ μ_h + Kσ_h, else 0.
- **Reused from the primary run:** the same forward pass and per-head rollouts, μ_h, σ_h and thresholds, head weights w_h = max(Â_h), unnormalized aggregation, `[CLS]` readout, whole-word aggregation, ranking with positional tie-breaking, and K ∈ {0.0, 0.3, 0.5, 1.0}.
- **Reporting:** its results go in separate, labelled tables. They are never mixed into or substituted for the primary results, and no "better" variant is chosen.

## Why

SPEC_LOCK discrepancy D1. The TRDP1 BERT docstring, the file header and `context.md` §5a describe a value-preserving filter, but the executable code binarizes. Reporting both versions shows how much that discrepancy matters, without silently changing the baseline.

Both filters keep exactly the same entries. Empty-map and retained-word rates are therefore identical, and only the order among surviving words can differ.

## Implementation

The variant is registered in `shared/src/rfem_core.py` `SENSITIVITY_VARIANTS` and requested explicitly with `compute_rfem(..., sensitivity_variants=["bert_value_preserving"])`. Results are returned in `result.variants` and never alter `result.per_k`. Tests check that the primary result is unchanged, that survivors are identical, and that the registry matches this amendment.
