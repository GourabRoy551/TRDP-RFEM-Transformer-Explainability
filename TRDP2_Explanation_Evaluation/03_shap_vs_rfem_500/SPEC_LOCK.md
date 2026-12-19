# SPEC_LOCK: RFEM baseline specification (`literal_trdp1`)

Locked on 2026-10-03 (Prompt 01). The machine-readable twin is [SPEC_LOCK.json](SPEC_LOCK.json). Its 73 line anchors are checked against the read-only snapshots in [references/trdp1_snapshot/](references/trdp1_snapshot/) by `tests/test_spec_lock.py`.

**Precedence:** executable code, then docstrings, then `context.md` or report prose. Where they disagree, the code defines `literal_trdp1` and the disagreement is listed in §9. The three implementations are deliberately **not** harmonized.

| Model | Script (SHA-256 prefix) | Filter | μ/σ region | Readout |
|---|---|---|---|---|
| BERT | `rfem_pipeline.py` (`f10ea65d…`) | **binary indicator** | full T×T matrix | row 0 (`[CLS]`) |
| CLIP Text | `rfem_clip_pipeline.py` (`7b0d8781…`) | value-preserving, causal | lower triangle incl. diagonal | row `eos_pos` = T−1 |
| CLIP Vision | `rfem_clip_vision_pipeline.py` (`19767725…`) | value-preserving | full 50×50 matrix | row 0 (CLS), columns 1..49 → 7×7 |

## 1. K values

`K ∈ {0.0, 0.3, 0.5, 1.0}` exactly. This is the `K_VALUES` list in all three scripts: BERT L69, CLIP Text L82, CLIP Vision L106. Every K is computed and reported. **No best K is selected**, and no selection rule is pre-registered.

## 2. Input attention

Each model is run once per input, in float32 eval mode, with `output_attentions=True`. That yields L = 12 attention tensors in `outputs.attentions` order, where index 0 is the first encoder layer. Each tensor has shape (1, H, T, T).

| | H | T | Notes |
|---|---|---|---|
| BERT | 12 | wordpieces + `[CLS]` + `[SEP]` | `tokenizer(text, return_tensors="pt")`: no padding, no truncation (L340) |
| CLIP Text | **8** | `eos_pos + 1` | padded to 77 (L414). `eos_pos = argmax(input_ids)` (L417) is the first `<\|endoftext|>`, id 49407, which is the largest vocab id. Attentions trimmed to `[:, :, :T, :T]` (L424) |
| CLIP Vision | 12 | 50 (CLS + 49 patches) | `CLIPImageProcessor` defaults (L154): shortest edge 224 bicubic, centre crop 224, rescale, CLIP normalize |

In this environment (transformers 5.4.0), requesting attentions selects `attn_implementation="eager"` automatically. RFEM code must assert this and must assert that `attentions is not None`.

## 3. Step 1: residual, normalization, per-head rollout

For every head h and layer l:

$$N_h^{(l)} = \frac{A_h^{(l)} + I}{\max\!\big(\mathrm{rowsum}(A_h^{(l)} + I),\ 10^{-9}\big)}$$

The rows are normalized, and the clamp at 1e-9 is applied to the row sum. See BERT L384–385, CLIP Text L479–480 and CLIP Vision L609–610.

**Multiplication order** (BERT L380/L386, CLIP Text L475/L481, CLIP Vision L605/L611):

$$M_0 = I,\qquad M_l = N_h^{(l)}\,M_{l-1}\quad(l = 1..12),\qquad \hat A_h = N_h^{(12)} N_h^{(11)}\cdots N_h^{(1)}$$

The newest layer is multiplied on the **left**. Heads are never averaged in RFEM. Each N is row-stochastic, so every row of Â_h sums to 1 and mean(Â_h) = 1/T over the full matrix.

The standard rollout is kept as a diagnostic only. It averages the heads of each layer first, then applies the same residual, normalization and order. The BERT version omits the clamp (L360). That has no numeric effect, because every row sum is at least 1.

## 4. Step 2: K-sigma statistics and filter

The threshold is computed as float32 tensor arithmetic, with σ the population std (`unbiased=False`):

$$\tau_h(K) = \mu_h + K\,\sigma_h$$

An entry survives iff Â_h(i,j) ≥ τ_h(K). The comparison is **greater than or equal**.

| Model | μ_h, σ_h computed over | Filter (executable) | Lines |
|---|---|---|---|
| BERT | all T² entries | **Ā_h(i,j) = 1** if Â_h(i,j) ≥ τ, else 0 | L421–424 |
| CLIP Text | the T(T+1)/2 entries with i ≥ j | Ā_h(i,j) = **Â_h(i,j)** if i ≥ j and Â_h(i,j) ≥ τ, else 0 | L511, L524–533 |
| CLIP Vision | all 50² entries | Ā_h(i,j) = **Â_h(i,j)** if Â_h(i,j) ≥ τ, else 0 | L649–652 |

**BERT filter verification.** The prompt asked whether BERT keeps R_h or sets surviving values to one. The executable BERT filter **changes surviving values to 1**: `torch.where(R_h >= threshold_h, torch.ones_like(R_h), torch.zeros_like(R_h))` at L424. Its own docstring (L405–407), the file header (L6) and `context.md` §5a/§10/§15 all claim it is value-preserving. `literal_trdp1` therefore uses the **binary** filter for BERT and the value-preserving filter for both CLIP adapters. See §9, D1.

At K = 0 the threshold equals μ_h. For BERT and CLIP Vision μ_h = 1/T exactly. For CLIP Text μ_h = 2/(T+1) over the lower triangle.

## 5. Step 3: head weights and aggregation

$$w_h = \max_{i,j} \hat A_h(i,j)\qquad A_{\text{rfem}}(K) = \sum_h w_h\,\bar A_h(K)$$

The weights come from the **pre-filter** rollout, so they are K-independent. There is no division by Σw_h or by H. See BERT L449/L456, CLIP Text L558/L565 and CLIP Vision L673/L680.

All four K values reuse one set of per-head rollouts per input (BERT L635–639, CLIP Text L767–770, CLIP Vision L880–884).

Expected consequences, to be confirmed numerically in Prompt 02:
- **BERT:** score_j = Σ of w_h over the heads whose row-0 entry j survives. Scores therefore take at most 2^12 distinct values, and **tied scores are expected**.
- **CLIP Text:** row 0 of every causal Â_h is e₀, so Â_h(0,0) = 1 and **w_h = 1 for all 8 heads** (`context.md` §16).
- **CLIP Vision:** the CLS–CLS entry inflates σ_h. `context.md` §17 reports all-zero patch maps at K ≥ 0.3 for some images.

## 6. Readout and token exclusions

| Model | Readout row | Kept by TRDP1 | TRDP1 display exclusion (not part of the math) |
|---|---|---|---|
| BERT | `agg[0]` (L674) | all T columns | raw WordPiece exactly in `{[CLS],[SEP],[PAD]}` or in the set `.,!?;:'"()-` (L71–72, L463–464) |
| CLIP Text | `agg[eos_pos]` (L817) | all T columns | `<\|startoftext\|>`, `<\|endoftext\|>`, or BPE token with `</w>` stripped in the same punctuation set (L113, L120–124) |
| CLIP Vision | `agg[0]` (L923) | 50 columns | column 0 (CLS self). The 49 patch values are reshaped 7×7 row-major: patch p → row p // 7, column p % 7 (L170–171) |

**Rules for the 500-sample metrics** (prompts 03–08 must follow these):
- **Text:** drop special tokens. Sum subword scores into the SHAP whole-word units (`whole_word_masker.split_word_units`, version `whole_word_v3_clitic_merge_no_boundary_placeholders`). Rank only `is_content` units. Punctuation and bracket units are never ranked or removed, which is the SHAP evaluator's rule. The TRDP1 single-string display exclusion is recorded but is **not** the metric rule.
- **Vision:** rank all 49 patches.

## 7. Tie-breaking and empty maps

TRDP1 defines no ranking. The locked rule is a **stable sort by descending score, with ties broken by ascending original index**: word position for text, patch index 0..48 for vision. RFEM scores are ≥ 0, so this is identical to the SHAP evaluators' rules: `rank_content_words` sorts by (−|φ|, index), and `rank_patches` uses `np.argsort(-flat, kind="stable")`.

A map is **empty** iff every ranked unit scores exactly 0.0. Empty maps are flagged per K. Their index-order ranking must never be presented as a meaningful RFEM ranking.

## 8. Numerical environment

- **Reference device:** CPU float32. TRDP1 never moves a model to the GPU.
- **GPU runs:** set `torch.backends.cudnn.allow_tf32 = False` and `torch.backends.cuda.matmul.allow_tf32 = False`. With the default cuDNN TF32 setting, CLIP Vision attentions differ from CPU by 1.8e-3. With TF32 off they differ by 7.2e-6 (ENVIRONMENT.json). Repeated CPU runs are bit-identical.
- **Model revisions** (`refs/main`):
  - BERT `95f0f6f8…` with `pytorch_model.bin`
  - CLIP `3d74acf9…` with `pytorch_model.bin`
  - The `refs/pr/*` safetensors-only snapshots are cached but not used.
- **Loading:** `local_files_only=True` and `HF_HUB_OFFLINE=1`.

## 9. Discrepancies: executable code vs docstrings vs `context.md`

| # | Where | Executable behavior | Conflicting claim | Effect on `literal_trdp1` |
|---|---|---|---|---|
| D1 | BERT filter | L424 **binarizes** survivors to 1 | Docstring L405–407 and header L6 ("keeps the original value"). `context.md` §5a quotes `torch.where(..., R_h, ...)` as the BERT code, and §10 #2, §15 and §17 ("identical to BERT pipeline") repeat the claim. CLIP Vision header L5 and L564 say the math is "identical to rfem_pipeline.py" | **Binary for BERT.** This is the most consequential difference: BERT scores become weighted head counts, with many ties |
| D2 | `context.md` file table, §15, §16 | `rfem_clip_eos_pipeline.py` does not exist in the TRDP1 folder | Listed as an active pipeline | None (not authoritative, not used) |
| D3 | Plot style | Fonts 26/28/22/32, DPI 200, `Reds.resampled(9)` for every matrix | `context.md` §7.1/§12: 18/20/16/24, DPI 150, Blues/Greens/magma. Vision L90 comment says "diverging blue=min, red=max" | Display only |
| D4 | CLIP Vision display | The overlay background is a **squashed** 224×224 resize of the full image (L158), but the model sees a shortest-edge resize plus **centre crop** (L154) | `context.md` §17 says it overlays on "the resized image" | TRDP1 overlays are spatially misaligned for non-square images. Prompts 07–08 must draw on the crop |
| D5 | CLIP Vision header L21 | CLS–CLS dominance does occur | Header claims "no BOS-sink issue". `context.md` §17 documents the CLS–CLS dominance phenomenon | Diagnostic: record CLS-sink mass |
| D6 | BERT standard rollout | No clamp (L360), unlike the per-head rollout | None | Diagnostic only, no numeric effect |
| D7 | Paper Eq. 3 vs code | Code row-normalizes (A+I) | Paper writes Π(A+I) unnormalized. `context.md` §6a documents this | Code (normalized) is locked |
| D8 | Paper Eq. 4 vs CLIP code | CLIP Text and CLIP Vision keep values | Paper Eq. 4 is binary (`context.md` §4) | Code is locked per adapter |
| D9 | Environment | Every script loads models at import time **without** `local_files_only` and creates `figs_pdf*` folders next to the script file (BERT L55–56, L327–332). The vision script also creates `input_images/` (L98–100) | `context.md` §13: Python 3.12 venv, models downloaded on first run | Prompt 02 parity code must import TRDP1 copies from a temporary folder with `HF_HUB_OFFLINE=1`, so neither the snapshot nor the TRDP1 folder is touched |
| D10 | Tokenizer classes | Under transformers 5.4, `BertTokenizer` and `CLIPTokenizer` are tokenizers-backed. `CLIPTokenizer` is `CLIPTokenizerFast` | TRDP1 (slow `CLIPTokenizer`) vs SHAP backend (`CLIPTokenizerFast`) | None. The 500 sentences give identical ids, and the EOS rule agrees with `clip_bpe_token_count` for 500/500 |
| D11 | Vision image discovery | `rglob` over both `*.jpg` and `*.JPG` (L937–941) would list each file twice on case-insensitive Windows | None | Not used: images come from the frozen manifest |
| D12 | `context.md` §11 | Not verified yet | BERT weights "typically 0.2–0.6", per-head mean = 1/T | To be checked against the numbers in Prompt 02 |

## 10. Prompt 03 parity tolerance

For BERT logits and CLIP similarities, the "existing tolerance" from the completed SHAP project's `config.json` `tolerances.batch_parity` is **BERT 2e-5** and **CLIP 1e-5**.
