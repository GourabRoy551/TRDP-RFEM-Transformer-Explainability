# absLRP mapping onto BERT

Independent implementation: `code/bert_abslrp.py` and `code/primitive_rules.py`.
Entry point for CPU verification: `code/step2_checks.py`. `code/abslrp_setup.py`
is exec'd into a namespace after s1_common imports, following kshap_setup.
The shared dataset code is executed unchanged. The new absLRP path uses our
independent implementation and the shared setup/evaluator. Mosaic baseline
paths deliberately load the existing RFEM and attention implementations,
including Meghna's original loader/adapter, as required by the protocol.

Reference: Vukadin et al., DOI 10.1145/3649458; author manuscript
https://arxiv.org/abs/2412.09311v1, Section 3.1, Eq. 12, Algorithm 1.
Reference code: https://github.com/davor10105/relative-absolute-magnitude-propagation,
commit 130e4e14cdae2da07dae7da5941f09988294d775. No code files were copied
from that repository. Step 1 imports it for verification only; BERT code has
no repository dependency and does not import it.

## Rule and numerical boundaries

For each local operation f with fixed parameters theta and incoming R:

```text
z = f(x; theta)
za = f(abs(x); abs(theta))
scale = stop_gradient(R / (abs(z) + 1e-9))
raw_Ri = xi * grad_xi(z + za, grad_outputs=scale)
Ri = raw_Ri / (sum_nonbatch(abs(raw_Ri)) + 1e-9)
```

One local autograd call obtains gradients for all input arguments. Each
input is detached from adjacent operations, then requires grad locally.
Parameter tensors are read and detached, never changed. No module copies,
HF forward replacements or explainer hooks are used. Signs remain signed.
Every multi-input return is normalized separately, as in construct_abslrp_rule.
The first dimension is batch, and all other dimensions participate in its
normalization. A zero raw map remains zero and is counted separately.
The normalized absolute mass is only approximately one because of epsilon.

For linear layers, including biases in z, the independently derived raw rule is
sum_j 2 * max(x_i*w_ji, 0) * R_j / (abs(z_j)+epsilon). Bias affects the
denominator but is not itself an attributed input. The generic autograd
implementation is tested against this expression.

## Operation-to-source table

Repository paths below are relative to `abslrp_gae/abslrp/`.

| BERT operation | Implementation / forward | Reference and propagation choice |
|---|---|---|
| Token, position, segment lookups | Read loaded embedding weights; keep t, p, s separate | BERT-specific extension of ViT PositionEmbed; attribute the looked-up vectors, not discrete ids or the entire vocabulary table |
| Three-way embedding sum | (t+s)+p, matching HF addition order | modified_modules/resnet.py ResidualAddition plus rules/base.py generic rule, generalized to three inputs; one three-input boundary, each return normalized separately |
| All 25 LayerNorms | Native F.layer_norm for inference | modified_modules/vision_transformer.py LayerNormalization; local rule recomputes detached mean/variance separately for x and abs(x), with abs gamma/beta in the latter |
| Q/K/V projections | Three actual affine maps stacked on a qkv axis | primitives/vision_transformer.py attention_explain and modified_modules/vision_transformer.py QKVLayer; stack relevance then apply ONE local projection rule, equivalent to one concatenated affine projection |
| Head selection / reshape / transpose | Pure tensor indexing and reshape | attention_explain; inverse reshape scatters/sums relevance, with no extra generic rule or normalization |
| Scaled QK transpose | (q @ k.T) * head_dim^(-1/2) | QKMultiply and paper self-attention paragraph; generic two-input rule with positive scale folded into operation; q/k separately normalized |
| Attention mask | Require all tokens visible, batch one, no padding | BERT-specific restriction from prompt. HF additive attention mask is zero here and omitted; padding or masked attention is rejected |
| Attention softmax | Native softmax for inference | SoftmaxAttention for relevance: detach max and exponent sum, separately recomputed for original/absolute inputs; do not use the ordinary softmax Jacobian for LRP |
| Probabilities times V | probabilities @ V | AttentionVMultiply; generic two-input rule returning probability and V relevance |
| Attention output projection | Affine with loaded dense weights/bias | rules/base.py generic rule |
| Attention residual | a+h | ResidualAddition; separately normalized branch returns, attention branch propagated then added to skip return at shared h |
| FFN input projection | Affine | rules/base.py generic rule |
| Exact GELU | F.gelu | rules/base.py generic leaf rule including original and absolute-input activation |
| FFN output projection | Affine | rules/base.py generic rule |
| FFN residual | f+u | ResidualAddition / block_explain; normalized FFN and skip returns recombined at u by addition |
| CLS pooling | Select hidden[:,0] | CLSTokenPool; put relevance back at CLS, zero at the other positions; no extra normalization |
| Pooler affine, tanh | Read loaded pooler parameters; torch.tanh | rules/base.py generic rule, separately at each operation |
| Classifier affine | Read loaded classifier parameters | rules/base.py generic rule |
| Dropout | Omitted in explicit eval inference | Identity in eval. Reject any model/submodule in training mode |

### BERT-specific choices

HF BERT uses post-LN blocks; the ViT reference uses pre-LN blocks. We reverse
the actual BERT graph: LN2 -> residual split -> FFN -> combine at u -> LN1 ->
residual split -> attention -> combine at h. Reordering operations to match
ViT would change the model and is not done.

BERT's separate Q/K/V affine layers are evaluated separately for native forward
parity, then stacked for the single relevance boundary. A test compares this
rule with a concatenated affine layer on the same random tensors. This avoids
silently giving three independently normalized projection contributions the
same mass. Q/K/V branches *upstream* of that shared projection still have their
individual normalization, matching the reference.

Folding the positive attention scale into QK retains native HF multiplication
order. The reference multiplies q first. These are mathematically equivalent;
finite precision and epsilon can produce tiny numerical differences. Direct
primitive parity (Step 1) and end-to-end forward parity are measured separately.

Native F.layer_norm/softmax are used by the ordinary explicit forward for
numerical parity and for correct Gradient x Input. Only the local LRP rule
uses detached statistics. LN's local recomputed arithmetic may differ from
native optimized forward by roundoff; its derivation and normalization are
checked independently. This separation prevents accidentally computing the
Gradient x Input baseline through the LRP surrogate derivatives.

Only encoder BERT, absolute positions, exact GELU, batch one, length within
the configured position limit, and all-one attention masks are accepted.
No truncation, decoder cache, cross attention, padding or hidden dropout is
silently substituted. A caller may supply the target class for later mosaics;
the default is the explicit forward's predicted class.

## Contrast and scores

Seed the target with normalized one-hot relevance. Seed the other classes
with normalized (1-onehot), then independently traverse the same forward tape.
Final contrast is target tensors minus others tensors. AG News therefore
averages its other three class seeds before propagation; SST-2 has one other
class. This follows the repository's two-pass procedure, not the paper prose's
single signed starting vector. With nonlinear local normalizations these
procedures should not be assumed interchangeable.

`abslrp` is the signed hidden-dimension sum of the contrastive word-vector
relevance R(t). `abslrp_target` uses target-only R(t). `grad_x_input` is the
true target-logit derivative with respect to t, multiplied elementwise by t,
then summed over hidden dimensions. No absolute value is applied to scores.
The local model is not modified or differentiated with respect to its parameters.

Each WordPiece retains its score at its own position. The later unchanged
word_groups/group_scores sums pieces into words and excludes special tokens
and punctuation from masking. No explanation or faithfulness evaluation is
performed for S9/D1 in Step 2 beyond forward parity; those worked examples
belong to Step 3.

## Intermediate data and branch diagnostics

The API returns target, others and contrast tensors separately:

- `hidden`: full hidden-dimension relevance at embedding output and layers
  1-12, captured after all backward paths at a shared state have combined.
  Sum hidden dimensions for the token-by-layer map.
- `word`, `position`, `segment`: each embedding relevance component.
- `embedding_raw`: pre-normalization returns in order word, segment, position.
- `residual_attention_raw` and `residual_ffn_raw`: raw local returns in order
  transformed branch then skip branch. Full tensors retain the signs.
- `probability_raw` and `value_raw`: pre-normalization relevance at probs*V;
  `q`, `k`, `v`: normalized branch relevance before projection. Sum absolute
  entries within each head for head mass diagnostics.
- `attentions`: actual forward matrices, layers x batch x head x token x token.
- `audits`: finite flag, raw absolute mass and normalized absolute mass at
  every rule/input for both starts.

Branch shares must be computed from the saved **raw** returns, not the
independently unit-normalized returns. For a chosen pass, sum abs(raw) for
each branch, then divide by the sum across those branches. If the total is
zero, mark undefined. Contrast raw tensors are pos_raw minus others_raw;
take their absolute values only AFTER subtraction. These are local diagnostic
shares under this rule, not conserved percentages of the classifier logit.
The two sequential residual splits cannot be summed as three global routes
without defining a further combination; later V4 figures must state their
definition and retain both original split tables.

## Correctness evidence and scope

See `outputs/checks/step2/` and `STEP2_SUMMARY.md` for measured outcomes.
The checks cover forward parity, analytic rules, per-step normalization,
repeatability and true HF Gradient x Input agreement. Step 1 already checked
six primitives against the pinned repository. GPU float32 versus CPU float64
rankings, evaluation-curve identity, faithfulness and runtime remain for
later steps. No benchmark result can be inferred from correctness alone.

The first validation run incorrectly demanded zero HF hooks. Transformers
5.4.0 itself lazily installs output-capture hooks when hidden states/attention
are requested (utils/output_capturing.py). The check now records those native
hooks after a reference warmup and asserts that our explainer leaves them
unchanged, along with parameter version counters. No explainer hooks are added.

## Step 3 display choices and observation

V2 uses A^(l) alongside relevance on h^(l-1), the states addressed by that
attention. It includes all backward paths, so it must not be described as
an attention-only attribution. V1 and V5 show scaled colors with raw numbers
and explicit scale labels; R6 scales each method by its own max absolute score.
Random control has five orders and no attribution map; its R6 row says so.
The target and others maps nearly cancel on S9/D1, also in CPU float64.
The chosen rules and main float32 outputs were kept unchanged. The extra
two-example CPU diagnostic is not the later CPU/GPU precision gate.

## Final aggregate definitions

V3 uses each text's absolute contrastive Q+K+V relevance mass before the joint
projection rule, normalized over the heads of that layer. Dataset heatmaps
average these per-text shares. Probability/V raw head masses are also retained,
so this visualization choice does not erase the other saved diagnostic.

For V4, let a be the transformed attention branch's fraction of the two raw
absolute masses at its residual, and f the transformed FFN branch's fraction
at its residual. The two original splits are plotted separately. A third
overview defines FFN=f, attention=(1-f)*a, skip=(1-f)*(1-a), per text/layer,
before averaging. This hierarchical convention is not a globally conserved
decomposition. Bootstrap intervals resample texts independently for each share.

V6 sums WordPieces by the original grouping, takes the positive part of each
signed word score, then reports its function/content split under the frozen
stopword list. It excludes special tokens and punctuation. Nonpositive total
maps have undefined shares, counted rather than replaced with zero.

Text-mosaic Focus uses the requested target, not the predicted class. The
attention methods remain class agnostic. Random words supplies orders rather
than scores; for Focus only, each of its five seeded permutations is assigned
descending positive weights M through 1 and their Focus values are averaged.
This is our explicit adaptation, not an original absLRP or RFEM rule. SST-2
confidence intervals resample pair-level means over both orders. Source reuse
across mosaics remains a dependence limitation. All original methods are loaded
unchanged, including Meghna's source and its existing notebook adapter.
