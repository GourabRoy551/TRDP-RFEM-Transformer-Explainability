"""Experiment E: worked example of Experiments A and B on one sentence (S9). CPU only, one forward pass.

    <rfem python> 03_bert_embedding\\expE_s9_walkthrough.py

Same definitions as expB_embedding.py and expA_identity.py, applied to the report's worked example S9 (SST-2 model):
  t_i = E_tok[x_i], p_i = E_pos[i], s_i = E_seg[0], x_i = t_i + p_i + s_i, e_i = LN(x_i) = hidden_states[0][i]
  per token: ||t||, ||p||, ||s||, cos(x, t), cos(x, p), cos(x, s)
  cos_self(i, l) = cos(h_i^(l), h_i^(0));  ident(i, l) = 1 if argmax_j cos(h_i^(l), h_j^(0)) == i
Checks: max |LN(t + p + s) - hidden_states[0]| < 1e-5 (asserted); cos_self(., 0) = 1 and ident(., 0) = 1 (asserted).
Typicality (reported, not asserted): S9's per-group means placed in the distribution of the 872 SST-2 texts
(B_per_text.csv, A_per_text.parquet), as percentiles.
Outputs: outputs/sst2/E_S9_per_token.csv, E_S9_by_layer.csv, E_S9_typicality.csv, E_STATUS.json;
final_figures/FINAL_E_S9_embedding_walkthrough.{pdf,png,csv}; E_* keys in final_numbers.json.
"""
from s1_common import *                      # import block first: all libraries before any CUDA call
from matplotlib.lines import Line2D
ENV = gpu_guard.assert_rfem_env()

DS = 'sst2'
CFG = DATASETS[DS]
OUT = out_dir(DS)
SHARED = CFG['shared']
exec(compile(SHARED.read_text(encoding='utf-8'), str(SHARED), 'exec'), globals())
assert MODEL_NAME == CFG['model'] and MODEL_REVISION == CFG['revision'], (MODEL_NAME, MODEL_REVISION)
assert sha256_file(CFG['source']) == EXPECTED_SOURCE_SHA256, 'preserved TRDP1 source changed'
source_tree = ast.parse(CFG['source'].read_text(encoding='utf-8-sig'))
SPECIAL_TOKENS, PUNCT_SET = source_assignment('SPECIAL_TOKENS'), source_assignment('PUNCT_SET')
TEXT = dict((s, t) for s, t, _ in source_assignment('sentences'))['S9']
torch.manual_seed(SEED)
torch.set_float32_matmul_precision('highest')
sw_sha, sw_n = freeze_stopwords()

tokenizer, model = load_pretrained(local_only=True)
model = model.cpu().float().eval()
assert getattr(model.config, 'position_embedding_type', 'absolute') == 'absolute'
EMB = model.bert.embeddings
ids = tokenizer(TEXT)['input_ids']
toks = tokenizer.convert_ids_to_tokens(ids)
lab = token_group_labels(toks, word_groups, is_punctuation_token)
T = len(ids)


def cos(a, b):
    return F.cosine_similarity(a.double(), b.double(), dim=-1)


def ln(v):
    return F.layer_norm(v, EMB.LayerNorm.normalized_shape, EMB.LayerNorm.weight, EMB.LayerNorm.bias, EMB.LayerNorm.eps)


t0 = time.time()
with torch.no_grad():
    ii = torch.tensor([ids])
    out = model(input_ids=ii, output_hidden_states=True)
    e = out.hidden_states[0][0]
    t = EMB.word_embeddings.weight[ii[0]].detach()
    p = EMB.position_embeddings.weight[:T].detach()
    s = EMB.token_type_embeddings.weight[0].expand(T, -1).detach()
    x = (t + s) + p                                                           # same order as BertEmbeddings
    ln_err = float((ln(x) - e).abs().max())
    assert ln_err < 1e-5, f'LN(t+p+s) differs from hidden_states[0] by {ln_err:.2e}'
    hs = torch.stack(out.hidden_states, 0)[:, 0].double()                    # (13, T, 768)
    n = F.normalize(hs, dim=-1)
    cos_self = (n * n[0:1]).sum(-1).numpy()                                   # (13, T)
    ident = (( n @ n[0].T).argmax(-1) == torch.arange(T)).numpy()             # (13, T)
    probs = out.logits.softmax(-1)[0]
assert np.allclose(cos_self[0], 1, atol=1e-6) and ident[0].all()
pred = int(probs.argmax())
tok = pd.DataFrame(dict(pos=range(T), token=toks, group=lab, t_norm=t.double().norm(dim=-1).numpy(),
                        p_norm=p.double().norm(dim=-1).numpy(), s_norm=s.double().norm(dim=-1).numpy(),
                        cos_x_t=cos(x, t).numpy(), cos_x_p=cos(x, p).numpy(), cos_x_s=cos(x, s).numpy(),
                        cos_self_L12=cos_self[12], ident_L12=ident[12]))
layers = pd.DataFrame([dict(layer=l, pos=i, token=toks[i], group=lab[i], cos_self=float(cos_self[l, i]),
                            ident=bool(ident[l, i])) for l in range(13) for i in range(T)])
tok.to_csv(OUT / 'E_S9_per_token.csv', index=False)
layers.to_csv(OUT / 'E_S9_by_layer.csv', index=False)

# ---- typicality: S9's per-group means within the 872 SST-2 texts ----
Bt = pd.read_csv(OUT / 'B_per_text.csv')
At = pd.read_parquet(OUT / 'A_per_text.parquet')
s9_grp = tok.groupby('group')[['t_norm', 'cos_x_t', 'cos_x_s']].mean()
s9_layer = layers.assign(group_all='all')
typ = []
for g in ['function', 'content']:
    for m in ['t_norm', 'cos_x_t', 'cos_x_s']:
        ref = Bt[Bt.group == g][m]
        typ.append(dict(measure=f'{m} ({g} words)', s9=float(s9_grp.loc[g, m]), median_872=float(ref.median()),
                        percentile=float((ref <= s9_grp.loc[g, m]).mean() * 100), n_ref=len(ref)))
for g in ['function', 'content', 'all']:
    sub = layers[(layers.layer == 12) & ((layers.group == g) if g != 'all' else True)]
    for m, col in [('cos_self', 'mean_cos'), ('ident', 'ident_share')]:
        v = float(sub[m].mean())
        ref = At[(At.group == g) & (At.layer == 12)][col]
        typ.append(dict(measure=f'{m} layer 12 ({g})', s9=v, median_872=float(ref.median()),
                        percentile=float((ref <= v).mean() * 100), n_ref=len(ref)))
typ = pd.DataFrame(typ)
typ.to_csv(OUT / 'E_S9_typicality.csv', index=False)

# ---- figure ----
C_T, C_P, C_S = '#2a78d6', '#eb6834', '#1baf7a'           # Figure B colours: word, position, segment
GCOL = {'CLS': '#6250d6', 'SEP': '#eda100', 'function': '#e87ba4', 'content': '#1baf7a', 'punctuation': MUTED}
plt.rcParams.update(STYLE_RC)
fig, axes = plt.subplots(3, 1, figsize=(TEXTW, 6.6), gridspec_kw=dict(height_ratios=[1, 1, 1.75], hspace=0.42))
fw = tok[tok.group == 'function']
n_seg = int((fw.cos_x_s > fw.cos_x_t).sum())
xs = np.arange(T)
ax = axes[0]
ax.bar(xs - 0.2, tok.t_norm, 0.38, color=C_T, label='‖t‖ word vector')
ax.bar(xs + 0.2, tok.p_norm, 0.38, color=C_P, label='‖p‖ position vector')
ax.axhline(tok.s_norm.iloc[0], color=C_S, ls='--', lw=1.3, label=f'‖s‖ segment vector ({tok.s_norm.iloc[0]:.2f}, same for all)')
ax.set_ylabel('Vector length'); ax.set_xlim(-0.6, T - 0.4)
ax.set_title('a  What is added to make each input:  x = t + p + s', loc='left')
ax.legend(frameon=False, fontsize=6.8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.05))
ax.set_xticks([])
ax = axes[1]
for col, c, mk, labl in [('cos_x_t', C_T, 'o', 'cos(x, t)  word'), ('cos_x_s', C_S, 's', 'cos(x, s)  segment'),
                         ('cos_x_p', C_P, '^', 'cos(x, p)  position')]:
    ax.plot(xs, tok[col], ls='none', marker=mk, ms=5, color=c, mec='white', mew=0.5, label=labl)
ax.set_ylim(0, 1.02); ax.set_xlim(-0.6, T - 0.4); ax.set_ylabel('Cosine with the input x')
ax.set_title(f'b  Which part the input looks like ({n_seg} of {len(fw)} function words: closer to segment than word)', loc='left')
ax.legend(frameon=False, fontsize=6.8, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.05))
ax.set_xticks([])
for a in axes[:2]:
    a.grid(axis='y', color='#E3E3E3', lw=0.6); a.set_axisbelow(True); a.spines[['top', 'right']].set_visible(False)
    for i, g in enumerate(lab):
        if g == 'function':
            a.axvspan(i - 0.5, i + 0.5, color=GCOL['function'], alpha=0.08, lw=0, zorder=0)
ax = axes[2]
im = ax.imshow(cos_self, aspect='auto', cmap=matplotlib.colors.LinearSegmentedColormap.from_list('c', ['#FFFFFF', INK]),
               vmin=0, vmax=1, origin='upper', extent=(-0.5, T - 0.5, 12.5, -0.5), interpolation='nearest')
for l in range(13):
    for i in range(T):
        if ident[l, i]:
            ax.plot(i, l, marker='o', ms=2.6, color='white' if cos_self[l, i] > 0.55 else INK, ls='none')
ax.set_yticks(range(0, 13, 2)); ax.set_ylabel('Layer ℓ (0 = input)')
ax.set_xticks(xs); ax.set_xticklabels(toks, rotation=40, ha='right', rotation_mode='anchor', fontsize=7.2)
for tl, g in zip(ax.get_xticklabels(), lab):
    tl.set_color(GCOL[g]); tl.set_fontweight('bold' if g in ('function', 'content') else 'normal')
ax.set_title('c  Does each token stay itself?  colour = cos(hᵢ⁽ˡ⁾, eᵢ);  • = still closest to its own input', loc='left')
cax = ax.inset_axes([1.01, 0, 0.018, 1]); cb = fig.colorbar(im, cax=cax); cb.ax.tick_params(labelsize=7)   # keeps columns aligned with a, b
fig.legend(handles=[Line2D([], [], ls='', marker='s', color=GCOL[g], label=GROUP_LABELS[g]) for g in
                    ['function', 'content', 'CLS', 'SEP', 'punctuation']], frameon=False, fontsize=6.8, ncol=5,
           loc='upper center', bbox_to_anchor=(0.5, 0.975), title='token label colours (shaded columns in a, b = function words)',
           title_fontsize=6.8)
fig.suptitle(f'S9 (predicted: {CLASS_NAMES[pred]}): {TEXT}', fontsize=8, x=0.01, ha='left', y=0.995, fontweight='bold', color=INK)
plotted = pd.concat([tok.assign(panel='a_b'), layers.assign(panel='c')], ignore_index=True)
# plotted numbers = the saved per-token tables
saved = pd.read_csv(OUT / 'E_S9_per_token.csv')
assert np.allclose(saved.t_norm, tok.t_norm) and np.allclose(saved.cos_x_s, tok.cos_x_s)
save_figure(fig, 'FINAL_E_S9_embedding_walkthrough', plotted)
plt.close(fig)

# ---- numbers ----
def w(token):
    r = tok[tok.token == token]
    assert len(r) == 1, token
    return r.iloc[0]


num = {'E_S9_function_words_closer_to_segment': f'{n_seg} of {len(fw)}', 'E_S9_ln_check_max_abs_err': ln_err, 'E_S9_n_tokens': T, 'E_S9_predicted_class': CLASS_NAMES[pred]}
for wd in ['a', 'and', 'the', 'that', 'for', 'disappointing', 'hollow', 'sequel', 'original']:
    r = w(wd)
    num.update({f'E_S9_{wd}_t_norm': round(float(r.t_norm), 4), f'E_S9_{wd}_cos_x_t': round(float(r.cos_x_t), 4),
                f'E_S9_{wd}_cos_x_s': round(float(r.cos_x_s), 4), f'E_S9_{wd}_cos_self_L12': round(float(r.cos_self_L12), 4),
                f'E_S9_{wd}_ident_L12': bool(r.ident_L12)})
for g in ['function', 'content']:
    num[f'E_S9_{g}_t_norm_mean'] = round(float(s9_grp.loc[g, 't_norm']), 4)
num['E_S9_all_cos_self_L12_mean'] = round(float(cos_self[12].mean()), 4)
num['E_S9_all_ident_L12_share'] = round(float(ident[12].mean()), 4)
num['E_S9_last_layer_still_identifiable'] = [toks[i] for i in range(T) if ident[12, i]]
num['E_S9_typicality_percentiles'] = {r.measure: round(r.percentile, 1) for r in typ.itertuples()}
update_numbers(num)
json_save(OUT / 'E_STATUS.json', dict(state='complete', device='cpu', runtime_s=time.time() - t0, ln_check_max_abs_err=ln_err,
                                      env=ENV, model=MODEL_NAME, model_revision=MODEL_REVISION, stopwords_sha256=sw_sha,
                                      utc=datetime.now(timezone.utc).isoformat()))
pd.set_option('display.width', 220)
print(tok.round(3).to_string(index=False))
print(typ.round(3).to_string(index=False))
print(f'LN check {ln_err:.1e}; layer 12: mean cos_self {cos_self[12].mean():.3f}, identifiable {ident[12].mean():.0%} '
      f'({num["E_S9_last_layer_still_identifiable"]})')
