"""Exec into a run namespace AFTER s1_common imports and environment guard.

Caller sets DS. Definitions only: CPU setup never starts a watchdog or GPU job.
"""
EXP = AGN.parent / 'abslrp_bert'
CFG = DATASETS[DS]
SHARED = CFG['shared']
exec(compile(SHARED.read_text(encoding='utf-8'),str(SHARED),'exec'),globals())
assert (MODEL_NAME,MODEL_REVISION) == (CFG['model'],CFG['revision'])
assert sha256_file(CFG['source']) == EXPECTED_SOURCE_SHA256
assert (SEED,TIE_DRAWS,RANDOM_CONTROL_DRAWS,BOOTSTRAP_DRAWS,PROB_TOLERANCE) == (42,5,5,2000,1e-4)
source_tree = ast.parse(CFG['source'].read_text(encoding='utf-8-sig'))
SPECIAL_TOKENS,PUNCT_SET = source_assignment('SPECIAL_TOKENS'),source_assignment('PUNCT_SET')
CHUNK_SIZE = 100
SCORE_DEVICE = torch.device('cpu')
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
# Do not invoke the legacy path-writing helpers. The caller supplies OUT/SPLIT_FRAMES.
tokenizer,model = load_pretrained(local_only=True)
model = model.cpu().float().eval()
assert model.config._attn_implementation == 'eager' and model.config.output_attentions
MASK_ID = tokenizer.mask_token_id
