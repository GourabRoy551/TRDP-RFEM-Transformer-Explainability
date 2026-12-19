"""CPU primitive parity against the pinned reference; run outside the clone."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'abslrp_bert'
import os
for key, relative in [('TMP', 'tmp'), ('TEMP', 'tmp'), ('MPLCONFIGDIR', 'tmp/matplotlib')]:
    (EXP / relative).mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(EXP / relative)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
import timm, einops, pydantic, torchvision
import primitive_rules as ours
REPO = EXP / 'third_party/relative-absolute-magnitude-propagation'
sys.path.insert(0, str(REPO))
from abslrp_gae.abslrp.rules.base import AbsLRPModuleRule
from abslrp_gae.abslrp.modified_modules.vision_transformer import (
    LayerNormalization, SoftmaxAttention, QKMultiply, AttentionVMultiply)
from abslrp_gae.abslrp.modified_modules.resnet import ResidualAddition
ENV = gpu_guard.assert_rfem_env(require_cuda=False)

assert not Path.cwd().resolve().is_relative_to(REPO.resolve())
torch.set_num_threads(4)
rows = []
for dtype in (torch.float32, torch.float64):
    for seed in range(42, 47):
        generator = torch.Generator().manual_seed(seed)
        def rand(*shape):
            return torch.randn(*shape, generator=generator, dtype=dtype)
        weight, bias = rand(7, 5), rand(7)
        norm_weight, norm_bias = rand(5), rand(5)
        layer = torch.nn.Linear(5, 7).to(dtype)
        with torch.no_grad():
            layer.weight.copy_(weight); layer.bias.copy_(bias)
        cases = [
            ('Linear', layer, ours.linear, (rand(2, 3, 5),), (weight, bias), ()),
            ('LayerNormalization', LayerNormalization(1e-5, torch.nn.Parameter(norm_weight), torch.nn.Parameter(norm_bias)),
             ours.layer_norm, (rand(2, 3, 5),), (norm_weight, norm_bias), (1e-5,)),
            ('SoftmaxAttention', SoftmaxAttention(), ours.softmax_attention, (rand(2, 3, 5),), (), ()),
            ('QKMultiply', QKMultiply(), ours.qk_multiply, (rand(2, 2, 3, 5), rand(2, 2, 4, 5)), (), ()),
            ('AttentionVMultiply', AttentionVMultiply(), ours.attention_v_multiply,
             (rand(2, 2, 3, 4).softmax(-1), rand(2, 2, 4, 5)), (), ()),
            ('ResidualAddition', ResidualAddition(), ours.residual_addition, (rand(2, 3, 5), rand(2, 3, 5)), (), ())]
        for name, module, operation, inputs, parameters, constants in cases:
            module.eval()
            AbsLRPModuleRule().apply(module)
            leaves = tuple(value.detach().clone().requires_grad_(True) for value in inputs)
            output = module(*leaves)
            incoming = rand(*output.shape)
            reference = module.explain(incoming)
            if isinstance(reference, torch.Tensor):
                reference = (reference,)
            actual, raw = ours.propagate(operation, inputs, incoming, parameters, constants)
            forward = operation(*inputs, *parameters, *constants)
            forward_error = float((forward - output.detach()).abs().max())
            error = max(float((a - b).abs().max()) for a, b in zip(actual, reference))
            mass_error = max(float((a.flatten(1).abs().sum(-1) - 1).abs().max()) for a in actual)
            assert forward_error <= 1e-5, (name, forward_error)
            assert error <= 1e-5, (name, error)
            assert mass_error <= 1e-6, (name, mass_error)
            assert all(torch.isfinite(a).all() for a in actual)
            rows.append(dict(primitive=name, dtype=str(dtype), seed=seed, batch_size=2,
                             n_inputs=len(inputs), forward_max_abs_error=forward_error,
                             relevance_max_abs_error=error, normalization_max_error=mass_error))

out = EXP / 'outputs/checks/step1'
out.mkdir(parents=True, exist_ok=True)
table = pd.DataFrame(rows)
table.to_csv(out / 'primitive_parity.csv', index=False)
# Persist and re-read before reporting summary values.
saved = pd.read_csv(out / 'primitive_parity.csv')
assert len(saved) == 60 and (saved.relevance_max_abs_error <= 1e-5).all()
summary = dict(state='passed', device='cpu', test_cases=len(saved), primitives=6,
               max_abs_relevance_error=float(saved.relevance_max_abs_error.max()),
               max_abs_forward_error=float(saved.forward_max_abs_error.max()),
               max_normalization_error=float(saved.normalization_max_error.max()), env=ENV,
               packages={p: importlib.metadata.version(p) for p in ['timm','einops','pydantic','torchvision']},
               repository_commit=(EXP / 'third_party/COMMIT.txt').read_text().strip(),
               note='Independently implemented functional rules; reference imported only for this check.')
(out / 'primitive_parity_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
