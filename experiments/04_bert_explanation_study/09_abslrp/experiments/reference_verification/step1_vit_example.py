"""Guarded README ViT reproduction; only the pinned reference supplies relevance."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'abslrp_bert'
import os
for key, relative in [('TMP','tmp'), ('TEMP','tmp'), ('MPLCONFIGDIR','tmp/matplotlib'),
                      ('TORCH_HOME','cache/torch')]:
    (EXP / relative).mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(EXP / relative)
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
import timm, einops, pydantic, torchvision
from PIL import Image as PILImage
from safetensors.torch import load_file
from torchvision.models import ViT_B_16_Weights
REPO = EXP / 'third_party/relative-absolute-magnitude-propagation'
sys.path.insert(0, str(REPO))
from abslrp_gae.abslrp.rules.models import VisionTransformerAbsLRPRule
from abslrp_gae.abslrp.relevancy_methods import AbsLRPRelevancyMethod
from abslrp_gae.utils import preprocess_image, renormalize_images
sys.path.insert(0, str(EXP / 'tools'))
import abslrp_guard
ENV = gpu_guard.assert_rfem_env()

assert not Path.cwd().resolve().is_relative_to(REPO.resolve())
OUT = EXP / 'outputs/checks/step1'
OUT.mkdir(parents=True, exist_ok=True)
SHARED = ROOT / 'bert_rfem_agnews/shared_code/rfem_shared_agnews.py'
exec(compile(SHARED.read_text(encoding='utf-8'), str(SHARED), 'exec'), globals())
assert TEMP_LIMITS_C == {'gpu_c':90.0, 'acpi_zone_c':95.0, 'cpu_lhm_c':95.0}
assert TEMP_POLL_SECONDS == 10 and TEMP_TRIP_CONSECUTIVE == 6 and SENSOR_FAILURE_LIMIT == 6

class GuardedWatchdog(SensorLimitWatchdog):
    def tripped(self):
        if abslrp_guard.thermal_stop_requested() and not self.stop_event.is_set():
            self.reason = 'THERMAL_STOP.flag from outer watchdog'
            self.stop_event.set()
        return super().tripped()

def check_stop(*args):
    if abslrp_guard.thermal_stop_requested() or watchdog.tripped():
        raise ThermalStop(watchdog.reason or 'outer thermal stop')

torch.set_num_threads(4)
torch.manual_seed(42)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
abslrp_guard.require_outer_watchdog()
weights = EXP / 'cache/vit_base_patch16_224/model.safetensors'
assert weights.is_file()
assert sha256_file(weights) == '32aa17d6e17b43500f531d5f6dc9bc93e56ed8841b8a75682e1bb295d722405b'
status = dict(state='running', device='cuda', env=ENV,
              model='vit_base_patch16_224.augreg2_in21k_ft_in1k',
              model_revision='063c6c38a5d8510b2e57df480445e94b231dad2c',
              repository_commit=(EXP / 'third_party/COMMIT.txt').read_text().strip(),
              weights_sha256=sha256_file(weights), image_sha256=sha256_file(REPO / 'images/dog_cat.jpeg'),
              downloaded_weights_authorized=True,
              packages={name:importlib.metadata.version(name) for name in ['timm','einops','pydantic','torchvision']})
json_save(OUT / 'vit_STATUS.json', status)
with abslrp_guard.GpuJob('abslrp_bert Step 1 README ViT example'):
    watchdog = GuardedWatchdog(TEMP_LIMITS_C, TEMP_POLL_SECONDS, TEMP_TRIP_CONSECUTIVE,
                               SENSOR_FAILURE_LIMIT, OUT / 'vit_temperature_log.csv')
    watchdog.start()
    try:
        first = watchdog.read()
        if not any(first.get(k) is not None for k in TEMP_LIMITS_C):
            raise ThermalStop('no readable sensor at startup')
        check_stop()
        model = timm.create_model('vit_base_patch16_224', pretrained=False)
        model.load_state_dict(load_file(str(weights)), strict=True)
        model.eval().cuda()
        # The reference uses unfused QK/softmax/V; align the comparison forward.
        for block in model.blocks:
            block.attn.fused_attn = False
            block.register_forward_pre_hook(check_stop)
        x = preprocess_image(PILImage.open(REPO / 'images/dog_cat.jpeg').convert('RGB'), True).unsqueeze(0).cuda()
        with torch.no_grad():
            base_logits = model(x).detach()
        check_stop()
        VisionTransformerAbsLRPRule().apply(model)
        # Verify the reference modifications preserve the original prediction.
        logits = model(x.detach().requires_grad_(True))
        error = float((base_logits - logits.detach()).abs().max())
        assert error <= 1e-5, error
        del logits
        check_stop()
        torch.cuda.synchronize()
        started = time.perf_counter()
        relevance = AbsLRPRelevancyMethod(model, 'cuda').relevancy(x.detach())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        check_stop()
        assert tuple(relevance.shape) == (1,3,224,224) and torch.isfinite(relevance).all()
        # Save the repo-normalized channel relevance as well as the plotted sum.
        values = relevance[0].numpy()
        heat = values.sum(axis=0)
        heat = heat / (np.abs(heat).max() + 1e-9)
        probs = base_logits.softmax(-1)[0].cpu()
        top = torch.topk(probs,5)
        labels = ViT_B_16_Weights.DEFAULT.meta['categories']
        predictions = [dict(class_id=int(i), label=labels[int(i)], probability=float(p)) for p,i in zip(top.values,top.indices)]
        np.savez_compressed(OUT / 'vit_dog_cat_relevance.npz', relevance=values, heatmap=heat,
                            logits=base_logits.cpu().numpy(), input=x.cpu().numpy())
        saved = np.load(OUT / 'vit_dog_cat_relevance.npz')
        assert np.array_equal(saved['relevance'],values) and np.isfinite(saved['heatmap']).all()
        pd.DataFrame(heat).to_csv(OUT / 'vit_dog_cat_heatmap.csv',index=False)
        image_data = renormalize_images(x.detach().cpu(),True)[0].permute(1,2,0).numpy().clip(0,1)
        fig,axes = plt.subplots(1,2,figsize=(8,4),layout='constrained')
        axes[0].imshow(image_data)
        axes[0].set_title('README input: dog_cat.jpeg')
        im = axes[1].imshow(heat,cmap='seismic',vmin=-1,vmax=1)
        axes[1].set_title('Contrastive absLRP (repository)')
        for ax in axes: ax.axis('off')
        fig.colorbar(im,ax=axes[1],shrink=0.75,label='Signed relevance / max absolute value')
        fig.suptitle(f"ViT-base, one image: target {predictions[0]['label']} (p={predictions[0]['probability']:.3f})",fontsize=10)
        fig.savefig(OUT / 'vit_dog_cat_example.png',dpi=200)
        fig.savefig(OUT / 'vit_dog_cat_example.pdf')
        plt.close(fig)
        status.update(state='complete', complete=True, reference_forward_max_abs_error=error,
                      explanation_seconds=elapsed, top5=predictions, relevance_shape=list(relevance.shape),
                      relevance_min=float(values.min()), relevance_max=float(values.max()),
                      peak_gpu_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    except ThermalStop as exc:
        status.update(state='thermal_stop',complete=False,reason=str(exc))
        raise
    except Exception as exc:
        status.update(state='failed',complete=False,error=repr(exc))
        raise
    finally:
        watchdog._check(watchdog.read())
        watchdog.stop()
        if watchdog._thread:
            watchdog._thread.join(timeout=25)
        status.update(peak_temperatures_c=dict(watchdog.peak),thermal_reason=watchdog.reason,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        json_save(OUT / 'vit_STATUS.json',status)
print(json.dumps(status,indent=2))
