"""Common import/path block. No work or CUDA calls during import."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
EXP=ROOT/'abslrp_bert'
import os
original_hf=os.environ.get('HF_HOME',str(Path(os.environ.get('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'huggingface'))
os.environ['HF_HUB_CACHE']=os.environ.get('HF_HUB_CACHE',os.environ.get('HUGGINGFACE_HUB_CACHE',str(Path(original_hf)/'hub')))
for key,rel in [('TMP','tmp'),('TEMP','tmp'),('MPLCONFIGDIR','tmp/matplotlib'),('XDG_CACHE_HOME','cache'),('TORCH_HOME','cache/torch')]:
    (EXP/rel).mkdir(parents=True,exist_ok=True);os.environ[key]=str(EXP/rel)
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
sys.path.insert(0,str(ROOT/'bert_rfem_agnews/03_bert_embedding'))
from s1_common import *
sys.path.insert(0,str(EXP/'tools'))
import abslrp_guard

LABELS={'kernel_shap':'Kernel SHAP','norm_weighted':'Norm-weighted attention','raw_attention':'Raw attention',
        'meghna_rfem':"Meghna's RFEM",'attention_rollout':'Standard rollout','rfem_K0.0':'Our RFEM (K = 0)',
        'random_control':'Random words','abslrp':'absLRP','abslrp_target':'absLRP target only','grad_x_input':'Gradient x Input'}
METHOD_ORDER=['abslrp','abslrp_target','grad_x_input','kernel_shap','norm_weighted','raw_attention','meghna_rfem','attention_rollout','rfem_K0.0','random_control']
COLORS={'abslrp':'#0072B2','abslrp_target':'#56B4E9','grad_x_input':'#CC79A7','kernel_shap':'#1B9E9E',
        'norm_weighted':'#D2691E','raw_attention':'#A03C96','meghna_rfem':'#2E8B57','attention_rollout':'#C98A00',
        'rfem_K0.0':'#4472C4','random_control':'#8C8C8C'}
TOPICS={0:'World',1:'Sports',2:'Business',3:'Sci/Tech'}

def exec_shared(ds,namespace):
    shared=DATASETS[ds]['shared']
    exec(compile(shared.read_text(encoding='utf-8'),str(shared),'exec'),namespace)
    cfg=DATASETS[ds]
    assert (namespace['MODEL_NAME'],namespace['MODEL_REVISION'])==(cfg['model'],cfg['revision'])
    assert namespace['sha256_file'](cfg['source'])==namespace['EXPECTED_SOURCE_SHA256']
    namespace['source_tree']=ast.parse(cfg['source'].read_text(encoding='utf-8-sig'))
    for key in ['SPECIAL_TOKENS','PUNCT_SET']: namespace[key]=namespace['source_assignment'](key)

def load_functions(path,names,namespace):
    """Execute unchanged AST-extracted function definitions, never module main."""
    source=path.read_text(encoding='utf-8-sig');tree=ast.parse(source)
    selected=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert {n.name for n in selected}==set(names),(path,names)
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)

def read_chunks(folder,kind):
    paths=sorted((folder/'chunks').glob(kind+'_*.parquet'))
    assert paths,(folder,kind)
    return pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False),encoding='utf-8')
    # Windows readers can briefly hold a file without delete sharing.
    # Retry only the output rename, never model/evaluation computations.
    for attempt in range(40):
        try: os.replace(tmp,path);break
        except PermissionError:
            if attempt==39: raise
            time.sleep(.05)

def checked_numbers(key,path):
    """Register the saved table only, not unverified values from caller memory."""
    frame=pd.read_csv(path,keep_default_na=False,na_values=[''])
    records=json.loads(frame.to_json(orient='records',double_precision=15))
    dest=EXP/'abslrp_numbers.json'
    data=json.loads(dest.read_text(encoding='utf-8-sig')) if dest.exists() else {}
    data[key]=records
    write_json(dest,data)
