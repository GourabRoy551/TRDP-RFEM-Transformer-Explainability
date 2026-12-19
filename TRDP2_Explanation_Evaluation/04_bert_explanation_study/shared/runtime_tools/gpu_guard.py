"""Guard used by EVERY final-report GPU script (Sessions 1 and 2).

    import sys; sys.path.insert(0, str(ROOT / 'final_tools')); import gpu_guard
    gpu_guard.assert_rfem_env()                 # first line of every script, GPU or not
    with gpu_guard.GpuJob('04_kernel_shap/run_shap.py agnews'):
        ... start the shared-code SensorLimitWatchdog as in the AG News notebooks ...
        for batch in ...:
            if gpu_guard.thermal_stop_requested() or watchdog.tripped():
                save checkpoint; record the reason in STATUS.json; break
"""
import json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

RFEM_PYTHON = r'__RFEM_PYTHON__'
ROOT = Path(__file__).resolve().parents[1]
FLAG, LOCK = ROOT / 'THERMAL_STOP.flag', ROOT / 'GPU_BUSY.lock'


def assert_rfem_env(require_cuda=True):
    exe = os.path.normcase(os.path.realpath(sys.executable))
    if exe != os.path.normcase(os.path.realpath(RFEM_PYTHON)):
        raise SystemExit(f'Wrong interpreter: {sys.executable}\nRun with: {RFEM_PYTHON}')
    if require_cuda:
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('CUDA is not available in the rfem env; stop and tell the user.')
    return env_info()


def env_info():
    info = {'python': sys.executable, 'python_version': sys.version.split()[0]}
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:
        info['import_error'] = repr(e)
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                             capture_output=True, text=True, timeout=10)
        info['driver'] = out.stdout.strip()
    except Exception:
        info['driver'] = None
    return info


def thermal_stop_requested():
    return FLAG.exists()


def _pid_alive(pid):
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True)
    return str(pid) in out.stdout


class GpuJob:
    """Holds GPU_BUSY.lock (with our PID) for the duration of a GPU job; waits while another job holds it."""

    def __init__(self, name, poll_seconds=30):
        self.name, self.poll = name, poll_seconds

    def __enter__(self):
        if FLAG.exists():
            raise SystemExit(f'THERMAL_STOP.flag exists ({FLAG.read_text(encoding="utf-8").strip()}). '
                             'Let the laptop cool, delete the flag, then restart.')
        while LOCK.exists():
            try:
                holder = json.loads(LOCK.read_text(encoding='utf-8'))
            except Exception:
                holder = {}
            if holder.get('pid') and not _pid_alive(holder['pid']):
                raise SystemExit(f'Stale GPU_BUSY.lock from dead pid {holder["pid"]} ({holder.get("job")}). '
                                 'Check that job, then delete the lock by hand.')
            print(f'GPU busy ({holder.get("job")}); waiting {self.poll} s ...', flush=True)
            time.sleep(self.poll)
        LOCK.write_text(json.dumps({'pid': os.getpid(), 'job': self.name,
                                    'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}),
                        encoding='utf-8')
        return self

    def __exit__(self, *exc):
        try:
            if json.loads(LOCK.read_text(encoding='utf-8')).get('pid') == os.getpid():
                LOCK.unlink()
        except FileNotFoundError:
            pass
        return False
