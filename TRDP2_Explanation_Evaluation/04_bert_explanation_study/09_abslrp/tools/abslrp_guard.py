"""GPU guard for every absLRP-on-BERT GPU script (abslrp_bert/). Adapted from bert_rfem_agnews/final_tools/gpu_guard.py.

Named abslrp_guard (not gpu_guard) so it never collides with the gpu_guard module that s1_common imports.
Same semantics as gpu_guard, but its flag and lock live in abslrp_bert/, and it ALSO respects the old project-wide
flag and lock in bert_rfem_agnews/ (read-only: it never writes or deletes them), so no two GPU jobs ever overlap.

    import sys; from pathlib import Path
    ROOT = Path(__file__).resolve().parents[N]                       # project root
    sys.path.insert(0, str(ROOT / 'bert_rfem_agnews' / '03_bert_embedding'))
    from s1_common import *                                          # all libraries first (WinError 6714)
    ENV = gpu_guard.assert_rfem_env()                                # existing check: rfem interpreter + CUDA
    sys.path.insert(0, str(ROOT / 'abslrp_bert' / 'tools')); import abslrp_guard
    abslrp_guard.require_outer_watchdog()                            # refuses if START_WATCHDOG.bat is not running
    with abslrp_guard.GpuJob('abslrp_bert/code/run_full.py sst2'):
        wd = start_inner_watchdog(...)                               # shared-code SensorLimitWatchdog (kshap_setup pattern)
        for batch in ...:
            if abslrp_guard.thermal_stop_requested() or wd.tripped():
                save checkpoint; write the reason to STATUS.json; break
"""
import json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]                          # abslrp_bert/
FLAG, LOCK = ROOT / 'THERMAL_STOP.flag', ROOT / 'GPU_BUSY.lock'
WATCHDOG_LOG = ROOT / 'logs' / 'watchdog_log.csv'
OLD_ROOT = ROOT.parent / 'bert_rfem_agnews'                         # earlier sessions' flag and lock (read only)
OLD_FLAG, OLD_LOCK = OLD_ROOT / 'THERMAL_STOP.flag', OLD_ROOT / 'GPU_BUSY.lock'


def thermal_stop_requested():
    return FLAG.exists() or OLD_FLAG.exists()


def outer_watchdog_alive(max_age_s=120):
    """abslrp_watchdog.py appends to logs/watchdog_log.csv every ~10 s."""
    return WATCHDOG_LOG.is_file() and time.time() - WATCHDOG_LOG.stat().st_mtime < max_age_s


def require_outer_watchdog():
    if not outer_watchdog_alive():
        raise SystemExit('The outer watchdog is not running (abslrp_bert/logs/watchdog_log.csv is missing or older '
                         'than 120 s). Start abslrp_bert/START_WATCHDOG.bat in its own window, then rerun.')


def _pid_alive(pid):
    out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True)
    return str(pid) in out.stdout


def _holder(lock):
    try:
        return json.loads(lock.read_text(encoding='utf-8'))
    except Exception:
        return {}


class GpuJob:
    """Holds abslrp_bert/GPU_BUSY.lock (with our PID) for a GPU job; waits while this or the old lock is held."""

    def __init__(self, name, poll_seconds=30):
        self.name, self.poll = name, poll_seconds

    def __enter__(self):
        for flag in (FLAG, OLD_FLAG):
            if flag.exists():
                raise SystemExit(f'{flag} exists ({flag.read_text(encoding="utf-8").strip()}). '
                                 'Let the laptop cool, ask the user to delete the flag, then restart.')
        require_outer_watchdog()
        while LOCK.exists() or OLD_LOCK.exists():
            lock = LOCK if LOCK.exists() else OLD_LOCK
            holder = _holder(lock)
            if holder.get('pid') and not _pid_alive(holder['pid']):
                raise SystemExit(f'Stale {lock} from dead pid {holder["pid"]} ({holder.get("job")}). '
                                 'Check that job, then ask the user to delete the lock by hand.')
            print(f'GPU busy ({holder.get("job")}, {lock}); waiting {self.poll} s ...', flush=True)
            time.sleep(self.poll)
        LOCK.write_text(json.dumps({'pid': os.getpid(), 'job': self.name,
                                    'started_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}),
                        encoding='utf-8')
        return self

    def __exit__(self, *exc):
        try:
            if _holder(LOCK).get('pid') == os.getpid():
                LOCK.unlink()
        except FileNotFoundError:
            pass
        return False
