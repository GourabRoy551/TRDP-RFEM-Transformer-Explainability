"""Outer thermal watchdog for the absLRP-on-BERT experiment (abslrp_bert/). Runs in its own terminal.

Adapted from bert_rfem_agnews/final_tools/final_watchdog.py with the SAME limits and logic; the only change is
that every file it writes stays inside abslrp_bert/ (flag, lock, log), so the hash-protected folders are untouched.

Start it BEFORE any GPU job (double-click abslrp_bert/START_WATCHDOG.bat) and leave it running:
  - reads GPU (pynvml, else nvidia-smi), ACPI thermal zone and CPU (LibreHardwareMonitor/OpenHardwareMonitor) every 10 s;
  - if one sensor stays at or above its limit for 60 s -> writes abslrp_bert/THERMAL_STOP.flag
    (GPU jobs check it between batches, save a checkpoint and exit);
  - if a GPU job still holds abslrp_bert/GPU_BUSY.lock 120 s after the flag -> kills that process (taskkill /T /F);
  - if no sensor can be read for 6 polls in a row -> writes the flag too (fail-safe);
  - logs every reading to abslrp_bert/logs/watchdog_log.csv (jobs use its age to check that the watchdog is alive).
To resume after a stop: let the laptop cool, delete THERMAL_STOP.flag by hand, restart the job (it resumes from checkpoints).
"""
import csv, json, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAG, LOCK = ROOT / 'THERMAL_STOP.flag', ROOT / 'GPU_BUSY.lock'
LOG = ROOT / 'logs' / 'watchdog_log.csv'
LIMITS_C = {'gpu_c': 90.0, 'acpi_zone_c': 95.0, 'cpu_lhm_c': 95.0}   # same limits as the shared code
POLL_SECONDS, TRIP_SECONDS, KILL_GRACE_SECONDS, FAILURE_LIMIT = 10, 60, 120, 6
TRIP_READINGS = TRIP_SECONDS // POLL_SECONDS
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

PS_SENSOR_SCRIPT = r'''
$zone = $null
try {
  $z = Get-CimInstance -Namespace root/cimv2 -ClassName Win32_PerfFormattedData_Counters_ThermalZoneInformation -ErrorAction Stop
  $zone = ($z | ForEach-Object { if ($_.HighPrecisionTemperature) { $_.HighPrecisionTemperature / 10.0 - 273.15 } else { $_.Temperature - 273.15 } } | Measure-Object -Maximum).Maximum
} catch {}
$cpu = $null
foreach ($ns in 'root/LibreHardwareMonitor', 'root/OpenHardwareMonitor') {
  try {
    $s = Get-CimInstance -Namespace $ns -ClassName Sensor -ErrorAction Stop | Where-Object { $_.SensorType -eq 'Temperature' -and $_.Identifier -like '*cpu*' }
    if ($s) { $cpu = ($s | Measure-Object -Property Value -Maximum).Maximum; break }
  } catch {}
}
@{acpi_zone_c = $zone; cpu_lhm_c = $cpu} | ConvertTo-Json -Compress
'''

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    pynvml, NVML = None, None


def gpu_c():
    if NVML is not None:
        try:
            return float(pynvml.nvmlDeviceGetTemperature(NVML, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            pass
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW)
        return float(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def windows_c():
    try:
        out = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', PS_SENSOR_SCRIPT],
                             capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW)
        data = json.loads(out.stdout.strip() or '{}')
        return {k: (float(v) if v is not None else None) for k, v in data.items()}
    except Exception:
        return {'acpi_zone_c': None, 'cpu_lhm_c': None}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(row):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.is_file()
    with LOG.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['time_utc', 'gpu_c', 'acpi_zone_c', 'cpu_lhm_c', 'lock', 'flag', 'event'])
        if new:
            w.writeheader()
        w.writerow(row)


def raise_flag(reason):
    if not FLAG.exists():
        FLAG.write_text(json.dumps({'time_utc': now(), 'reason': reason}, indent=1), encoding='utf-8')
        print(f'\n[{now()}] THERMAL STOP: {reason}', flush=True)


def kill_lock_holder():
    try:
        pid = int(json.loads(LOCK.read_text(encoding='utf-8'))['pid'])
    except Exception as e:
        return f'could not read pid from GPU_BUSY.lock ({e})'
    subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], capture_output=True, text=True, creationflags=NO_WINDOW)
    return f'killed pid {pid} (job did not stop within {KILL_GRACE_SECONDS} s of the flag)'


def main():
    print(f'absLRP-BERT watchdog | limits {LIMITS_C} | trip after {TRIP_SECONDS} s | log {LOG}', flush=True)
    print(f'Python: {sys.executable}', flush=True)
    hot, failures, flag_seen_at, peak = {k: 0 for k in LIMITS_C}, 0, None, {}
    while True:
        r = {'gpu_c': gpu_c(), **windows_c()}
        values = {k: v for k, v in r.items() if v is not None}
        event = ''
        if not values:
            failures += 1
            if failures >= FAILURE_LIMIT:
                raise_flag(f'no temperature sensor readable for {failures} polls (fail-safe)')
                event = 'fail-safe flag'
        else:
            failures = 0
            for k, v in values.items():
                peak[k] = max(peak.get(k, -1e9), v)
                hot[k] = hot[k] + 1 if v >= LIMITS_C[k] else 0
                if hot[k] >= TRIP_READINGS:
                    raise_flag(f'{k} = {v:.1f} C stayed >= {LIMITS_C[k]:.0f} C for {TRIP_SECONDS} s')
                    event = 'flag'
        if FLAG.exists():
            flag_seen_at = flag_seen_at or time.time()
            if LOCK.exists() and time.time() - flag_seen_at > KILL_GRACE_SECONDS:
                event = kill_lock_holder()
                print(f'[{now()}] {event}', flush=True)
        else:
            flag_seen_at = None
        log({'time_utc': now(), **{k: r.get(k) for k in LIMITS_C}, 'lock': LOCK.exists(), 'flag': FLAG.exists(),
             'event': event})
        status = ' | '.join(f'{k[:-2]} {v:.0f}C' for k, v in values.items()) or 'no sensor'
        peaks = ' '.join(f'{k[:-2]}={v:.0f}' for k, v in peak.items())
        print(f'\r[{datetime.now():%H:%M:%S}] {status} | peak {peaks} | job {"RUNNING" if LOCK.exists() else "idle"}'
              f'{" | STOP FLAG" if FLAG.exists() else ""}      ', end='', flush=True)
        time.sleep(POLL_SECONDS)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nwatchdog stopped by user')
