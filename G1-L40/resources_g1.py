"""Best-effort host counters for the G1 monitor. Never initialise a CUDA context."""
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time


_TTL = 10.0
_lock = threading.Lock()
_cached = {}
_expires = 0.0
_previous_cpu = None
_previous_quota = None


def _cpu():
    """Linux CPU utilisation between two samples. Guest ticks are already counted."""
    global _previous_cpu, _previous_quota
    try:
        quota, period = map(int, Path("/sys/fs/cgroup/cpu.max").read_text().split())
        usage = int(dict(row.split() for row in Path("/sys/fs/cgroup/cpu.stat")
                         .read_text().splitlines())["usage_usec"])
        now = time.monotonic()
        prev, _previous_quota = _previous_quota, (now, usage)
        if prev is None or now <= prev[0]:
            return {}
        busy = (usage - prev[1]) * period / ((now - prev[0]) * 1e6 * quota)
        return {"cpu_percent": round(100 * min(1.0, max(0.0, busy)), 2)}
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        pass
    with Path("/proc/stat").open(encoding="ascii") as f:
        ticks = [int(n) for n in f.readline().split()[1:9]]
    total, idle = sum(ticks), ticks[3] + ticks[4]
    previous, _previous_cpu = _previous_cpu, (total, idle)
    if previous is None or total <= previous[0]:
        return {}
    busy = 1 - (idle - previous[1]) / (total - previous[0])
    return {"cpu_percent": round(100 * min(1.0, max(0.0, busy)), 2)}


def _memory(used, total):
    if total <= 0 or used < 0:
        return {}
    return {"ram_total_gib": round(total / 2**30, 3), "ram_gib": round(used / 2**30, 3),
            "ram_percent": round(100 * used / total, 2)}


def _ram():
    try:
        total = int(Path("/sys/fs/cgroup/memory.max").read_text())
        used = int(Path("/sys/fs/cgroup/memory.current").read_text())
        return _memory(used, total)
    except (OSError, ValueError):
        pass
    fields = {}
    with Path("/proc/meminfo").open(encoding="ascii") as f:
        for line in f:
            name, _, rest = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                fields[name] = int(rest.split()[0])
    total = fields["MemTotal"]
    return _memory((total - fields["MemAvailable"]) * 1024, total * 1024)


def _disk():
    # Report usage by mount, independently of the dashboard's working directory.
    mounts = {"disk": Path(__file__).resolve().parent}
    if os.name == "posix":
        mounts.update(root_disk="/", shm="/dev/shm")
    counters = {}
    for name, path in mounts.items():
        try:
            disk = shutil.disk_usage(path)
        except OSError:
            continue
        if disk.total <= 0:
            continue
        for field in ("free", "used", "total"):
            counters[f"{name}_{field}_gib"] = round(getattr(disk, field) / 2**30, 3)
        # A filesystem may reserve blocks. Its reported free and used need not sum to total.
        counters[f"{name}_percent"] = round(100 * disk.used / disk.total, 2)
    return counters


def _gpus():
    # Index is the driver's physical GPU index, not a process-local CUDA ordinal.
    fields = "index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=2,
        text=True, encoding="utf-8", errors="replace",
    ).stdout
    counters = {}
    keys = ("util", "mem_gib", "total_gib", "temp_c", "power_w")
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row or not row[0].strip().isdigit():
            continue
        index = int(row[0])
        for key, text in zip(keys, row[1:]):
            try:
                value = float(text)
            except ValueError:  # Unsupported temperature or power counters are common.
                continue
            if math.isfinite(value) and value >= 0:
                if key.endswith("_gib"):
                    value /= 1024
                counters[f"gpu{index}_{key}"] = round(value, 3)
        used, total = (counters.get(f"gpu{index}_{k}_gib") for k in ("mem", "total"))
        if used is not None and total:
            counters[f"gpu{index}_mem_percent"] = round(100 * used / total, 2)
    return counters


def sample():
    """Copy the last snapshot, refreshing at most once per 10 s in this process."""
    global _cached, _expires
    with _lock:
        if time.monotonic() >= _expires:
            values = {}
            for source in (_cpu, _ram, _disk, _gpus):
                try:
                    values.update(source())
                except (OSError, ValueError, KeyError, IndexError, csv.Error,
                        subprocess.SubprocessError):
                    # A missing utility or /proc counter must not break training.
                    continue
            _cached, _expires = values, time.monotonic() + _TTL
        return _cached.copy()
