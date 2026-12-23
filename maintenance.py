"""Memory pressure, model idle policy and parked KV slot accounting."""

import ctypes
from dataclasses import dataclass

from config import WorkerConfig

_SYSCTLBYNAME = ctypes.CDLL(None).sysctlbyname
_SYSCTLBYNAME.argtypes = [
    ctypes.c_char_p,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_void_p,
    ctypes.c_size_t,
]
_SYSCTLBYNAME.restype = ctypes.c_int


def pressure():
    level = ctypes.c_int()
    size = ctypes.c_size_t(ctypes.sizeof(level))
    if _SYSCTLBYNAME(
        b"kern.memorystatus_vm_pressure_level",
        ctypes.byref(level),
        ctypes.byref(size),
        None,
        0,
    ):
        return 1
    return level.value


TRIMMING = ("PACK", "TRIM", "DROP")


@dataclass(slots=True)
class IdlePolicy:
    """Track global maintenance separately from individual slot ages."""

    config: WorkerConfig
    last_trim: float = 0
    last_save: float = 0
    retry_save: float = 0
    trims: int = 0

    def choose(self, now, used, level, footprint, can_save):
        elapsed = now - used
        can_trim = self.last_trim < used
        if level >= 4 and elapsed > 15:
            return "EVICT"
        if level >= 2 and elapsed > 10 and can_trim:
            return "DROP"
        if elapsed >= self.config.unload_seconds:
            return "UNLOAD"
        if can_trim and elapsed >= self.config.trim_seconds and footprint > self.config.trim_gib:
            return "PACK" if self.config.cold_int8 else "TRIM"
        if (
            can_save and elapsed >= self.config.save_seconds
            and self.last_save < used and now >= self.retry_save
        ):
            return "IDLESAVE"
        # Give the active turn five seconds before considering a parked slot.
        return "RECLAIM" if elapsed >= 5 else None

    def record(self, command, ok, now):
        if ok and command in ("SAVE", "IDLESAVE", "TRIM", "PACK"):
            self.last_save = now
        if not ok:
            self.retry_save = now + 60
        if command in TRIMMING:
            self.last_trim = now
            self.trims += 1


class SlotMemory:
    """Monotonic ages for residency, independent of global model idle time.

    Updates and snapshots are serialized by the worker queue condition.
    """

    def __init__(self, timeout, slot_count):
        self.timeout = timeout
        self.slot_count = slot_count
        self.reclaimed = self.deferred = self.released_bytes = 0
        self.reset()

    def reset(self):
        self.report = {}
        self.used = {}
        self.retry = {}

    def update(self, report, *, used_at=None):
        self.report = report
        occupied = {s["slot"] for s in report["slots"] if s["tokens"] or s["snapshots"]}
        self.used = {i: t for i, t in self.used.items() if i in occupied}
        selected = report["active_slot"]
        if used_at is not None and selected in occupied:
            self.used[selected] = used_at
            self.retry.pop(selected, None)

    def candidate(self, now):
        selected = self.report.get("active_slot")
        if not self.timeout or selected not in range(self.slot_count):
            return None
        eligible = (
            i
            for i, last in self.used.items()
            if i < self.slot_count
            and i != selected
            and now - last >= self.timeout
            and now >= self.retry.get(i, 0)
        )
        return min(eligible, key=self.used.get, default=None)

    def record_reclaim(self, slot, released, ok, now):
        if ok:
            self.reclaimed += 1
            self.released_bytes += released
        else:
            self.deferred += 1
            self.retry[slot] = now + 300

    def snapshot(self, now):
        slots = [
            dict(
                s,
                idle_seconds=int(now - self.used[s["slot"]])
                if s["slot"] in self.used
                else None,
            )
            for s in self.report.get("slots", [])
        ]
        return dict(
            self.report,
            slots=slots,
            kv_bytes=sum(s["kv_bytes"] for s in slots),
            snapshot_bytes=sum(s["snapshot_bytes"] for s in slots),
            reclaimed=self.reclaimed,
            deferred=self.deferred,
            released_bytes=self.released_bytes,
        )
