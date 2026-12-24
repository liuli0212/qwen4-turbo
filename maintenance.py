"""Memory pressure and global model idle policy."""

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
        # Give the active turn five seconds before asking the engine to reclaim idle memory.
        if self.config.slot_idle_seconds > 0 and elapsed >= 5:
            return "RECLAIM"
        return None

    def record(self, command, ok, now):
        if ok and command in ("SAVE", "IDLESAVE", "TRIM", "PACK"):
            self.last_save = now
        if not ok:
            self.retry_save = now + 60
        if command in TRIMMING:
            self.last_trim = now
            self.trims += 1
