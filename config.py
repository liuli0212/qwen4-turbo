"""Shared configuration constants, worker policy parsing and display helpers."""

from dataclasses import dataclass, replace
import os
from pathlib import Path

from tokens import VOCAB_SIZE

MODEL = "Qwen4-35B-A3B-oQ6e-mtp"
MODEL_DIR = Path(
    os.getenv("Q4_MODEL_DIR") or (Path.home() / ".omlx/models/mlx-community" / MODEL)
).expanduser()
HERETIC_MODEL_DIR = Path.home() / ".omlx/models/dsif2012/Qwen4-35B-A3B-Heretic-oQ6e-mtp"
DRAFT_DIR = Path(
    os.getenv("Q4_DRAFT_DIR") or (Path.home() / ".omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2")
).expanduser()

PORT = int(os.getenv("Q4_PORT", "8317"))
KEY_FILE = Path(
    os.getenv("Q4_API_KEY_FILE") or (Path.home() / ".hermes/qwen-turbo.key")
).expanduser()

LIMIT = 524288
TITLE_MAX_TOKENS = 256
DEFAULT_MAX_TOKENS = max(1, int(os.getenv("Q4_DEFAULT_MAX_TOKENS", "32768")))


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    seed: int | None = None

    def __post_init__(self):
        if type(self.temperature) not in (int, float) or not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be in [0, 2]")
        if type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(self.top_k) is not int or not 0 <= self.top_k <= VOCAB_SIZE:
            raise ValueError(f"top_k must be an integer in [0, {VOCAB_SIZE}]")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**64):
            raise ValueError("seed must be an unsigned 64-bit integer")

    @classmethod
    def from_env(cls):
        values = {}
        for field, parse in (("temperature", float), ("top_p", float), ("top_k", int)):
            key = "Q4_" + field.upper()
            if key in os.environ:
                try:
                    values[field] = parse(os.environ[key])
                except ValueError:
                    raise ValueError(f"Invalid {key}") from None
        return cls(**values)

    def for_request(self, req):
        # An explicit zero is meaningful for temperature, top_k and seed.
        return replace(self, **{
            k: req[k] for k in ("temperature", "top_p", "top_k", "seed")
            if req.get(k) is not None
        })

    def public_params(self):
        return dict(temperature=self.temperature, top_p=self.top_p, top_k=self.top_k)


DEFAULT_SAMPLING = Sampling.from_env()


def format_bytes(n, *, include_tb=True):
    units = (
        ((1e12, "TB"), (1e9, "GB"), (1e6, "MB"), (1e3, "KB"))
        if include_tb
        else ((1e9, "GB"), (1e6, "MB"), (1e3, "KB"))
    )
    for factor, unit in units:
        if n >= factor:
            return f"{n / factor:.2f} {unit}"
    return f"{n} B"


@dataclass(frozen=True, slots=True)
class WorkerConfig:
    """Validated native worker cache, persistence and idle-policy settings."""

    cache_dir: Path
    custom_cache_dir: bool
    state_dir: Path
    persist: bool
    cache_min: int
    cache_stride: int
    idle_stride: int
    cold_int8: bool
    save_seconds: int
    trim_gib: float
    trim_seconds: int
    unload_seconds: int
    slot_idle_seconds: int
    cache_gc_seconds: int = 600

    @classmethod
    def from_env(cls, *, limit=LIMIT):
        raw_cache = os.environ.get("Q4_CACHE_DIR")
        custom_cache = bool(raw_cache)
        cache_dir = (
            Path(raw_cache) if raw_cache else Path.home() / ".cache/qwen4-turbo/pages"
        )
        state_dir = (
            cache_dir / ".monitor"
            if raw_cache
            else Path.home() / ".local/state/qwen4-turbo"
        )
        trim_seconds = max(5, int(os.getenv("Q4_TRIM_SECONDS", "1800")))
        gc_seconds = int(os.getenv("Q4_CACHE_GC_SECONDS", "600"))
        return cls(
            cache_gc_seconds=max(10, gc_seconds) if gc_seconds > 0 else 0,
            cache_dir=cache_dir,
            custom_cache_dir=custom_cache,
            state_dir=state_dir,
            persist=os.getenv("Q4_PERSIST", "0") == "1",
            cache_min=min(limit, max(256, int(os.getenv("Q4_CACHE_MIN", "16384")))),
            cache_stride=min(65536, max(1, int(os.getenv("Q4_CACHE_STRIDE", "16384")))),
            idle_stride=min(65536, max(1, int(os.getenv("Q4_IDLE_STRIDE", "4096")))),
            cold_int8=os.getenv("Q4_IDLE_INT8", "0") == "1",
            save_seconds=max(5, int(os.getenv("Q4_SAVE_SECONDS", "300"))),
            trim_gib=max(1, float(os.getenv("Q4_TRIM_GIB", "64"))),
            trim_seconds=trim_seconds,
            unload_seconds=max(
                trim_seconds + 1, int(os.getenv("Q4_UNLOAD_SECONDS", "7200"))
            ),
            slot_idle_seconds=max(0, int(os.getenv("Q4_SLOT_IDLE_SECONDS", "1800"))),
        )

    def prepare_cache_dir(self):
        if not self.persist:
            return
        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Never chmod a pre-existing user-supplied cache root.
        if not self.custom_cache_dir:
            self.cache_dir.chmod(0o700)

    def subprocess_env(self, ledger_dir):
        env = dict(os.environ, Q4_PERF_STATS="1", Q4_SLOT_METRICS="1",
                   Q4_CACHE_MIN=str(self.cache_min), Q4_IDLE_INT8=str(int(self.cold_int8)),
                   Q4_SAVE_SECONDS=str(self.save_seconds), Q4_SLOT_IDLE_SECONDS=str(self.slot_idle_seconds),
                   Q4_TRIM_GIB=str(self.trim_gib), Q4_TRIM_SECONDS=str(self.trim_seconds),
                   Q4_UNLOAD_SECONDS=str(self.unload_seconds))
        if self.persist:
            env["Q4_PERSIST"] = "1"
            env["Q4_CACHE_DIR"] = str(self.cache_dir)
            env["Q4_CACHE_STRIDE"] = str(self.cache_stride)
            env["Q4_IDLE_STRIDE"] = str(self.idle_stride)
            env["Q4_WRITE_LEDGER"] = str(ledger_dir)
        else:
            env["Q4_PERSIST"] = "0"
            env.pop("Q4_CACHE_DIR", None)
            env.pop("Q4_WRITE_LEDGER", None)
        return env

    def policy_dict(self):
        return dict(
            persist=self.persist,
            **DEFAULT_SAMPLING.public_params(),
            minimum=self.cache_min,
            stride=self.cache_stride,
            idle_stride=self.idle_stride,
            slot_idle_seconds=self.slot_idle_seconds,
            cache_gc_seconds=self.cache_gc_seconds,
            save_seconds=self.save_seconds,
            trim_seconds=self.trim_seconds,
            trim_gib=self.trim_gib,
            unload_seconds=self.unload_seconds,
        )
