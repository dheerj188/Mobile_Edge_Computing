"""Time-series loading and state construction shared by the scripts."""
import json
from pathlib import Path

import numpy as np

from .env import N_RSU, N_SERVICE

DATA_DIR = Path(__file__).resolve().parents[2] / "Code" / "time_series_data"

# Load state from the read json file hashmap in this order.
STATE_ORDER = [f"({i}, {j})" for i in range(1, N_RSU + 1) for j in range(1, N_SERVICE + 1)] + ["rem_time_2", "allocs_2"]


def load_series(path):
    path = Path(path)
    if not path.exists() and not path.is_absolute():
        path = DATA_DIR / path
    with open(path) as f:
        return json.load(f)


def raw_state(series, ep, t):
    return [series[key][ep][t] for key in STATE_ORDER]


def normalize(st):
    """Flux.normalize is LinearAlgebra.normalize: divide by the L2 norm (in Float64), then Float32."""
    x = np.asarray(st, dtype=np.float64)
    return (x / np.linalg.norm(x)).astype(np.float32)
