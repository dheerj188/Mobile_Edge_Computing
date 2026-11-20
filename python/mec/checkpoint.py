"""Save/load network weights. Also reads Julia checkpoints exported by tools/export_julia_weights.jl."""
import json
from pathlib import Path

import torch
from torch import nn


def save(net, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)


def load(net, path):
    path = Path(path)
    if path.suffix == ".json":
        load_julia_json(net, path)
    else:
        net.load_state_dict(torch.load(path))


def load_julia_json(net, path):
    """Load {"layers": [{"weight": rows (out x in), "bias": [...]}, ...]} into the Linear layers of net."""
    with open(path) as f:
        layers = json.load(f)["layers"]
    linears = [m for m in net.modules() if isinstance(m, nn.Linear)]
    assert len(linears) == len(layers), f"{len(linears)} Linear layers vs {len(layers)} in {path}"
    with torch.no_grad():
        for lin, layer in zip(linears, layers):
            lin.weight.copy_(torch.tensor(layer["weight"], dtype=torch.float32))
            lin.bias.copy_(torch.tensor(layer["bias"], dtype=torch.float32))
