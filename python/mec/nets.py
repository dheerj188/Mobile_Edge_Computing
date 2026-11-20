"""Flux-compatible network builders.

Flux's Dense uses Glorot-uniform weights and zero biases; PyTorch's nn.Linear
defaults differ, so we re-initialise to match the Julia code.
"""
import torch
from torch import nn


def dense(n_in, n_out):
    layer = nn.Linear(n_in, n_out)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(n_in, n_hidden, n_out, out_act):
    """Chain(Dense(n_in => n_hidden, tanh), Dense(n_hidden => n_out, out_act))."""
    return nn.Sequential(dense(n_in, n_hidden), nn.Tanh(), dense(n_hidden, n_out), out_act)


def soft_update(target, source, tau):
    """Polyak averaging: θ′ ← τθ + (1-τ)θ′."""
    with torch.no_grad():
        for p_t, p in zip(target.parameters(), source.parameters()):
            p_t.mul_(1 - tau).add_(tau * p)


def hard_update(target, source):
    target.load_state_dict(source.state_dict())
