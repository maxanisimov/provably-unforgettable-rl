"""Linear/ReLU MLP actors as parameter lists: forward pass, free parameters and float32 deployment.

The certificates bound the network over a box of parameters ``theta`` = [W0, b0, W1, b1, ...] (float64, in
``nn.Sequential(Linear, ReLU, ..., Linear).parameters()`` order). These helpers evaluate such a parameter list, find
the first-layer weights that never matter (inputs that are 0 in every row), round a box inwards to float32 and check
that a deployed float32 actor's greedy actions stay inside the certified action sets."""

from __future__ import annotations

import math

import torch


def check_actor(actor: torch.nn.Sequential) -> None:
    layers = list(actor)
    ok = len(layers) % 2 == 1 and all(isinstance(m, torch.nn.Linear) for m in layers[::2])
    ok = ok and all(isinstance(m, torch.nn.ReLU) for m in layers[1::2])
    if not ok:
        raise ValueError("certified_crl supports Linear/ReLU MLP actors only (activation=relu).")

def _zero_unused_inputs(W: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # A weight on an input that is exactly 0 in every state contributes exactly 0, even if its bounds are infinite.
    return torch.where((x == 0).all(0)[None, :], 0.0, W)

def _layers(params: list[torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(params[i], params[i + 1]) for i in range(0, len(params), 2)]

def forward(params: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """Logits of the ReLU MLP with the given parameters (actor.parameters() order)."""
    layers = _layers(params)
    h = x
    for W, b in layers[:-1]:
        h = (h @ W.T + b).clamp(min=0)
    W, b = layers[-1]
    return h @ W.T + b

def float32_logit_error(params: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """[N, A]: sound first-order bound on |float32 logits - exact logits| at one parameter point (dot-product bound)."""
    u = 2.0 ** -24
    h, err = x.abs(), torch.zeros_like(x)
    for W, b in _layers([p.abs() for p in params]):
        gamma = (W.shape[1] + 1) * u / (1 - (W.shape[1] + 1) * u)
        out = h @ W.T + b
        err = err @ W.T + (gamma + u) * out
        h = out
    return err

def free_parameters(theta, x):
    """First-layer weights of inputs that are 0 in every source state (the task id): they cannot affect the source."""
    free = [torch.zeros_like(p, dtype=torch.bool) for p in theta]
    free[0][:, (x == 0).all(0)] = True
    return free

def to_float32_box(lower, upper):
    """Round a float64 box inwards to float32, so every float32 parameter in it lies in the float64 box."""
    lower32, upper32 = [], []
    for l, u in zip(lower, upper):
        l32, u32 = l.float(), u.float()
        l32 = torch.where(l32.double() < l, torch.nextafter(l32, torch.full_like(l32, math.inf)), l32)
        u32 = torch.where(u32.double() > u, torch.nextafter(u32, torch.full_like(u32, -math.inf)), u32)
        lower32.append(l32)
        upper32.append(u32)
    return lower32, upper32

def float32_deployment_check(actor, allowed, x) -> dict:
    """Check that the float32 greedy action of `actor` is certified in every source cell.

    Every action within the float32 rounding error of the best exact logit could be chosen by the float32 network; all
    such actions must be in the certified action sets.
    """
    params = [p.detach().double() for p in actor.parameters()]
    logits = forward(params, x)
    err = float32_logit_error(params, x)
    best = logits.argmax(-1, keepdim=True)
    candidates = logits >= logits.gather(-1, best) - (err + err.gather(-1, best))
    with torch.no_grad():
        greedy32 = actor(x.float()).argmax(-1)
    return {
        "candidates_certified": bool((~candidates | allowed).all()),
        "float32_greedy_certified": bool(allowed[torch.arange(len(x)), greedy32].all()),
        "max_float32_logit_error_bound": float(err.max()),
    }
