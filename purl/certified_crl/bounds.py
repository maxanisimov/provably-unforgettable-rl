"""Interval bounds of a ReLU MLP's outputs over a box of parameters.

``gap_bounds`` bounds every pairwise logit gap f_a - f_b over the box, ``greedy_allowed`` turns them into the set of
actions that can be greedy somewhere in the box, and ``probability_bounds`` bounds the softmax probabilities at a
temperature."""

from __future__ import annotations

import torch
from .networks import _layers, _zero_unused_inputs


def gap_bounds(lower: list[torch.Tensor], upper: list[torch.Tensor], x: torch.Tensor):
    """Bounds D_l, D_u [N, A, A] on f_i(x) - f_j(x) over the box, for a ReLU MLP and point inputs x [N, d].

    The first layer multiplies point inputs by interval weights exactly. After a ReLU the activations are non-negative,
    so h * w over h in [h_l, h_u] and w in [w_l, w_u] is bounded exactly by splitting w by sign. The last layer is bounded
    through pairwise logit differences, whose weights f_i - f_j range exactly over [W_l[i] - W_u[j], W_u[i] - W_l[j]].
    """
    layers_l, layers_u = _layers(lower), _layers(upper)
    (W_l, b_l), (W_u, b_u) = layers_l[0], layers_u[0]
    W_l, W_u = _zero_unused_inputs(W_l, x), _zero_unused_inputs(W_u, x)
    xp, xn = x.clamp(min=0), x.clamp(max=0)
    h_l = xp @ W_l.T + xn @ W_u.T + b_l
    h_u = xp @ W_u.T + xn @ W_l.T + b_u
    for (W_l, b_l), (W_u, b_u) in zip(layers_l[1:-1], layers_u[1:-1]):
        h_l, h_u = h_l.clamp(min=0), h_u.clamp(min=0)
        h_l, h_u = (h_l @ W_l.clamp(min=0).T + h_u @ W_l.clamp(max=0).T + b_l,
                    h_u @ W_u.clamp(min=0).T + h_l @ W_u.clamp(max=0).T + b_u)
    h_l, h_u = h_l.clamp(min=0), h_u.clamp(min=0)
    (W_l, b_l), (W_u, b_u) = layers_l[-1], layers_u[-1]
    n_actions = W_l.shape[0]
    Dw_l = (W_l[:, None] - W_u[None]).reshape(n_actions * n_actions, -1)  # row (i, j): weight of f_i - f_j
    Dw_u = (W_u[:, None] - W_l[None]).reshape(n_actions * n_actions, -1)
    D_l = h_l @ Dw_l.clamp(min=0).T + h_u @ Dw_l.clamp(max=0).T + (b_l[:, None] - b_u[None]).reshape(-1)
    D_u = h_u @ Dw_u.clamp(min=0).T + h_l @ Dw_u.clamp(max=0).T + (b_u[:, None] - b_l[None]).reshape(-1)
    eye = torch.eye(n_actions, dtype=torch.bool)
    return (D_l.reshape(-1, n_actions, n_actions).masked_fill(eye, 0.0),
            D_u.reshape(-1, n_actions, n_actions).masked_fill(eye, 0.0))

def greedy_allowed(lower, upper, x, pad: float = 1e-10) -> torch.Tensor:
    """[N, A]: actions that can be the greedy action for some theta in the box, in exact arithmetic."""
    D_l, _ = gap_bounds(lower, upper, x)
    D_l = D_l - pad * (1 + D_l.abs())  # outward padding against float64 rounding
    beats = (D_l > 0) & ~torch.eye(D_l.shape[-1], dtype=torch.bool)  # f_i > f_j on the whole box
    return ~beats.any(1)

def probability_bounds(lower, upper, x, temperature: float, pad: float = 1e-10):
    """[N, A] bounds on softmax(f / temperature) over the box, from the pairwise logit-gap bounds.

    pi(a) = 1 / sum_b exp((f_b - f_a) / temperature) decreases in every gap f_b - f_a, so the upper gap bounds give the
    lower probability bound and vice versa. The simplex tightening is sound and leaves the polytope unchanged.
    """
    D_l, D_u = gap_bounds(lower, upper, x)
    eye = torch.eye(D_l.shape[-1], dtype=torch.bool)
    D_l = (D_l - pad * (1 + D_l.abs())).masked_fill(eye, 0.0)
    D_u = (D_u + pad * (1 + D_u.abs())).masked_fill(eye, 0.0)
    lo = torch.exp(-torch.logsumexp(D_u / temperature, dim=1))  # row b of D[s, b, a] is f_b - f_a
    hi = torch.exp(-torch.logsumexp(D_l / temperature, dim=1))
    lo_t = torch.maximum(lo, 1 - (hi.sum(-1, keepdim=True) - hi))
    hi_t = torch.minimum(hi, 1 - (lo.sum(-1, keepdim=True) - lo))
    return lo_t.clamp(0, 1), torch.maximum(hi_t, lo_t).clamp(0, 1)
