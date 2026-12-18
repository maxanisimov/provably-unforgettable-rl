"""State-space partitioning and verification of the Bellman inequality.

Outcomes per region S_i, for a residual target eta:

* verified      m_i >= -eta: sound proof that m(s) >= -eta for every s in S_i;
* violated      a rigorous point upper bound shows m(c) < -eta at a state c in S_i, so the
                inequality with this eta is genuinely false (refining cannot help);
* inconclusive  neither (refinement budget or depth exhausted).

Whatever the outcome, eta_cert = max(0, -min_i m_i) is always a *certified* residual: the
bounds are sound on every region, so m(s) >= -eta_cert for every nonterminal state. The
largest point violation found is a proven *lower* bound on the true residual sup_s(-m(s)).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import bellman
from . import interval as iv
from . import mountain_car as mc
from .cert_task import DEFAULT_TASK, CertTask
from .cert_task import TRIVIAL_BOUND as TRIVIAL_BOUND  # re-export
from .networks import MLP, ParamBox, ibp, policy_prob_bounds


def uniform_boxes(nx: int, nv: int, task: CertTask = DEFAULT_TASK) -> np.ndarray:
    """Uniform nx x nv grid over the state box, restricted to the nonterminal set."""
    xe = np.linspace(mc.MIN_POS, mc.MAX_POS, nx + 1)
    ve = np.linspace(-mc.MAX_SPEED, mc.MAX_SPEED, nv + 1)
    X0, V0 = np.meshgrid(xe[:-1], ve[:-1], indexing="ij")
    X1, V1 = np.meshgrid(xe[1:], ve[1:], indexing="ij")
    boxes = np.stack([X0.ravel(), X1.ravel(), V0.ravel(), V1.ravel()], axis=1)
    return restrict_nonterminal(boxes, task=task)


def restrict_nonterminal(boxes: np.ndarray, return_index: bool = False,
                         task: CertTask = DEFAULT_TASK):
    """Split boxes that straddle v = 0 to the right of the goal, then clip to the
    nonterminal set {not (x >= 0.5 and v >= 0)} (closed superset) and drop empty boxes.

    With return_index, also returns the index of the input box each output came from.
    Other tasks split at their goal box's velocity edges (``cert_task.GoalBox.restrict``).
    """
    return task.restrict_nonterminal(boxes, return_index)


def split_boxes(boxes: np.ndarray, mode: str = "longest", task: CertTask = DEFAULT_TASK):
    """Bisect each box. 'longest' halves the longest side in normalised units;
    'both' splits into four. Returns (children, parent_index)."""
    xl, xh, vl, vh = boxes.T
    xm = np.clip((xl + xh) * 0.5, xl, xh)
    vm = np.clip((vl + vh) * 0.5, vl, vh)
    n = boxes.shape[0]
    if mode == "both":
        children = np.concatenate([
            np.stack([xl, xm, vl, vm], 1), np.stack([xm, xh, vl, vm], 1),
            np.stack([xl, xm, vm, vh], 1), np.stack([xm, xh, vm, vh], 1)])
        parent = np.tile(np.arange(n), 4)
    else:
        wx = (xh - xl) / mc.HALF_WIDTH[0]
        wv = (vh - vl) / mc.HALF_WIDTH[1]
        sx = (wx >= wv)[:, None]
        a = np.where(sx, np.stack([xl, xm, vl, vh], 1), np.stack([xl, xh, vl, vm], 1))
        b = np.where(sx, np.stack([xm, xh, vl, vh], 1), np.stack([xl, xh, vm, vh], 1))
        children = np.concatenate([a, b])
        parent = np.tile(np.arange(n), 2)
    children, src = restrict_nonterminal(children, return_index=True, task=task)
    return children, parent[src]


class Tree:
    """Refinement history of a partition, used to find the leaves intersecting a box.

    Roots are the initial regions (indexed through the base grid they came from); a split
    leaf becomes an internal node whose children occupy a contiguous range of node ids.
    """

    def __init__(self, roots: np.ndarray, base_grid=(20, 20)):
        self.box = roots.copy()
        self.first_child = np.full(roots.shape[0], -1, np.int64)
        self.n_children = np.zeros(roots.shape[0], np.int64)
        self.leaf_of_node = np.arange(roots.shape[0])  # refreshed by `index_leaves`
        self.nx, self.nv = base_grid
        bx = (mc.MAX_POS - mc.MIN_POS) / self.nx
        bv = 2 * mc.MAX_SPEED / self.nv
        ix = np.clip(np.floor((roots[:, 0] - mc.MIN_POS) / bx + 1e-9).astype(int), 0, self.nx - 1)
        iv_ = np.clip(np.floor((roots[:, 2] + mc.MAX_SPEED) / bv + 1e-9).astype(int), 0, self.nv - 1)
        # every root must lie inside the base cell it is indexed by (true for uniform grids,
        # including the clipped goal-row boxes); otherwise queries could miss it
        tol = 1e-6
        assert np.all(roots[:, 1] <= mc.MIN_POS + (ix + 1 + tol) * bx), "root spans base cells"
        assert np.all(roots[:, 3] <= -mc.MAX_SPEED + (iv_ + 1 + tol) * bv), "root spans base cells"
        cell = ix * self.nv + iv_
        order = np.argsort(cell, kind="stable")
        self.base_roots = order
        self.base_ptr = np.searchsorted(cell[order], np.arange(self.nx * self.nv + 1))
        self.bx, self.bv = bx, bv

    @property
    def n_nodes(self):
        return self.box.shape[0]

    def add_children(self, parent_nodes: np.ndarray, children: np.ndarray, parent: np.ndarray):
        """children[k] is a child of parent_nodes[parent[k]]. Returns the new node ids in the
        order of `children`."""
        order = np.argsort(parent, kind="stable")
        start = self.n_nodes
        ids = np.empty(children.shape[0], np.int64)
        ids[order] = start + np.arange(children.shape[0])
        counts = np.bincount(parent, minlength=parent_nodes.shape[0])
        firsts = start + np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.first_child[parent_nodes] = firsts
        self.n_children[parent_nodes] = counts
        self.box = np.concatenate([self.box, children[order]])
        self.first_child = np.concatenate([self.first_child, np.full(children.shape[0], -1)])
        self.n_children = np.concatenate([self.n_children, np.zeros(children.shape[0], np.int64)])
        return ids

    def index_leaves(self, leaf_nodes: np.ndarray):
        self.leaf_of_node = np.full(self.n_nodes, -1, np.int64)
        self.leaf_of_node[leaf_nodes] = np.arange(leaf_nodes.shape[0])

    def _base_range(self, q, eps: float = 1e-6):
        i0 = np.clip(np.floor((q[:, 0] - mc.MIN_POS) / self.bx - eps).astype(int), 0, self.nx - 1)
        i1 = np.clip(np.floor((q[:, 1] - mc.MIN_POS) / self.bx + eps).astype(int), 0, self.nx - 1)
        j0 = np.clip(np.floor((q[:, 2] + mc.MAX_SPEED) / self.bv - eps).astype(int), 0, self.nv - 1)
        j1 = np.clip(np.floor((q[:, 3] + mc.MAX_SPEED) / self.bv + eps).astype(int), 0, self.nv - 1)
        return i0, i1, j0, j1

    def n_base_cells(self, qboxes: np.ndarray) -> np.ndarray:
        """Number of base-grid cells a query box is matched against."""
        i0, i1, j0, j1 = self._base_range(qboxes)
        return (i1 - i0 + 1) * (j1 - j0 + 1)

    def query(self, qboxes: np.ndarray):
        """All (query, leaf) pairs whose closed boxes intersect."""
        q = qboxes
        # Base cells whose closed extent can meet the query. Computed cell coordinates are
        # accurate to ~1e-12 cells, so a 1e-6 tolerance covers boundary cases; the exact
        # intersection test below removes the extra candidates.
        eps = 1e-6
        i0 = np.clip(np.floor((q[:, 0] - mc.MIN_POS) / self.bx - eps).astype(int), 0, self.nx - 1)
        i1 = np.clip(np.floor((q[:, 1] - mc.MIN_POS) / self.bx + eps).astype(int), 0, self.nx - 1)
        j0 = np.clip(np.floor((q[:, 2] + mc.MAX_SPEED) / self.bv - eps).astype(int), 0, self.nv - 1)
        j1 = np.clip(np.floor((q[:, 3] + mc.MAX_SPEED) / self.bv + eps).astype(int), 0, self.nv - 1)
        ni, nj = i1 - i0 + 1, j1 - j0 + 1
        cnt = ni * nj
        qi = np.repeat(np.arange(q.shape[0]), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ci = i0[qi] + off // nj[qi]
        cj = j0[qi] + off % nj[qi]
        cell = ci * self.nv + cj
        rc = self.base_ptr[cell + 1] - self.base_ptr[cell]
        fq = np.repeat(qi, rc)
        roff = np.arange(rc.sum()) - np.repeat(np.cumsum(rc) - rc, rc)
        fn = self.base_roots[np.repeat(self.base_ptr[cell], rc) + roff]
        out_q, out_l = [], []
        while fq.size:
            b = self.box[fn]
            qb = q[fq]
            hit = (b[:, 0] <= qb[:, 1]) & (qb[:, 0] <= b[:, 1]) & (b[:, 2] <= qb[:, 3]) & (qb[:, 2] <= b[:, 3])
            fq, fn = fq[hit], fn[hit]
            leaf = self.n_children[fn] == 0
            out_q.append(fq[leaf])
            out_l.append(self.leaf_of_node[fn[leaf]])
            fq, fn = fq[~leaf], fn[~leaf]
            nc = self.n_children[fn]
            fq = np.repeat(fq, nc)
            coff = np.arange(nc.sum()) - np.repeat(np.cumsum(nc) - nc, nc)
            fn = np.repeat(self.first_child[fn], nc) + coff
        oq = np.concatenate(out_q) if out_q else np.zeros(0, np.int64)
        ol = np.concatenate(out_l) if out_l else np.zeros(0, np.int64)
        assert np.all(ol >= 0), "leaf index not refreshed"
        return oq, ol


_POOL = None


def set_workers(n: int):
    """Use a pool of `n` spawned worker processes for region evaluation (n <= 1: serial)."""
    global _POOL
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    if _POOL is not None:
        _POOL.shutdown()
        _POOL = None
    if n > 1:
        _POOL = ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"),
                                    initializer=_worker_init)


def _worker_init():
    import os

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"


def _evaluate_chunk(ver: "Verifier", boxes):
    eb = ver.env(boxes)
    pl, pu = ver.probs(boxes)
    return eb, pl, pu, ver.margin(eb, pl, pu)


def _probs_chunk(ver: "Verifier", boxes, pbox):
    return ver.probs(boxes, pbox)


def probs_parallel(ver: "Verifier", boxes, pbox=None):
    """Policy probability bounds over regions (optionally for a parameter box), in parallel."""
    if _POOL is not None and boxes.shape[0] > 20000:
        n_chunks = max(1, min(_POOL._max_workers * 4, boxes.shape[0] // 10000))
        parts = list(_POOL.map(_probs_chunk, [ver] * n_chunks, np.array_split(boxes, n_chunks),
                               [pbox] * n_chunks))
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    return ver.probs(boxes, pbox)


@dataclass
class Verifier:
    cert: MLP
    policy: MLP
    pbox: ParamBox | None = None
    float32: bool = True  # cover the float32 policy forward pass
    mean_value: bool = True
    task: CertTask = DEFAULT_TASK

    def env(self, boxes):
        return bellman.env_bounds(self.cert, boxes, mean_value=self.mean_value, task=self.task)

    def probs(self, boxes, pbox=None):
        lo = boxes[:, [0, 2]]
        hi = boxes[:, [1, 3]]
        return policy_prob_bounds(self.policy, lo, hi, pbox=pbox if pbox is not None
                                  else self.pbox, float32=self.float32)

    def margin(self, eb, pl, pu):
        return bellman.margin_lower(eb, pl, pu, use_mean_value=self.mean_value)

    def point_violation(self, points):
        """Rigorous upper bound of m at points (for the policy *centre* parameters)."""
        return bellman.margin_upper_point(self.cert, self.policy, points, float32=self.float32,
                                          task=self.task)


@dataclass
class PartitionState:
    boxes: np.ndarray
    depth: np.ndarray
    env: bellman.EnvBounds
    pl: np.ndarray
    pu: np.ndarray
    m_lo: np.ndarray
    violated: np.ndarray
    eta_lower: float = 0.0  # proven lower bound on the true residual
    history: list = field(default_factory=list)
    node: np.ndarray | None = None  # tree node id of each region
    tree: Tree | None = None

    @property
    def n(self):
        return self.boxes.shape[0]

    def eta_cert(self) -> float:
        return float(max(0.0, -np.min(self.m_lo))) if self.n else 0.0

    def keep(self, mask):
        return PartitionState(self.boxes[mask], self.depth[mask], self.env.take(mask),
                              self.pl[mask], self.pu[mask], self.m_lo[mask],
                              self.violated[mask], self.eta_lower, self.history,
                              None if self.node is None else self.node[mask], self.tree)


def evaluate(ver: Verifier, boxes, depth=None) -> PartitionState:
    if _POOL is not None and boxes.shape[0] > 20000:
        n_chunks = max(1, min(_POOL._max_workers * 4, boxes.shape[0] // 10000))
        parts = list(_POOL.map(_evaluate_chunk, [ver] * n_chunks,
                               np.array_split(boxes, n_chunks)))
        eb = bellman.EnvBounds.concat([p[0] for p in parts])
        pl = np.concatenate([p[1] for p in parts])
        pu = np.concatenate([p[2] for p in parts])
        m = np.concatenate([p[3] for p in parts])
    else:
        eb, pl, pu, m = _evaluate_chunk(ver, boxes)
    if depth is None:
        depth = np.zeros(boxes.shape[0], dtype=np.int32)
    return PartitionState(boxes, depth, eb, pl, pu, m, np.zeros(boxes.shape[0], bool))


def _append(st: PartitionState, other: PartitionState) -> PartitionState:
    return PartitionState(
        np.concatenate([st.boxes, other.boxes]),
        np.concatenate([st.depth, other.depth]),
        bellman.EnvBounds.concat([st.env, other.env]),
        np.concatenate([st.pl, other.pl]),
        np.concatenate([st.pu, other.pu]),
        np.concatenate([st.m_lo, other.m_lo]),
        np.concatenate([st.violated, other.violated]),
        st.eta_lower,
        st.history,
        None if st.node is None else np.concatenate([st.node, other.node]),
        st.tree,
    )


def refine(ver: Verifier, st: PartitionState, eta_target: float, max_boxes: int,
           max_depth: int = 40, split: str = "longest", check_violations: bool = True,
           time_budget: float = np.inf, verbose: bool = False) -> PartitionState:
    """Bisect regions with m_i < -eta_target until all pass or a budget is exhausted."""
    t0 = time.time()
    while True:
        bad = (st.m_lo < -eta_target) & ~st.violated & (st.depth < max_depth)
        idx = np.flatnonzero(bad)
        if idx.size == 0 or time.time() - t0 > time_budget:
            break
        if check_violations:
            c = np.stack([(st.boxes[idx, 0] + st.boxes[idx, 1]) * 0.5,
                          (st.boxes[idx, 2] + st.boxes[idx, 3]) * 0.5], axis=1)
            c[:, 0] = np.clip(c[:, 0], st.boxes[idx, 0], st.boxes[idx, 1])
            c[:, 1] = np.clip(c[:, 1], st.boxes[idx, 2], st.boxes[idx, 3])
            nonterm = ~ver.task.is_terminal(c[:, 0], c[:, 1])
            m_hi = np.full(idx.size, np.inf)
            if np.any(nonterm):
                m_hi[nonterm] = ver.point_violation(c[nonterm])
            st.eta_lower = max(st.eta_lower, float(np.max(-m_hi)))
            viol = m_hi < -eta_target
            st.violated[idx[viol]] = True
            idx = idx[~viol]
        if idx.size == 0:
            break
        room = max_boxes - st.n
        if room <= 0:
            break
        n_children = 4 if split == "both" else 2
        if idx.size * (n_children - 1) > room:
            order = np.argsort(st.m_lo[idx])
            idx = idx[order[: max(1, room // (n_children - 1))]]
        children, parent = split_boxes(st.boxes[idx], split, ver.task)
        cdepth = st.depth[idx][parent] + 1
        child_state = evaluate(ver, children, cdepth)
        if st.tree is not None:
            child_state.node = st.tree.add_children(st.node[idx], children, parent)
        keep = np.ones(st.n, bool)
        keep[idx] = False
        st = _append(st.keep(keep), child_state)
        if verbose:
            print(f"  refine: n={st.n:,} eta_cert={st.eta_cert():.4g} "
                  f"bad={int(np.sum(st.m_lo < -eta_target)):,} t={time.time() - t0:.1f}s",
                  flush=True)
    return st


def initial_value_bound(cert: MLP, eta: float, n_bins: int | None = None,
                        task: CertTask = DEFAULT_TASK) -> dict:
    """Sound lower bounds on E_{s0 ~ mu}[V(s0)] and min_{s0} V(s0) from the corrected
    certificate max(B - eta/(1-gamma), -1/(1-gamma)); for MountainCar-v0 mu = U[-0.6, -0.4] x {0}.

    Start segments that meet the goal get the trivial bound."""
    edges = task.start.bin_edges(n_bins)
    n = edges.size - 1
    lo = np.stack([edges[:-1], np.zeros(n)], 1)
    hi = np.stack([edges[1:], np.zeros(n)], 1)
    b_lo = ibp(cert, lo, hi)[0][:, 0]
    shift = iv.up(eta / (1.0 - mc.GAMMA))  # 1 - gamma is exact (Sterbenz)
    vals = np.maximum(iv.down(b_lo - shift), TRIVIAL_BOUND)
    if not task.legacy:
        vals = np.where(task.is_terminal_segment(edges[:-1], edges[1:]), TRIVIAL_BOUND, vals)
    res = task.start.expectation_lower(edges, vals)
    return dict(res, eta=eta, shift=float(shift), b_lo_mean=float(b_lo.mean()))


def certify_adaptive(ver: Verifier, initial: np.ndarray, eta_schedule, max_boxes: int,
                     split: str = "longest", max_depth: int = 40, verbose=True,
                     time_budget_per_level: float = np.inf, base_grid=(20, 20)):
    """Run refinement for a decreasing schedule of residual targets.

    Returns the final PartitionState; `history` records, after each level, the elapsed
    time, region count, certified residual and certified expected return.
    """
    t0 = time.time()
    st = evaluate(ver, initial)
    st.history = []
    st.tree = Tree(initial, base_grid)
    st.node = np.arange(initial.shape[0])

    def record(target):
        eta = st.eta_cert()
        bound = initial_value_bound(ver.cert, eta, task=ver.task)
        rec = dict(eta_target=target, time_s=time.time() - t0, n_regions=int(st.n),
                   eta_cert=eta, eta_proven_lower=st.eta_lower,
                   n_violated=int(st.violated.sum()),
                   certified_return=bound["expected"], certified_worst=bound["worst"],
                   max_depth=int(st.depth.max()))
        st.history.append(rec)
        if verbose:
            print(f"[eta_target={target}] n={st.n:,} eta_cert={eta:.5g} "
                  f"J>={bound['expected']:.3f} (worst {bound['worst']:.3f}) "
                  f"proven eta>={st.eta_lower:.4g} t={rec['time_s']:.1f}s", flush=True)
        return rec

    record(None)
    for target in eta_schedule:
        st = refine(ver, st, target, max_boxes, max_depth=max_depth, split=split,
                    time_budget=time_budget_per_level)
        record(target)
        if st.n >= max_boxes:
            break
    return st


def refine_slack(ver: Verifier, st: PartitionState, tol: float, max_boxes: int,
                 max_rounds: int = 50, split: str = "longest", verbose: bool = False):
    """Refine regions whose verification slack exceeds `tol`, largest slack first.

    Slack = m(centre) - m_i, where m(centre) is the (float) margin at the region centre;
    it measures how much of the bound is lost to over-approximation rather than to a
    genuine Bellman violation. This is the refinement objective when the state-dependent
    correction (correction.py) is used: it charges every region's verified margin.
    """
    t0 = time.time()
    for _ in range(max_rounds):
        c = np.stack([np.clip((st.boxes[:, 0] + st.boxes[:, 1]) * 0.5, st.boxes[:, 0], st.boxes[:, 1]),
                      np.clip((st.boxes[:, 2] + st.boxes[:, 3]) * 0.5, st.boxes[:, 2], st.boxes[:, 3])], 1)
        m_c = bellman.empirical_margin(ver.cert, ver.policy, c, task=ver.task)
        slack = m_c - st.m_lo
        idx = np.flatnonzero(slack > tol)
        room = max_boxes - st.n
        if idx.size == 0 or room <= 0:
            break
        if idx.size > room:
            idx = idx[np.argsort(-slack[idx])[:room]]
        children, parent = split_boxes(st.boxes[idx], split, ver.task)
        child_state = evaluate(ver, children, st.depth[idx][parent] + 1)
        if st.tree is not None:
            child_state.node = st.tree.add_children(st.node[idx], children, parent)
        keep = np.ones(st.n, bool)
        keep[idx] = False
        st = _append(st.keep(keep), child_state)
        if verbose:
            print(f"  refine_slack: n={st.n:,} split={idx.size:,} mean slack {slack.mean():.4f} "
                  f"t={time.time() - t0:.0f}s", flush=True)
    return st
