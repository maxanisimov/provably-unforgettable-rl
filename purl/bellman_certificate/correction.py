"""State-dependent (piecewise-constant) Bellman residual correction.

Section 5 corrects a certificate with a *uniform* residual: B - eta/(1-gamma). Here the
correction is constant on each region S_i of the partition, c_i, and must satisfy

    c_i >= -m_i + gamma * max_{pl_i <= p <= pu_i, sum p = 1} sum_a p_a C_{i,a},      (*)

where m_i is the sound margin lower bound of B on S_i and C_{i,a} upper-bounds (1 - d) c_j
over every region S_j that a successor f(s, a), s in S_i, can lie in (0 if the successor can
terminate). The regions are found from the sound successor boxes and the refinement tree.

If (*) holds, then B~ = B - c satisfies B~(s) <= sum_a pi(a|s) [r + gamma (1-d) B~(f(s,a))] for
every nonterminal s, so V^pi >= B~ (same argument as for the uniform correction).

The right-hand side F(c) of (*) is monotone and a gamma-contraction. The uniform correction
c = eta/(1-gamma) is feasible, and every iterate of c <- min(c, F(c)) (with F evaluated with
upward rounding) stays feasible, so the iteration can be stopped at any time. It converges to
the least feasible c, which is pointwise <= eta/(1-gamma). Large local residuals therefore
lower the bound only where the (over-approximated) dynamics can reach them.
"""

from __future__ import annotations

import time

import numpy as np

from . import interval as iv
from . import lp
from . import mountain_car as mc
from .cert_task import DEFAULT_TASK, CertTask
from .networks import MLP, ibp
from .verify import TRIVIAL_BOUND, PartitionState

WIDE_CELLS = 24  # successor boxes meeting more base cells use the rectangle max of c
QUERY_ROWS = 200_000  # rows per tree query (bounds the candidate list)


def _cell_of_leaf(st: PartitionState):
    """Base-grid cell of every region (regions are nested in the base cells of their roots)."""
    tree = st.tree
    cx = (st.boxes[:, 0] + st.boxes[:, 1]) * 0.5
    cv = (st.boxes[:, 2] + st.boxes[:, 3]) * 0.5
    ix = np.clip(np.floor((cx - mc.MIN_POS) / tree.bx).astype(np.int64), 0, tree.nx - 1)
    jv = np.clip(np.floor((cv + mc.MAX_SPEED) / tree.bv).astype(np.int64), 0, tree.nv - 1)
    return ix * tree.nv + jv


def _rect_tables(graph, c):
    """Per-base-cell max of c and, per grid column, a sparse table over the velocity axis."""
    nx, nv = graph["grid"]
    order, ptr = graph["cell_order"], graph["cell_ptr"]
    vals = np.append(c[order], -np.inf)
    red = np.maximum.reduceat(vals, np.minimum(ptr[:-1], vals.size - 1))
    cell = np.where(ptr[1:] > ptr[:-1], red, -np.inf).reshape(nx, nv)
    levels = [cell]
    k = 1
    while 2 * k <= nv:
        prev = levels[-1]
        nxt = prev.copy()
        nxt[:, : nv - k] = np.maximum(prev[:, : nv - k], prev[:, k:])
        levels.append(nxt)
        k *= 2
    return np.stack(levels)  # (levels, nx, nv)


def _rect_max(table, i0, i1, j0, j1):
    """max over cells [i0, i1] x [j0, j1] (vectorised over rectangles)."""
    length = j1 - j0 + 1
    lev = np.floor(np.log2(length)).astype(np.int64)
    lev = np.where((1 << (lev + 1)) <= length, lev + 1, lev)
    lev = np.where((1 << lev) > length, lev - 1, lev)
    j2 = j1 - (1 << lev) + 1
    out = np.full(i0.size, -np.inf)
    for t in range(int((i1 - i0).max()) + 1 if i0.size else 0):
        col = i0 + t
        ok = col <= i1
        colc = np.minimum(col, i1)
        m = np.maximum(table[lev, colc, j0], table[lev, colc, j2])
        out = np.where(ok, np.maximum(out, m), out)
    return out


def build_graph(st: PartitionState, task: CertTask = DEFAULT_TASK):
    """For each action, CSR lists of successor regions; plus termination/reset flags.

    If the reset state (-1.2, 0) is a goal state of the task, a possible reset counts as a
    possible termination. A successor box that meets more than WIDE_CELLS cells of the base
    grid (e.g. a poorly observed action under learned dynamics) is not enumerated: its row is
    flagged ``wide`` and C takes the maximum of c over the rectangle of base cells the box
    meets (sound: it contains every region the box intersects; slightly coarser)."""
    assert st.tree is not None and st.node is not None, "partition needs a refinement tree"
    tree = st.tree
    tree.index_leaves(st.node)
    n = st.n
    xl, xh, vl, vh = st.boxes.T
    reset_box = np.array([[mc.MIN_POS, mc.MIN_POS, 0.0, 0.0]])
    if task.reset_terminal:
        reset_leaves = np.zeros(0, np.int64)
    else:
        _, reset_leaves = tree.query(reset_box)
    graph = dict(indptr=[], indices=[], term=np.zeros((n, mc.N_ACTIONS), bool),
                 reset=np.zeros((n, mc.N_ACTIONS), bool), reset_leaves=reset_leaves,
                 wide=np.zeros((n, mc.N_ACTIONS), bool))
    for a in range(mc.N_ACTIONS):
        sb = task.successor_bounds(xl, xh, vl, vh, a)
        nxl, nxh, nvl, nvh, empty = task.nonterminal_part(*sb.x2, *sb.v2)
        use = sb.box_valid & ~sb.term_certain & ~empty
        q_all = np.stack([nxl, nxh, nvl, nvh], 1)
        wide = use & (tree.n_base_cells(q_all) > WIDE_CELLS)
        graph["wide"][:, a] = wide
        wr = np.flatnonzero(wide)
        i0, i1, j0, j1 = tree._base_range(q_all[wr])
        graph.setdefault("wide_rect", []).append((wr, i0, i1, j0, j1))
        rows = np.flatnonzero(use & ~wide)
        qis, leaves = [], []
        for r0 in range(0, rows.size, QUERY_ROWS):
            r = rows[r0:r0 + QUERY_ROWS]
            qi, leaf = tree.query(q_all[r])
            qis.append(r[qi])
            leaves.append(leaf)
        src = np.concatenate(qis) if qis else np.zeros(0, np.int64)
        leaf = np.concatenate(leaves) if leaves else np.zeros(0, np.int64)
        order = np.argsort(src, kind="stable")
        src, leaf = src[order], leaf[order]
        indptr = np.searchsorted(src, np.arange(n + 1))
        graph["indptr"].append(indptr)
        graph["indices"].append(leaf)
        if task.reset_terminal:
            graph["term"][:, a] = sb.term_possible | sb.reset_possible
        else:
            graph["term"][:, a] = sb.term_possible
            graph["reset"][:, a] = sb.reset_possible
        assert np.all((np.diff(indptr) > 0) | ~use | wide), "successor box intersects no region"
    if graph["wide"].any():
        cell = _cell_of_leaf(st)
        order = np.argsort(cell, kind="stable")
        graph["cell_order"] = order
        graph["cell_ptr"] = np.searchsorted(cell[order], np.arange(tree.nx * tree.nv + 1))
        graph["grid"] = (tree.nx, tree.nv)
    return graph


ROW_CHUNK = 262144  # keeps temporaries below glibc's mmap threshold (heap reuse, no page faults)
_THREADS = None  # ThreadPoolExecutor for apply_F (row chunks are independent; numpy drops the GIL)


def set_threads(n: int):
    """Evaluate F with n threads (results are identical to the serial computation)."""
    global _THREADS
    from concurrent.futures import ThreadPoolExecutor

    if _THREADS is not None:
        _THREADS.shutdown()
        _THREADS = None
    if n > 1:
        _THREADS = ThreadPoolExecutor(n)


def _continuation_max(graph, c, r0: int = 0, r1: int | None = None, rect=None):
    """C[i, a] for rows r0..r1: max of c over the successor regions (0 if terminating).
    `rect`: the tables of ``_rect_tables`` (needed if the graph has wide rows)."""
    r1 = c.shape[0] if r1 is None else r1
    m = r1 - r0
    C = np.full((m, mc.N_ACTIONS), -np.inf)
    c_reset = float(np.max(c[graph["reset_leaves"]])) if graph["reset_leaves"].size else 0.0
    for a in range(mc.N_ACTIONS):
        indptr, idx = graph["indptr"][a], graph["indices"][a]
        lo, hi = indptr[r0], indptr[r1]
        local = indptr[r0:r1 + 1] - lo
        has = np.diff(local) > 0
        if hi > lo:
            vals = np.append(c[idx[lo:hi]], -np.inf)  # sentinel keeps every segment in range
            red = np.maximum.reduceat(vals, local[:-1])
            C[has, a] = red[has]
        term = graph["term"][r0:r1, a]
        reset = graph["reset"][r0:r1, a]
        C[term, a] = np.maximum(C[term, a], 0.0)
        C[reset, a] = np.maximum(C[reset, a], c_reset)
        if "wide_rect" in graph:
            wr, i0, i1, j0, j1 = graph["wide_rect"][a]
            k0, k1 = np.searchsorted(wr, [r0, r1])
            if k1 > k0:
                if rect is None:
                    rect = _rect_tables(graph, c)
                rows = wr[k0:k1] - r0
                C[rows, a] = np.maximum(C[rows, a],
                                        _rect_max(rect, i0[k0:k1], i1[k0:k1], j0[k0:k1], j1[k0:k1]))
    C[~np.isfinite(C)] = 0.0  # no successor at all cannot occur; any value is sound then
    return C


def apply_F(st: PartitionState, graph, c, m_lo=None, pl=None, pu=None):
    """Rigorous upper bound on the right-hand side F(c) of (*), computed in row chunks."""
    m_lo = st.m_lo if m_lo is None else m_lo
    pl = st.pl if pl is None else pl
    pu = st.pu if pu is None else pu
    out = np.empty_like(c)
    rect = _rect_tables(graph, c) if "cell_order" in graph else None

    def chunk(r0):
        r1 = min(r0 + ROW_CHUNK, c.shape[0])
        C = _continuation_max(graph, c, r0, r1, rect)
        rhs = lp.certified_max(pl[r0:r1], pu[r0:r1], C)
        out[r0:r1] = iv.up(-m_lo[r0:r1] + iv.up(mc.GAMMA * rhs))

    starts = range(0, c.shape[0], ROW_CHUNK)
    if _THREADS is None:
        for r0 in starts:
            chunk(r0)
    else:
        list(_THREADS.map(chunk, starts))
    return out


def feasible_start(st: PartitionState, graph, c_guess, **kw):
    """Shift c_guess up by r/(1-gamma), r = max(F(c) - c)+, which makes it feasible:
    F(c + k) <= F(c) + gamma k for k >= 0, so c + k >= F(c + k) once k (1-gamma) >= r."""
    r = float(np.max(apply_F(st, graph, c_guess, **kw) - c_guess))
    k = float(iv.up(iv.up(max(r, 0.0)) / (1.0 - mc.GAMMA)))
    return iv.up(c_guess + k)


def solve_correction(st: PartitionState, graph, max_iter: int = 3000, tol: float = 1e-4,
                     time_budget: float = np.inf, verbose: bool = False, c0=None,
                     m_lo=None, pl=None, pu=None):
    """Iterate c <- min(c, F(c)) from a feasible start; every iterate is feasible.

    c0: optional warm start (made feasible with `feasible_start`); default is the uniform
    correction eta/(1-gamma). m_lo, pl, pu override the partition's values (used for
    parameter orthotopes with the same partition and graph).
    """
    kw = dict(m_lo=m_lo, pl=pl, pu=pu)
    m_eff = st.m_lo if m_lo is None else m_lo
    if c0 is None:
        eta = float(max(0.0, -np.min(m_eff)))
        c = np.full(st.n, float(iv.up(iv.up(eta) / (1.0 - mc.GAMMA))))  # feasible start
    else:
        c = feasible_start(st, graph, np.asarray(c0, dtype=np.float64), **kw)
    t0 = time.time()
    it = 0
    delta = np.inf
    for it in range(1, max_iter + 1):
        new = apply_F(st, graph, c, **kw)
        nxt = np.minimum(c, new)
        delta = float(np.max(c - nxt))
        c = nxt
        if verbose and it % 50 == 0:
            print(f"    correction iter {it}: max decrease {delta:.3g}", flush=True)
        if delta < tol or time.time() - t0 > time_budget:
            break
    eta = float(max(0.0, -np.min(m_eff)))
    return c, dict(iterations=it, time_s=time.time() - t0, last_decrease=delta,
                   uniform_shift=float(eta / (1 - mc.GAMMA)))


def corrected_initial_bound(cert: MLP, st: PartitionState, c: np.ndarray,
                            n_bins: int | None = None, task: CertTask = DEFAULT_TASK):
    """Sound lower bounds on E_mu[V] and min V over initial states from max(B - c, -100).

    Start segments that meet the goal get the trivial bound (they need not be covered by
    the partition). For an ``EmpiricalStart`` the expectation is the worst case over the
    confidence band of the start distribution."""
    if task.legacy and n_bins is None:
        n_bins = 4096
    edges = task.start.bin_edges(n_bins)
    n_bins = edges.size - 1
    lo = np.stack([edges[:-1], np.zeros(n_bins)], 1)
    hi = np.stack([edges[1:], np.zeros(n_bins)], 1)
    b_lo = ibp(cert, lo, hi)[0][:, 0]
    st.tree.index_leaves(st.node)
    qi, leaf = st.tree.query(np.stack([edges[:-1], edges[1:], np.zeros(n_bins),
                                       np.zeros(n_bins)], 1))
    cmax = np.full(n_bins, -np.inf)
    np.maximum.at(cmax, qi, c[leaf])
    if task.legacy:
        assert np.all(np.isfinite(cmax))
        vals = np.maximum(iv.down(b_lo - cmax), TRIVIAL_BOUND)
        width = iv.up(mc.INIT_POS_HIGH - mc.INIT_POS_LOW)
        p_lo = iv.down(iv.down(edges[1:] - edges[:-1]) / width)
        base = float(vals.min())
        s = 0.0
        for p, val in zip(p_lo, vals):
            s = float(iv.down(s + iv.down(p * iv.down(val - base))))
        return dict(expected=float(iv.down(base + s)), worst=base,
                    c_initial_mean=float(cmax.mean()), c_initial_max=float(cmax.max()))
    goal = task.is_terminal_segment(edges[:-1], edges[1:])
    assert np.all(np.isfinite(cmax) | goal), "start segment outside the partition"
    with np.errstate(invalid="ignore"):
        vals = np.maximum(iv.down(b_lo - cmax), TRIVIAL_BOUND)
    vals = np.where(goal, TRIVIAL_BOUND, vals)
    res = task.start.expectation_lower(edges, vals)
    cm = cmax[~goal]
    return dict(res, c_initial_mean=float(cm.mean()), c_initial_max=float(cm.max()))
