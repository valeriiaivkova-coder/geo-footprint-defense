#!/usr/bin/env python3
"""
osint_all_in_one.py -- the single experiment file for the article
"Development and study of a method for protecting a user's geolocation digital footprint against
cross-platform de-anonymization based on information theory and machine learning".

USAGE: paste the whole file into one Colab cell and run it (the default settings are already the
final ones: 10 seeds, ablation on all 10, Google Drive for saving/restoring progress;
Colab will ask for permission to access Drive). If the session breaks, paste and run the same
cell again: progress is restored from Drive. If all seeds are already computed, the code only
builds the tables and figures (a few minutes). The file itself
  1) downloads the Twitter-Foursquare dataset (git clone whd14/SIMP, fallback -- raw GitHub),
  2) runs the experiment according to CONFIG (default preset "final": 10 seeds),
  3) saves results/partial.pkl after every seed (a restart continues from where it stopped),
  4) prints the tables, saves results.pkl, results/figures/, results/run_info.json.
Quick check: CONFIG["preset"] = "smoke".

ONE RUN GIVES EVERYTHING FOR THE ARTICLE: the main experiment (NSGA-II, baselines, ablation), graph
baselines and EXPERIMENT H (held-out users + learned account ranker, Sec. 4.7);
tables A-I are collected in results/tables.md. Experiment H only: CONFIG["mode"] = "holdout_only".

THREAT MODEL
  The attacker sees: protected mobility profiles (check-in counts per
  cell) and the protected co-location graph between accounts of ONE platform.
  The attacker does NOT see cross-platform anchor edges. The attacker knows a part of the true
  pairs (seed anchors, typically 30%) and may train on them; evaluation
  is ONLY on the remaining pairs (test). The defender does not know the seed/test split.

DEFENCE ACTIONS (single cost: 1 = 1 edited check-in or 1 changed edge)
  suppression of a check-in; generalisation of a check-in to the parent (coarser) cell;
  deletion of an observed edge.

INFORMATION THEORY
  * ranking of edits by the pointwise mutual information of a cell and an account
        s(a,c) = n(a,c) * max(0, log2 p(c|a)/p(c));
  * leakage: posterior entropy of identity H_post, anonymity set
    2^H_post, bits about the true identity log2 N - CE (the softmax scaling
    parameter is calibrated on the protected data, i.e. the attacker knows the defence).

ATTACKERS
  own, idf, context (no training); linear (Procrustes on seed anchors);
  gnn (GraphSAGE + InfoNCE on seed anchors; requires torch).
  NSGA-II optimises against the fast attackers (own, idf, context, linear),
  whereas gnn is an EXTERNAL test: not seen during optimisation.

HONEST LIMITATIONS
  * Ground truth = match of hashed IDs between files (Zhang, Kong & Yu, 2014);
    if IDs are hashed independently, the match is random -- see the warning in the loader.
  * Intra-platform edges are derived from co-occurrence in space and time.
  * Check the GNN attacker code in your own environment: selfcheck()
    runs it automatically if torch is installed.
Dependencies: numpy, scipy, networkx, scikit-learn; torch -- optional.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import time
from collections import defaultdict
from typing import Callable

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr, t as student_t, wilcoxon
from sklearn.decomposition import TruncatedSVD

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except Exception:  # torch is not installed
    HAS_TORCH = False

FAST_ATTACKS = ("own", "idf", "context", "linear")
FULL_ATTACKS = FAST_ATTACKS + (("gnn",) if HAS_TORCH else ())


# ===========================================================================
# 1. DATA
# ===========================================================================
def owner_of(acc: str) -> str:
    """Acc_{owner}_{platform} -> owner."""
    parts = acc.split("_")
    return parts[1] if len(parts) >= 2 else acc


def _read_trajectory_file(path: str) -> dict:
    """Line: UserID_Timestamp_Lat_Lon -> {uid: [(ts, lat, lon), ...]}."""
    out: dict[str, list] = {}
    with open(path, errors="ignore") as f:
        for line in f:
            parts = line.strip().split("_")
            if len(parts) != 4:
                continue
            try:
                out.setdefault(parts[0], []).append((parts[1], float(parts[2]), float(parts[3])))
            except ValueError:
                continue
    return out


def _subsample(checkins: dict, max_total: int, rng: random.Random) -> dict:
    recs = [(u, *r) for u, rs in checkins.items() for r in rs]
    if len(recs) <= max_total:
        return checkins
    out: dict[str, list] = {}
    for u, ts, la, lo in rng.sample(recs, max_total):
        out.setdefault(u, []).append((ts, la, lo))
    return out


class Profiles:
    """Matrix X0 (n_acc x V, float32) of check-in counts + auxiliary structures."""

    def __init__(self, accounts: list[str], counts: np.ndarray, parent_of: np.ndarray):
        self.accounts = list(accounts)
        self.idx = {a: i for i, a in enumerate(self.accounts)}
        self.X0 = counts.astype(np.float32)
        V = counts.shape[1]
        groups: dict[int, list[int]] = defaultdict(list)
        for c in range(V):
            groups[int(parent_of[c])].append(c)
        self.sib = [np.array(groups[int(parent_of[c])]) for c in range(V)]
        tot = float(self.X0.sum())
        p_c = self.X0.sum(0) / max(tot, 1.0)
        tot_a = np.clip(self.X0.sum(1, keepdims=True), 1, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log2((self.X0 / tot_a) / np.clip(p_c, 1e-12, None))
        pmi = np.where(self.X0 > 0, np.maximum(pmi, 0.0), 0.0)
        self.S = (self.X0 * pmi).astype(np.float32)        # s(a,c)
        self.exposure = self.S.sum(1)                      # account exposure (ranking measure)
        self.rank = np.argsort(-self.exposure)
        self.rank_kind = "pmi"
        self.plat = np.array([a.rsplit("_", 1)[-1] for a in self.accounts])
        self.mask = np.ones(len(self.accounts), dtype=bool)       # who may be protected
        self.scope_idx = np.arange(len(self.accounts))
        self.df0 = (self.X0 > 0).sum(0)
        self.df_scope0 = self.df0.copy()
        self.order = [np.argsort(-self.S[i]) for i in range(len(self.accounts))]

    def _attack_margin(self) -> np.ndarray:
        """Account risk as seen by a simulated attacker on the defender's
        side: margin of the best match over the second one (profile cosine)."""
        Z = _l2(self.X0)
        margin = np.zeros(len(self.accounts), dtype=np.float32)
        for p in np.unique(self.plat):
            a, b = np.where(self.plat == p)[0], np.where(self.plat != p)[0]
            if len(b) < 2:
                continue
            top = -np.partition(-(Z[a] @ Z[b].T), 1, axis=1)[:, :2]
            margin[a] = top.max(1) - top.min(1)
        return margin

    def _self_audit(self) -> np.ndarray:
        """The user knows their own account pairs and runs a simulated attack on them
        (profile cosine). A pair is vulnerable if the attack links it correctly; then
        both accounts get the score 1/(1+volume): the cheaper account is protected first.
        Uses knowledge of own pairs (ORACLE defender), so in the article
        it must be labelled separately from the 'blind' methods."""
        score = np.zeros(len(self.accounts), dtype=np.float32)
        if len(self.pairs) < 2:
            return score
        tw, fs = self.pairs[:, 0], self.pairs[:, 1]
        S = _l2(self.X0[tw]) @ _l2(self.X0[fs]).T
        vul = S.argmax(1) == np.arange(len(tw))
        vol = self.X0.sum(1)
        for side in (tw, fs):
            score[side[vul]] = 1.0 / (1.0 + vol[side[vul]])
        return score

    def set_ranking(self, kind: str = "pmi", seed: int = 0):
        """How to select accounts for protection: pmi (information risk), pmi_density
        (exposure per check-in), random, volume (by volume), attack_margin (attack
        simulation), self_audit (oracle self-audit of own pairs)."""
        n = len(self.accounts)
        if kind == "pmi":
            self.rank = np.argsort(-self.exposure)
        elif kind == "random":
            self.rank = np.random.default_rng(seed).permutation(n)
        elif kind == "volume":
            self.rank = np.argsort(-self.X0.sum(1))
        elif kind == "attack_margin":
            self.rank = np.argsort(-self._attack_margin())
        elif kind == "pmi_density":      # exposure per edited check-in
            self.rank = np.argsort(-(self.exposure / (self.X0.sum(1) + 1.0)))
        elif kind == "self_audit":       # user self-audit: vulnerable pairs, cheaper first
            self.rank = np.argsort(-self._self_audit())
        else:
            raise ValueError(kind)
        self.rank = self.rank[self.mask[self.rank]]       # only accounts within the protection scope
        self.rank_kind = kind

    def set_scope(self, truth, scope: str = "linked"):
        """Protection scope. 'linked' -- the defender (user) knows their own accounts
        and protects only those that have a pair on the other platform (truth); 'all' --
        the platform operator protects everyone (the budget is also spent on accounts
        the attack does not concern)."""
        n = len(self.accounts)
        if scope == "all":
            self.mask = np.ones(n, dtype=bool)
        elif scope == "linked":
            self.mask = np.zeros(n, dtype=bool)
            for a, b in truth:
                if a in self.idx and b in self.idx:
                    self.mask[self.idx[a]] = self.mask[self.idx[b]] = True
        else:
            raise ValueError(scope)
        self.pairs = np.array([(self.idx[a], self.idx[b]) for a, b in truth
                               if a in self.idx and b in self.idx], dtype=np.int64).reshape(-1, 2)
        self.scope_idx = np.where(self.mask)[0]
        self.df_scope0 = (self.X0[self.scope_idx] > 0).sum(0)
        self.scope = scope
        self.set_ranking(self.rank_kind)


MAX_CHECKINS = 20000          # check-ins per platform in each repetition (the same for all datasets)
GRAPH_MODE = "cooccurrence"   # "social": graph from friendship lists (social_edges_tt.txt, social_edges_fs.txt in the data folder)


def build_dataset(directory: str, seed: int, grid_deg: float = 0.01,
                  parent_factor: int = 4, time_chars: int = 8,
                  max_users_per_bucket: int = 20,
                  max_checkins_per_platform: int | None = None):
    """Twitter-Foursquare -> (Profiles, H_obs, truth_pairs).

    Cell = (round(lat/grid_deg), round(lon/grid_deg)); the parent cell
    is parent_factor times coarser. We keep cells that occur in at least
    two accounts: a cell of a single account cannot link anything.
    Each seed is a new subsample of check-ins, i.e. an independent repetition."""
    if max_checkins_per_platform is None:
        max_checkins_per_platform = MAX_CHECKINS
    rng = random.Random(seed)
    tw = _read_trajectory_file(os.path.join(directory, "tt_data.txt"))
    fs = _read_trajectory_file(os.path.join(directory, "fs_data.txt"))
    if max_checkins_per_platform:
        tw = _subsample(tw, max_checkins_per_platform, rng)
        fs = _subsample(fs, max_checkins_per_platform, rng)
    anchors = sorted(set(tw) & set(fs))      # sorted: set order is random between runs
    print(f"[seed {seed}] tw: {len(tw)} users, fs: {len(fs)}, shared IDs: {len(anchors)}")
    if len(anchors) < 50:
        print("  WARNING: few shared IDs -- IDs may be hashed independently; "
              "ground truth is unreliable.")

    anchor_set = set(anchors)

    def acc_name(uid, plat):
        owner = f"linked{uid}" if uid in anchor_set else f"{plat}Only{uid}"
        return f"Acc_{owner}_{plat}"

    H = nx.Graph()
    accounts, rows = [], []          # rows: (acc, cell_key) per check-in
    for plat, data in (("tw", tw), ("fs", fs)):
        buckets: dict[tuple, set] = defaultdict(set)
        for uid, recs in data.items():
            a = acc_name(uid, plat)
            H.add_node(a)
            accounts.append(a)
            for ts, la, lo in recs:
                key = (round(la / grid_deg), round(lo / grid_deg))
                rows.append((a, key))
                buckets[(key, ts[:time_chars])].add(a)
        for members in buckets.values():
            ml = sorted(members)
            if len(ml) < 2:
                continue
            if len(ml) > max_users_per_bucket:
                ml = rng.sample(ml, max_users_per_bucket)
            for i in range(len(ml)):
                for j in range(i + 1, len(ml)):
                    H.add_edge(ml[i], ml[j])
    if GRAPH_MODE == "social":
        Hs = nx.Graph()
        Hs.add_nodes_from(accounts)
        n_soc = 0
        for plat, fn, dat in (("tw", "social_edges_tt.txt", tw), ("fs", "social_edges_fs.txt", fs)):
            pth = os.path.join(directory, fn)
            if not os.path.exists(pth):
                continue
            with open(pth) as f_:
                for line in f_:
                    t_ = line.split()
                    if len(t_) >= 2 and t_[0] in dat and t_[1] in dat:
                        Hs.add_edge(acc_name(t_[0], plat), acc_name(t_[1], plat))
                        n_soc += 1
        if n_soc:
            H = Hs
            print(f"  graph: explicit social links ({n_soc} edges)")
        else:
            print("  WARNING: social_edges_*.txt files are missing or empty; the co-occurrence graph is used")
    # cell vocabulary: >= 2 different accounts
    who: dict[tuple, set] = defaultdict(set)
    for a, k in rows:
        who[k].add(a)
    vocab = {k: i for i, k in enumerate(k for k, s in who.items() if len(s) >= 2)}
    aidx = {a: i for i, a in enumerate(accounts)}
    X = np.zeros((len(accounts), len(vocab)), dtype=np.float32)
    for a, k in rows:
        if k in vocab:
            X[aidx[a], vocab[k]] += 1
    pk = {}
    parent_of = np.zeros(len(vocab), dtype=np.int64)
    for k, i in vocab.items():
        parent_of[i] = pk.setdefault((k[0] // parent_factor, k[1] // parent_factor), len(pk))
    truth = [(f"Acc_linked{u}_tw", f"Acc_linked{u}_fs") for u in anchors
             if f"Acc_linked{u}_tw" in aidx and f"Acc_linked{u}_fs" in aidx]
    print(f"  accounts: {len(accounts)}, cells: {len(vocab)}, edges: {H.number_of_edges()}, "
          f"truth pairs: {len(truth)}")
    return Profiles(accounts, X, parent_of), H, truth


def observable_graph(G: nx.Graph, accounts: list[str]):
    """For the general graph G (with anchor edges): (H_obs, truth).
    Removes edges between accounts of the same owner and User nodes."""
    H = nx.Graph(G.subgraph(accounts))
    groups: dict[str, list[str]] = defaultdict(list)
    for a in accounts:
        groups[owner_of(a)].append(a)
    truth = []
    for accs in groups.values():
        tw_ = [a for a in accs if a.endswith("_tw")]
        fs_ = [a for a in accs if a.endswith("_fs")]
        if tw_ and fs_:
            truth.append((tw_[0], fs_[0]))
    H.remove_edges_from([(u, v) for u, v in H.edges() if owner_of(u) == owner_of(v)])
    return H, truth


def make_split(P: Profiles, truth, max_pairs: int, frac_seed: float, seed: int) -> dict:
    rng = random.Random(seed)
    pairs = [(a, b) for a, b in truth if a in P.idx and b in P.idx]
    if len(pairs) > max_pairs:
        pairs = rng.sample(pairs, max_pairs)
    rng.shuffle(pairs)
    k = max(2, int(round(frac_seed * len(pairs))))
    tw = np.array([P.idx[a] for a, _ in pairs])
    fs = np.array([P.idx[b] for _, b in pairs])
    return {"tw_seed": tw[:k], "fs_seed": fs[:k], "tw_test": tw[k:], "fs_test": fs[k:]}


# ===========================================================================
# 2. COST AND DEFENCE ACTIONS
# ===========================================================================
def edge_edit_cost(H0: nx.Graph, H1: nx.Graph) -> int:
    a = {frozenset(e) for e in H0.edges()}
    b = {frozenset(e) for e in H1.edges()}
    return len(a ^ b)


def degree_edge_removal(H: nx.Graph, budget: int) -> nx.Graph:
    Hp = H.copy()
    for e in sorted(Hp.edges(), key=lambda e: -(Hp.degree(e[0]) + Hp.degree(e[1])))[:budget]:
        Hp.remove_edge(*e)
    return Hp


def apply_policy(P: Profiles, H: nx.Graph, q: float, r: float, w: float, e: float):
    """Policy (q, r, w, e) -> (X_prot, H_prot, cost_checkins, cost_edges)."""
    X = P.X0.copy()
    k = int(round(q * len(P.rank)))
    cost_ci = 0
    for i in P.rank[:k]:
        m = int(math.ceil(r * float(P.X0[i].sum())))
        left = m
        for c in P.order[i]:
            if left <= 0 or P.S[i, c] <= 0:
                break
            d = min(int(P.X0[i, c]), left)
            if d <= 0:
                continue
            sib = P.sib[c]
            X[i, c] -= d
            X[i, sib] += (w * d) / len(sib)      # generalisation; the rest is suppression
            left -= d
            cost_ci += d
    budget_e = int(round(e * H.number_of_edges()))
    Hp = degree_edge_removal(H, budget_e) if budget_e > 0 else H.copy()
    return X, Hp, cost_ci, edge_edit_cost(H, Hp)


def random_suppression(P: Profiles, budget: int, rng: np.random.Generator) -> np.ndarray:
    X = P.X0.copy()
    sub = P.X0[P.scope_idx].astype(np.float64)
    flat = sub.ravel()
    tot = int(flat.sum())
    if budget > 0 and tot > 0:
        take = rng.multinomial(min(budget, tot), flat / flat.sum())
        X[P.scope_idx] = np.maximum(sub - take.reshape(sub.shape), 0).astype(np.float32)
    return X


def pmi_global_suppression(P: Profiles, budget: int) -> np.ndarray:
    X = P.X0.copy()
    flatS = P.S[P.scope_idx].ravel()
    V = X.shape[1]
    left = budget
    for f in np.argsort(-flatS):
        if left <= 0 or flatS[f] <= 0:
            break
        il, c = divmod(int(f), V)
        i = int(P.scope_idx[il])
        d = min(int(P.X0[i, c]), left)
        X[i, c] -= d
        left -= d
    return X


def density_greedy_suppression(P: Profiles, budget: int) -> np.ndarray:
    """A simple greedy method with the same account ranking as in NSGA-II
    (exposure per check-in, protection scope only): accounts are suppressed COMPLETELY
    in order while the budget allows; the last one -- partially (check-ins with the largest
    contribution s(a,c) first). This is a control: does NSGA-II give anything beyond the
    account ranking itself."""
    X = P.X0.copy()
    dens = P.exposure / (P.X0.sum(1) + 1.0)
    order = [i for i in np.argsort(-dens) if P.mask[i]]
    left = int(budget)
    for i in order:
        if left <= 0:
            break
        for c in P.order[i]:
            if left <= 0:
                break
            d = min(int(P.X0[i, c]), left)
            if d > 0:
                X[i, c] -= d
                left -= d
        # the rest (cells with zero PMI) -- also check-ins of the account
        for c in np.nonzero(X[i] > 0)[0]:
            if left <= 0:
                break
            d = min(int(X[i, c]), left)
            X[i, c] -= d
            left -= d
    return X


# --- baselines acting on the graph only (cost = changed edges) --------
def k_degree_anonymize(H: nx.Graph, k: int = 3, seed: int = 0) -> nx.Graph:
    """Simplified k-degree anonymity (Liu & Terzi, 2008): equalises degrees in
    blocks of size k by adding random edges INSIDE a platform.
    A greedy approximation (not the exact algorithm); there are no cross-platform edges
    because they do not exist in the real observed graph."""
    rng = random.Random(seed)
    Hp = H.copy()
    by_plat: dict[str, list] = defaultdict(list)
    for n in Hp.nodes():
        by_plat[n.rsplit("_", 1)[-1]].append(n)
    for plat_nodes in by_plat.values():
        order = sorted(plat_nodes, key=Hp.degree)
        for i in range(0, len(order), k):
            block = order[i:i + k]
            if len(block) < 2:
                continue
            target = max(Hp.degree(n) for n in block)
            for n in block:
                tries = 0
                while Hp.degree(n) < target and tries < 50:
                    m = rng.choice(plat_nodes)
                    tries += 1
                    if m != n and not Hp.has_edge(n, m):
                        Hp.add_edge(n, m)
    return Hp


def edge_dp_rr(H: nx.Graph, epsilon: float = 1.0, neg_sample_ratio: float = 2.0,
               seed: int = 0) -> nx.Graph:
    """Approximate sparse randomized edge editing (randomized response): each true edge
    is kept with p = e^eps/(e^eps+1); false edges are added in the amount
    neg_sample_ratio*|E| (a sparse approximation of the full O(n^2) enumeration).
    NOTE: the cost (changed edges) is determined mainly by neg_sample_ratio and the
    attempt limit (n_neg*10): at large eps false edges are accepted rarely
    (p_false is small), so fewer than n_neg are added. This is an artefact of the
    sparse approximation, not a property of true RR; mention it in the article."""
    rng = np.random.default_rng(seed)
    p_true = math.exp(epsilon) / (math.exp(epsilon) + 1)
    p_false = 1.0 - p_true
    Hp = nx.Graph()
    Hp.add_nodes_from(H.nodes())
    for u, v in H.edges():
        if rng.random() < p_true:
            Hp.add_edge(u, v)
    nodes = list(H.nodes())
    by_plat: dict[str, list] = defaultdict(list)
    for n in nodes:
        by_plat[n.rsplit("_", 1)[-1]].append(n)
    plats = [p for p in by_plat.values() if len(p) > 1]
    n_neg = int(H.number_of_edges() * neg_sample_ratio)
    added = tries = 0
    while plats and added < n_neg and tries < n_neg * 10:
        tries += 1
        pool = plats[rng.integers(len(plats))]
        u, v = rng.choice(pool, 2, replace=False)
        if H.has_edge(u, v) or Hp.has_edge(u, v):
            continue
        if rng.random() < p_false:
            Hp.add_edge(u, v)
            added += 1
    return Hp


def hypervolume_2d(points, ref) -> float:
    """Hypervolume of 2 objectives (both minimised), points (hits, cost_frac),
    reference point ref = (hits_ref, cost_ref). Both axes lie in [0, 1],
    so values are comparable across seeds and methods (state ref in the article)."""
    pts = sorted({(h, c) for h, c in points if h < ref[0] and c < ref[1]}, key=lambda p: (p[1], p[0]))
    hv, best = 0.0, ref[0]
    for i, (h, c) in enumerate(pts):
        best = min(best, h)
        c_next = pts[i + 1][1] if i + 1 < len(pts) else ref[1]
        hv += max(0.0, c_next - c) * (ref[0] - best)
    return float(hv)


# ===========================================================================
# 3. ATTACKERS
# ===========================================================================
def _l2(M):
    return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)


def _adj_norm(P: Profiles, H: nx.Graph):
    n = len(P.accounts)
    rows, cols = [], []
    for u, v in H.edges():
        if u in P.idx and v in P.idx:
            i, j = P.idx[u], P.idx[v]
            rows += [i, j]
            cols += [j, i]
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    deg = np.asarray(A.sum(1)).ravel()
    inv = np.where(deg > 0, 1.0 / np.clip(deg, 1, None), 0.0).astype(np.float32)
    return (sp.diags(inv) @ A).tocsr(), deg > 0


def _context(X, P, H, alpha=0.5):
    An, has = _adj_norm(P, H)
    return np.where(has[:, None], (1 - alpha) * X + alpha * (An @ X), X)


def _context_rows(X, P, H, rows, alpha=0.5):
    """Context features only for the selected rows (equivalent to _context(...)[rows])."""
    An, has = _adj_norm(P, H)
    Xr = X[rows]
    return np.where(has[rows][:, None], (1 - alpha) * Xr + alpha * (An[rows] @ X), Xr)


def _svd_embed(M: np.ndarray, dim: int, seed: int) -> np.ndarray:
    k = max(2, min(dim, M.shape[1] - 1, M.shape[0] - 1))
    return _l2(TruncatedSVD(k, random_state=seed).fit_transform(_l2(M)))


def _scores_linear(X, P, H, sp_, seed, dim=32):
    pool = np.unique(np.concatenate([sp_["tw_seed"], sp_["fs_seed"], sp_["tw_test"], sp_["fs_test"]]))
    Zp = _svd_embed(_context_rows(X, P, H, pool), dim, seed)
    Z = np.zeros((X.shape[0], Zp.shape[1]), dtype=np.float32)
    Z[pool] = Zp
    U, _, Vt = np.linalg.svd(Z[sp_["tw_seed"]].T @ Z[sp_["fs_seed"]])   # Procrustes
    W = U @ Vt
    return _l2(Z[sp_["tw_test"]] @ W) @ _l2(Z[sp_["fs_test"]]).T


def _scores_gnn(X, P, H, sp_, seed, dim=64, hid=64, epochs=120, lr=5e-3, temp=0.1):
    """GraphSAGE (mean aggregation, pure torch) + symmetric InfoNCE on
    seed anchors. Evaluated on test pairs (no anchor leakage into the graph)."""
    if not HAS_TORCH:
        raise ImportError("the gnn attacker requires torch")
    torch.manual_seed(seed)
    Z0 = torch.tensor(_svd_embed(X, dim, seed), dtype=torch.float32)
    An, _ = _adj_norm(P, H)
    coo = An.tocoo()
    A = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data.astype(np.float32),
                                size=coo.shape).coalesce()

    class Sage(nn.Module):
        def __init__(self, din, h, dout):
            super().__init__()
            self.s1, self.n1 = nn.Linear(din, h), nn.Linear(din, h, bias=False)
            self.s2, self.n2 = nn.Linear(h, dout), nn.Linear(h, dout, bias=False)

        def forward(self, x):
            h = F.relu(self.s1(x) + self.n1(torch.sparse.mm(A, x)))
            h = F.dropout(h, 0.2, self.training)
            return F.normalize(self.s2(h) + self.n2(torch.sparse.mm(A, h)), dim=1)

    model = Sage(Z0.shape[1], hid, hid)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    a, b = torch.tensor(sp_["tw_seed"]), torch.tensor(sp_["fs_seed"])
    lab = torch.arange(len(a))
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(Z0)
        lg = z[a] @ z[b].T / temp
        loss = 0.5 * (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab))
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model(Z0)
        return (z[torch.tensor(sp_["tw_test"])] @ z[torch.tensor(sp_["fs_test"])].T).numpy()


def attack_scores(kind, X, P, H, sp_, seed=0):
    tw, fs = sp_["tw_test"], sp_["fs_test"]
    rows = np.concatenate([tw, fs])
    if kind == "own":
        Z = _l2(X[rows])
    elif kind == "idf":
        # attacker df on the protected data; only rows within the protection scope are edited
        df = P.df0 - P.df_scope0 + (X[P.scope_idx] > 0).sum(0)
        Z = _l2(X[rows] * (np.log((X.shape[0] + 1) / (df + 1)) + 1.0).astype(np.float32))
    elif kind == "context":
        Z = _l2(_context_rows(X, P, H, rows))
    elif kind == "linear":
        return _scores_linear(X, P, H, sp_, seed)
    elif kind == "gnn":
        return _scores_gnn(X, P, H, sp_, seed)
    else:
        raise ValueError(kind)
    return Z[:len(tw)] @ Z[len(tw):].T


def _tie_counts(S: np.ndarray, eps: float = 1e-6):
    """For each row: how many candidates are STRICTLY better than the true match (n_gt) and
    how many have the same score, including the true one (n_eq). An empty (fully
    suppressed) profile gives a row of identical zeros: the attacker does not know the answer and
    guesses at random among n_eq candidates instead of 'hitting' automatically."""
    t = S[np.arange(len(S)), np.arange(len(S))][:, None]
    return (S > t + eps).sum(1), (np.abs(S - t) <= eps).sum(1)


def hits1(S: np.ndarray) -> float:
    """Expected Hits@1 with random tie-breaking."""
    n_gt, n_eq = _tie_counts(S)
    return float(np.mean((n_gt == 0) / n_eq))


# ===========================================================================
# 4. INFORMATION THEORY: LEAKAGE
# ===========================================================================
def _softmax_rows(S, T):
    Z = S / max(T, 1e-9)
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def calibrate_temperature(S, grid=np.logspace(-3, 0.5, 40)) -> float:
    idx = np.arange(len(S))
    best, bt = float("inf"), grid[0]
    for T in grid:
        nll = -np.mean(np.log(np.clip(_softmax_rows(S, T)[idx, idx], 1e-12, None)))
        if nll < best:
            best, bt = nll, float(T)
    return bt


def leakage_metrics(S: np.ndarray) -> dict:
    """Leakage metrics at a scaling parameter calibrated on these same scores."""
    n, N = S.shape
    T = calibrate_temperature(S)
    P = _softmax_rows(S, T)
    H = -np.sum(np.clip(P, 1e-12, 1) * np.log2(np.clip(P, 1e-12, 1)), axis=1)
    p_true = P[np.arange(n), np.arange(n)]
    n_gt, n_eq = _tie_counts(S)
    hit1 = (n_gt == 0) / n_eq                                   # expected hit with ties
    hit5 = np.clip((5 - n_gt) / n_eq, 0.0, 1.0)
    rank_mid = n_gt + (n_eq + 1) / 2.0                          # mean rank within the tie group
    return {
        "hits@1": float(hit1.mean()), "hits@5": float(hit5.mean()),
        "mrr": float(np.mean(1.0 / rank_mid)), "H_post": float(H.mean()),
        "anon_set": float(np.mean(2.0 ** H)),
        "info_true_bits": float(math.log2(N) - np.mean(-np.log2(np.clip(p_true, 1e-12, None)))),
        "T": T, "_H": H, "_hit": hit1.astype(float),
    }


def entropy_validity(m: dict) -> float:
    """Spearman(H_post, top-1 hit): expected < 0. A number for the article."""
    if np.ptp(m["_hit"]) == 0 or np.ptp(m["_H"]) == 0:
        return float("nan")          # constant: correlation undefined
    return float(spearmanr(m["_H"], m["_hit"])[0])


def full_eval(P, H, X, Hp, sp_, kinds, seed=0) -> dict:
    out = {k: leakage_metrics(attack_scores(k, X, P, Hp, sp_, seed)) for k in kinds}
    out["_worst_hits1"] = max(v["hits@1"] for k, v in out.items() if not k.startswith("_"))
    out["_max_info_bits"] = max(v["info_true_bits"] for k, v in out.items() if not k.startswith("_"))
    return out


# ===========================================================================
# 5. NSGA-II (compact, 2 objectives, minimisation)
# ===========================================================================
def _dom(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def _nds(Fv):
    n = len(Fv)
    S, cnt, fr = [[] for _ in range(n)], [0] * n, [[]]
    for p in range(n):
        for q in range(n):
            if _dom(Fv[p], Fv[q]):
                S[p].append(q)
            elif _dom(Fv[q], Fv[p]):
                cnt[p] += 1
        if cnt[p] == 0:
            fr[0].append(p)
    i = 0
    while fr[i]:
        nx_ = []
        for p in fr[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nx_.append(q)
        i += 1
        fr.append(nx_)
    return fr[:-1]


def _crowd(Fv, front):
    d = {i: 0.0 for i in front}
    for m in range(len(Fv[0])):
        s = sorted(front, key=lambda i: Fv[i][m])
        d[s[0]] = d[s[-1]] = float("inf")
        rg = (Fv[s[-1]][m] - Fv[s[0]][m]) or 1.0
        for a in range(1, len(s) - 1):
            d[s[a]] += (Fv[s[a + 1]][m] - Fv[s[a - 1]][m]) / rg
    return d


def seed_population() -> np.ndarray:
    """Structured initial population: a grid of pure-suppression policies
    (q, r) at w = 0, e = 0. The rest of the population is random. State in the article:
    NSGA-II is initialised with the grid (q, r) ∈ {0.25, 0.5, 0.75, 1}²."""
    return np.array([[q, r, 0.0, 0.0] for q in (0.25, 0.5, 0.75, 1.0)
                     for r in (0.25, 0.5, 0.75, 1.0)])


def nsga2(fitness: Callable, n_genes=4, pop=24, gens=12, seed=0, init=None):
    rng = np.random.default_rng(seed)
    Pop = rng.random((pop, n_genes))
    if init is not None:
        k = min(len(init), pop // 2 if pop < 2 * len(init) else len(init))
        Pop[:k] = np.asarray(init, float)[:k]
    Fv = [fitness(g) for g in Pop]
    for _ in range(gens):
        kids = []
        while len(kids) < pop:
            a, b = rng.choice(pop, 2, replace=False), rng.choice(pop, 2, replace=False)
            p1 = Pop[a[0]] if Fv[a[0]][0] <= Fv[a[1]][0] else Pop[a[1]]
            p2 = Pop[b[0]] if Fv[b[0]][0] <= Fv[b[1]][0] else Pop[b[1]]
            lam = rng.random(n_genes)
            c = lam * p1 + (1 - lam) * p2
            c = np.clip(c + (rng.random(n_genes) < 0.25) * rng.normal(0, 0.12, n_genes), 0, 1)
            kids.append(c)
        kids = np.array(kids)
        AllP, AllF = np.vstack([Pop, kids]), Fv + [fitness(g) for g in kids]
        new = []
        for fr in _nds(AllF):
            if len(new) + len(fr) <= pop:
                new += fr
            else:
                cd = _crowd(AllF, fr)
                new += sorted(fr, key=lambda i: -cd[i])[: pop - len(new)]
                break
        Pop, Fv = AllP[new], [AllF[i] for i in new]
    front = _nds(Fv)[0]
    return Pop[front], [Fv[i] for i in front]


# ===========================================================================
# 6. ONE SEED, AGGREGATION, STATISTICS
# ===========================================================================
def run_seed(P: Profiles, H: nx.Graph, truth, seed: int, budget_fracs=(0.02, 0.05, 0.10, 0.20),
             pop=24, gens=12, max_pairs=600, frac_seed=0.3, use_gnn=True,
             scope="linked", rank_kind="pmi_density", gnn_budgets=None) -> dict:
    P.set_scope(truth, scope)
    P.set_ranking(rank_kind, seed)
    sp_ = make_split(P, truth, max_pairs, frac_seed, seed)
    full_kinds = FULL_ATTACKS if use_gnn else FAST_ATTACKS
    total_ci = float(P.X0[P.scope_idx].sum())      # budget = share of check-ins in the protection scope
    cost_norm = total_ci + H.number_of_edges()

    def fit(g):
        X, Hp, cci, ced = apply_policy(P, H, *g)
        worst = max(hits1(attack_scores(k, X, P, Hp, sp_, seed)) for k in FAST_ATTACKS)
        return (worst, (cci + ced) / cost_norm)

    genes, Fv = nsga2(fit, pop=pop, gens=gens, seed=seed, init=seed_population())
    pts = sorted(zip(genes, Fv), key=lambda t: t[1][1])
    base = full_eval(P, H, P.X0, H, sp_, full_kinds, seed)
    rng = np.random.default_rng(seed)
    res = {"base": base, "budgets": {}, "front": [(tuple(map(float, g)), f) for g, f in pts]}
    for bf in budget_fracs:
        b = int(round(bf * total_ci))
        full_kinds = FULL_ATTACKS if (use_gnn and (gnn_budgets is None or bf in gnn_budgets)) else FAST_ATTACKS
        ok = [(g, f) for g, f in pts if f[1] * cost_norm <= b + 1e-9]
        if ok:
            g, _ = min(ok, key=lambda t: (t[1][0], t[1][1]))
            X, Hp, cci, ced = apply_policy(P, H, *g)
            nsga = full_eval(P, H, X, Hp, sp_, full_kinds, seed)
            nsga["cost"] = cci + ced
            nsga["policy"] = tuple(round(float(x), 3) for x in g)
        else:
            nsga = dict(base, cost=0, policy=None)
        rnd = full_eval(P, H, random_suppression(P, b, rng), H, sp_, full_kinds, seed)
        pmi = full_eval(P, H, pmi_global_suppression(P, b), H, sp_, full_kinds, seed)
        dgr = full_eval(P, H, density_greedy_suppression(P, b), H, sp_, full_kinds, seed)
        res["budgets"][bf] = {"nsga": nsga, "random": rnd, "pmi_global": pmi,
                              "density_greedy": dgr, "abs_budget": b}
    # hypervolume: ref = (Hits@1 = 1, max budget as a share of check-ins)
    ref = (1.0, max(budget_fracs))
    res["hv_front"] = hypervolume_2d([(f[0], f[1] * cost_norm / total_ci) for _, f in pts], ref)
    res["hv_grid"] = {}
    for m in ("nsga", "random", "pmi_global", "density_greedy"):
        grid = [(base["_worst_hits1"], 0.0)]
        for bf in budget_fracs:
            e = res["budgets"][bf]
            grid.append((e[m]["_worst_hits1"],
                         (e[m]["cost"] if m == "nsga" else e["abs_budget"]) / total_ci))
        res["hv_grid"][m] = hypervolume_2d(grid, ref)
    return res


def mean_ci(v, conf=0.95):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(student_t.ppf((1 + conf) / 2, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def holm(p: dict) -> dict:
    out, run = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        run = max(run, min(1.0, (len(p) - i) * v))
        out[k] = run
    return out


def aggregate(results: list[dict], budget_fracs) -> dict:
    """Budget table: worst-case Hits@1 and bits (mean ± 95% CI over seeds),
    paired Wilcoxon NSGA-II vs each baseline with Holm correction.
    n = number of INDEPENDENT seeds (minimum two-sided p = 2/2^n)."""
    n = len(results)
    print(f"\nSeeds: {n}. Minimum attainable p (Wilcoxon) = {2 / 2 ** n:.4f}.")
    b0 = [r["base"]["_worst_hits1"] for r in results]
    bits0 = [r["base"]["_max_info_bits"] for r in results]
    print(f"No defence: worst Hits@1 = {mean_ci(b0)[0]:.3f}±{mean_ci(b0)[1]:.3f}, "
          f"bits = {mean_ci(bits0)[0]:.2f}")
    kinds0 = [k for k in results[0]["base"] if not k.startswith("_")]
    print("No defence, Hits@1 by attacker: " + ", ".join(
        f"{k}={mean_ci([r['base'][k]['hits@1'] for r in results])[0]:.3f}" for k in kinds0))
    pv, table = {}, {}
    for bf in budget_fracs:
        row = {}
        for m in ("nsga", "random", "pmi_global", "density_greedy"):
            h = [r["budgets"][bf][m]["_worst_hits1"] for r in results]
            bt = [r["budgets"][bf][m]["_max_info_bits"] for r in results]
            row[m] = (mean_ci(h), mean_ci(bt), h)
        for m in ("random", "pmi_global", "density_greedy"):
            a, b = row["nsga"][2], row[m][2]
            if not np.allclose(a, b):
                try:
                    pv[f"{bf}:nsga vs {m}"] = float(wilcoxon(a, b).pvalue)
                except ValueError:
                    pass
        table[bf] = row
    adj = holm(pv) if pv else {}
    print(f"\n{'budget':>7} {'method':>14} {'worst Hits@1':>15} {'bits':>12} {'p (Holm)':>10}")
    for bf, row in table.items():
        for m in ("nsga", "random", "pmi_global", "density_greedy"):
            (hm, hc), (bm, bc), _ = row[m]
            p = adj.get(f"{bf}:nsga vs {m}", float("nan"))
            print(f"{bf:>7.2f} {m:>14} {hm:>8.3f}±{hc:<6.3f} {bm:>6.2f}±{bc:<5.2f} {p:>10.4f}")
    hv = {m: [r["hv_grid"][m] for r in results] for m in ("nsga", "random", "pmi_global", "density_greedy")}
    print(f"\nHypervolume over the budget grid (ref = (1, {max(budget_fracs):.2f}); higher = better):")
    for m, v in hv.items():
        a, c = mean_ci(v)
        print(f"  {m:>14}: {a:.4f}±{c:.4f}")
    print(f"  full NSGA-II front: {mean_ci([r['hv_front'] for r in results])[0]:.4f}")
    if all("gnn" in r["base"] for r in results):
        print("\nGNN as an external attacker (not seen during optimisation), Hits@1:")
        for bf in budget_fracs:
            if not all("gnn" in r["budgets"][bf][m] for r in results
                       for m in ("nsga", "random", "pmi_global", "density_greedy")):
                continue          # GNN was not computed at all budgets
            g = {m: mean_ci([r["budgets"][bf][m]["gnn"]["hits@1"] for r in results])[0]
                 for m in ("nsga", "random", "pmi_global", "density_greedy")}
            print(f"  budget {bf:.2f}: " + "  ".join(f"{m}={v:.3f}" for m, v in g.items()))
    return {"table": table, "p_holm": adj}



# ---------------------------------------------------------------------------
# Baselines acting on the graph only: k-degree and randomized edge editing
# ---------------------------------------------------------------------------
def run_graph_baselines(P, H, truth, seed, ks=(3, 5, 10), epsilons=(0.5, 1.0, 2.0, 4.0),
                        max_pairs=600, frac_seed=0.3, use_gnn=True) -> dict:
    """Each method changes only edges; Cost = number of changed edges.
    Profiles of mobility are not touched, so the own/idf attacks stay as without defence."""
    sp_ = make_split(P, truth, max_pairs, frac_seed, seed)
    kinds = FULL_ATTACKS if use_gnn else FAST_ATTACKS
    variants = {"none": H}
    for k in ks:
        variants[f"k-degree k={k}"] = k_degree_anonymize(H, k, seed)
    for e in epsilons:
        variants[f"edge-DP eps={e}"] = edge_dp_rr(H, e, seed=seed)
    out = {}
    for name, Hp in variants.items():
        ev = full_eval(P, H, P.X0, Hp, sp_, kinds, seed)
        out[name] = {"cost": edge_edit_cost(H, Hp), "worst_hits1": ev["_worst_hits1"],
                     "info_bits": ev["_max_info_bits"],
                     "hits": {k_: ev[k_]["hits@1"] for k_ in kinds}}
    return out


def aggregate_graph_baselines(runs: list[dict]) -> dict:
    names = list(runs[0])
    print(f"\nGraph-only baselines (seeds: {len(runs)}); Cost = changed edges:")
    print(f"{'method':>20} {'Cost':>9} {'worst Hits@1':>15} {'bits':>8}")
    table = {}
    for n in names:
        c = mean_ci([r[n]["cost"] for r in runs])
        h = mean_ci([r[n]["worst_hits1"] for r in runs])
        b = mean_ci([r[n]["info_bits"] for r in runs])
        table[n] = (c, h, b)
        print(f"{n:>20} {c[0]:>9.0f} {h[0]:>8.3f}±{h[1]:<6.3f} {b[0]:>8.2f}")
    return table


# ---------------------------------------------------------------------------
# Ablation: contribution of each action and of the account-selection method
# ---------------------------------------------------------------------------
# (fixed genes {index: value}; account ranking method)
# genes: 0=q, 1=r, 2=w, 3=e
ABLATION_VARIANTS = {            # None = the main ranking method (CONFIG["rank"])
    "full":               ({}, None),
    "no_edges":           ({3: 0.0}, None),
    "no_checkins":        ({0: 0.0}, None),
    "suppress_only":      ({2: 0.0}, None),
    "coarsen_only":       ({2: 1.0}, None),
    "rank_random":        ({}, "random"),
    "rank_volume":        ({}, "volume"),
    "rank_pmi":           ({}, "pmi"),
    "rank_attack_margin": ({}, "attack_margin"),
    "rank_pmi_density":   ({}, "pmi_density"),
    "rank_self_audit":    ({}, "self_audit"),
}


def run_ablation(P, H, truth, seed, budget_fracs=(0.05, 0.10, 0.20), pop=24, gens=12,
                 max_pairs=600, frac_seed=0.3, rank_kind="pmi_density") -> dict:
    """NSGA-II is run separately for each variant; at each budget the
    best front point is taken. Evaluation by the fast attackers only (like the
    optimisation), so that all variants are compared on an equal basis."""
    sp_ = make_split(P, truth, max_pairs, frac_seed, seed)
    total_ci = float(P.X0[P.scope_idx].sum())      # P.set_scope has already been run in run_seed
    cost_norm = total_ci + H.number_of_edges()
    out = {}
    prev_rank = P.rank_kind
    variants = {k: (f, rank_kind if r is None else r) for k, (f, r) in ABLATION_VARIANTS.items()}
    if rank_kind == "pmi_density":
        variants.pop("rank_pmi_density", None)      # coincides with full
    try:
        for name, (fixed, rk) in variants.items():
            P.set_ranking(rk, seed)

            def fix(g, fixed=fixed):
                g = np.array(g, float)
                for i, v in fixed.items():
                    g[i] = v
                return g

            def fit(g, fix=fix):
                X, Hp, cci, ced = apply_policy(P, H, *fix(g))
                worst = max(hits1(attack_scores(k, X, P, Hp, sp_, seed)) for k in FAST_ATTACKS)
                return (worst, (cci + ced) / cost_norm)

            genes, Fv = nsga2(fit, pop=pop, gens=gens, seed=seed, init=seed_population())
            pts = sorted(zip(genes, Fv), key=lambda t: t[1][1])
            out[name] = {}
            for bf in budget_fracs:
                b = bf * total_ci
                ok = [(g, f) for g, f in pts if f[1] * cost_norm <= b + 1e-9]
                if ok:
                    g, _ = min(ok, key=lambda t: (t[1][0], t[1][1]))
                    X, Hp, cci, ced = apply_policy(P, H, *fix(g))
                    ev = full_eval(P, H, X, Hp, sp_, FAST_ATTACKS, seed)
                    out[name][bf] = {"worst_hits1": ev["_worst_hits1"],
                                     "info_bits": ev["_max_info_bits"], "cost": cci + ced}
                else:
                    ev = full_eval(P, H, P.X0, H, sp_, FAST_ATTACKS, seed)
                    out[name][bf] = {"worst_hits1": ev["_worst_hits1"],
                                     "info_bits": ev["_max_info_bits"], "cost": 0}
    finally:
        P.set_ranking(prev_rank)
    return out


ABL_PRIMARY_VARIANTS = ("no_edges", "suppress_only", "coarsen_only", "rank_random", "rank_volume", "rank_pmi")
ABL_PRIMARY_BUDGETS = (0.20, 0.40)


def _ablation_pvalues(runs, budget_fracs, primary_budgets=ABL_PRIMARY_BUDGETS,
                      primary_variants=ABL_PRIMARY_VARIANTS):
    """Paired Wilcoxon of each variant against full. Holm acts only on the PRIMARY family
    (primary_variants x primary_budgets); the remaining p are raw and descriptive. A family of 50 tests at
    n = 10 cannot reach significance after Holm (2/2^10 * 50 = 0.098)."""
    names = list(runs[0])
    raw_all, raw_primary = {}, {}
    for bf in budget_fracs:
        base = [r["full"][bf]["worst_hits1"] for r in runs]
        for nm in names:
            if nm == "full":
                continue
            v = [r[nm][bf]["worst_hits1"] for r in runs]
            if np.allclose(base, v):
                continue
            try:
                p = float(wilcoxon(base, v).pvalue)
            except ValueError:
                continue
            raw_all[f"{bf}:{nm}"] = p
            if bf in primary_budgets and nm in primary_variants:
                raw_primary[f"{bf}:{nm}"] = p
    return raw_all, (holm(raw_primary) if raw_primary else {})


def aggregate_ablation(runs: list[dict], budget_fracs) -> dict:
    """Mean +- 95% CI of worst Hits@1 over seeds; p against full: Holm (primary, mark h)
    or raw p (descriptive, mark r). n = number of seeds."""
    names = list(runs[0])
    n = len(runs)
    raw_all, adj = _ablation_pvalues(runs, budget_fracs)
    print(f"\nAblation (seeds: {n}; minimum p = {2 / 2 ** n:.4f}; primary Holm family: "
          f"{len(adj)} tests): worst Hits@1, lower = better for the defence")
    print(f"{'variant':>20} " + " ".join(f"{'b=' + format(bf, '.2f'):>22}" for bf in budget_fracs))
    for nm in names:
        cells = []
        for bf in budget_fracs:
            a, c = mean_ci([r[nm][bf]["worst_hits1"] for r in runs])
            k = f"{bf}:{nm}"
            tag = (f" h={adj[k]:.3f}" if k in adj else (f" r={raw_all[k]:.3f}" if k in raw_all else ""))
            cells.append(f"{a:.3f}±{c:.3f}{tag}")
        print(f"{nm:>20} " + " ".join(f"{c:>22}" for c in cells))
    return adj


def run_ablation_only(save_dir: str = "results", seeds=range(3, 10), data_dir: str | None = None,
                      mirror_dir: str | None = None):
    """Completes the ablation for the given seeds WITHOUT recomputing the main experiment.
    The settings (population, generations, budgets, scope, ranking) are taken from
    results/partial.pkl. After each seed partial.pkl is updated (a re-run
    continues from where it stopped)."""
    import pickle
    _restore_from_mirror(save_dir, mirror_dir)
    pp = os.path.join(save_dir, "partial.pkl")
    if not os.path.exists(pp):
        raise FileNotFoundError(f"{pp} not found. Run the main experiment first (mode='main') "
                                "or set CONFIG['drive']=True to restore progress from Google Drive.")
    with open(pp, "rb") as f:
        d = pickle.load(f)
    sig = d.get("sig") or {}
    for k in ("pop", "gens", "budgets", "scope", "rank"):
        if k not in sig:
            raise RuntimeError(f"partial.pkl has no settings ('{k}'); run the main experiment according to CONFIG.")
    abl_seeds = list(d.get("abl_seeds", range(len(d["abls"]))))
    _sync_to_mirror(save_dir, mirror_dir, only_partial=True)      # immediately back up the main results to Drive
    dd = find_data_dir(data_dir) or ensure_dataset(CONFIG["dataset_dir"])
    budgets = tuple(sig["budgets"])[1:]
    print(f"[ablation_only] seeds {abl_seeds} already done; computing {[s for s in seeds if s not in abl_seeds]}")
    for s in seeds:
        if s in abl_seeds:
            continue
        t0 = time.time()
        P, H, truth = build_dataset(dd, s)
        P.set_scope(truth, sig["scope"])
        P.set_ranking(sig["rank"], s)
        ab = run_ablation(P, H, truth, s, budgets, max(12, sig["pop"] // 2), max(6, sig["gens"] // 2),
                          rank_kind=sig["rank"])
        d["abls"].append(ab)
        abl_seeds.append(s)
        d["abl_seeds"] = abl_seeds
        with open(pp + ".tmp", "wb") as f:
            pickle.dump(d, f)
        os.replace(pp + ".tmp", pp)
        _sync_to_mirror(save_dir, mirror_dir, only_partial=True)
        print(f"  ablation seed {s}: {time.time() - t0:.0f} s  [saved]")
    adj = aggregate_ablation(d["abls"], budgets)
    export_tables(save_dir)
    _sync_to_mirror(save_dir, mirror_dir)
    return d["abls"], adj


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_results(results: list[dict], budget_fracs, out_dir: str = "figures") -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    labels = {"nsga": "NSGA-II (PMI)", "random": "random suppression",
              "pmi_global": "global PMI greedy", "density_greedy": "density-greedy"}
    bf = list(budget_fracs)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, lab in labels.items():
        for j, key in enumerate(("_worst_hits1", "_max_info_bits")):
            ms = [mean_ci([r["budgets"][b][m][key] for r in results]) for b in bf]
            ax[j].errorbar(bf, [a for a, _ in ms], yerr=[0 if np.isnan(c) else c for _, c in ms],
                           marker="o", capsize=3, label=lab)
    b0 = mean_ci([r["base"]["_worst_hits1"] for r in results])[0]
    ax[0].axhline(b0, ls=":", c="gray", label="no defence")
    ax[0].set(xlabel="budget (share of check-ins)", ylabel="worst-case Hits@1", title="Attack success")
    ax[1].set(xlabel="budget (share of check-ins)", ylabel="bits about identity",
              title="Information leakage")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out_dir, "budget_curves.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    for i, r in enumerate(results):
        c = [f[1] for _, f in r["front"]]
        h = [f[0] for _, f in r["front"]]
        ax.step(c, h, where="post", alpha=0.35, c="C0", label="NSGA-II front (each repetition)" if i == 0 else None)
    ax.set(xlabel="Normalised cost C(π)/(T + |E|)", ylabel="worst-case Hits@1 (fast attackers)",
           title="Pareto front")
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out_dir, "pareto_fronts.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    paths.append(p)
    return paths


def _restore_from_mirror(out_dir: str, mirror: str | None):
    """New Colab session: if there is no local partial.pkl but there is one on Drive, restore it."""
    import shutil
    if not mirror:
        return
    src, dst = os.path.join(mirror, "partial.pkl"), os.path.join(out_dir, "partial.pkl")
    if os.path.exists(src) and not os.path.exists(dst):
        os.makedirs(out_dir, exist_ok=True)
        for fn in ("partial.pkl", "run_info.json", "holdout.pkl", "holdout_gnn.pkl", "revision.pkl"):
            if os.path.exists(os.path.join(mirror, fn)):
                shutil.copy2(os.path.join(mirror, fn), os.path.join(out_dir, fn))
        print(f"[mirror] restored saved progress from {mirror}")


def _sync_to_mirror(out_dir: str, mirror: str | None, only_partial: bool = False):
    """Copies the results to Drive (after each seed only partial.pkl; everything at the end)."""
    import shutil
    if not mirror:
        return
    try:
        os.makedirs(mirror, exist_ok=True)
        if only_partial:
            shutil.copy2(os.path.join(out_dir, "partial.pkl"), os.path.join(mirror, "partial.pkl"))
        else:
            shutil.copytree(out_dir, mirror, dirs_exist_ok=True)
    except Exception as e:
        print(f"[mirror] could not copy ({type(e).__name__}: {e})")


def _safe(fn, *a, **k):
    """An error in reporting must not lose an hour of computation."""
    import traceback
    try:
        return fn(*a, **k)
    except Exception:
        traceback.print_exc()
        print(f"!!! {fn.__name__} failed; the raw results are saved, see report_from_partial().")
        return None


def report_from_partial(save_dir: str = "results", out_dir: str | None = None):
    """Restores all tables and figures from the saved partial.pkl without recomputation."""
    import pickle
    with open(os.path.join(save_dir, "partial.pkl"), "rb") as f:
        d = pickle.load(f)
    results, gbs, abls = d["results"], d["gbs"], d["abls"]
    bfs = tuple(results[0]["budgets"])
    out = {"results": results, "main": _safe(aggregate, results, bfs)}
    if gbs:
        out["graph_baselines"] = _safe(aggregate_graph_baselines, gbs)
    if abls:
        out["ablation"] = _safe(aggregate_ablation, abls, bfs[1:])
    _safe(lambda: print("Figures:", plot_results(results, bfs, out_dir or os.path.join(save_dir, "figures"))))
    return out


_PAR_JOB = None


def _par_init():
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    os.environ["OMP_NUM_THREADS"] = "1"


def _par_run(s):
    return _PAR_JOB(s)


def run_experiment(data_dir: str, seeds=range(10),
                   budget_fracs=(0.05, 0.10, 0.20, 0.40, 0.60, 0.80),
                   pop=60, gens=30, ablation=False, graph_baselines=True,
                   out_dir: str | None = "figures", scope: str = "linked",
                   rank_kind: str = "pmi_density", ablation_seeds: int | None = None,
                   gnn_budgets=(0.10, 0.20, 0.40), save_dir: str | None = None,
                   resume: bool = True, mirror_dir: str | None = None, **kw):
    """Full experiment. After EVERY seed the raw results are written to
    save_dir/partial.pkl. Returns a dictionary of raw results and aggregates."""
    import pickle
    load_kw = {k: v for k, v in kw.items()
               if k in ("grid_deg", "parent_factor", "max_checkins_per_platform")}
    use_gnn = kw.get("use_gnn", True)
    results, gbs, abls, done, abl_seeds = [], [], [], [], []
    sig = {"pop": pop, "gens": gens, "budgets": list(budget_fracs), "scope": scope, "rank": rank_kind,
           "gnn": bool(use_gnn), "gnn_budgets": list(gnn_budgets) if gnn_budgets else None,
           "ablation": bool(ablation), "ablation_seeds": ablation_seeds, "graph_baselines": bool(graph_baselines),
           "max_checkins": int(load_kw.get("max_checkins_per_platform") or MAX_CHECKINS),
           "load_kw": {k: v for k, v in sorted(load_kw.items())}}
    pp = os.path.join(save_dir, "partial.pkl") if save_dir else None
    if pp and resume and os.path.exists(pp):
        with open(pp, "rb") as f:
            d0 = pickle.load(f)
        if d0.get("sig") == sig:
            results, gbs, abls = d0["results"], d0["gbs"], d0["abls"]
            abl_seeds = list(d0.get("abl_seeds", range(len(abls))))
            done = list(d0.get("seeds_done", range(len(results))))
            print(f"[resume] found saved seeds {done}; continuing with the next one")
        else:
            print("[resume] the saved run had different settings, starting from scratch (the old copy is not changed "
                  "until the first seed finishes)")
    workers = int(kw.get("workers", 1) or 1)
    pending = [s for s in seeds if s not in done]
    # which seeds compute the ablation (the first ablation_seeds in the order of seeds; those already computed are not repeated)
    abl_target = set(seeds if ablation_seeds is None else list(seeds)[:ablation_seeds]) if ablation else set()

    def _job(s):
        t0 = time.time()
        P, H, truth = build_dataset(data_dir, s, **load_kw)
        r = run_seed(P, H, truth, s, budget_fracs, pop, gens, use_gnn=use_gnn, scope=scope,
                     rank_kind=rank_kind, gnn_budgets=gnn_budgets)
        blank = int((P.X0[P.scope_idx].sum(1) == 0).sum())
        info = (f"  [seed {s}] protection scope '{scope}': {len(P.scope_idx)} accounts, "
                f"{int(P.X0[P.scope_idx].sum())} check-ins; empty profiles: {blank}")
        g = run_graph_baselines(P, H, truth, s, use_gnn=use_gnn) if graph_baselines else None
        ab = None
        if s in abl_target and s not in abl_seeds:
            ab = run_ablation(P, H, truth, s, tuple(budget_fracs)[1:], max(12, pop // 2),
                              max(6, gens // 2), rank_kind=rank_kind)
        return s, r, g, ab, info, time.time() - t0

    def _store(res):
        s, r, g, ab, info, dt = res
        print(info)
        results.append(r)
        if g is not None:
            gbs.append(g)
        if ab is not None:
            abls.append(ab)
            abl_seeds.append(s)
        done.append(s)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            with open(pp, "wb") as f:
                pickle.dump({"results": results, "gbs": gbs, "abls": abls, "seeds_done": done,
                             "abl_seeds": abl_seeds, "sig": sig}, f)
            _sync_to_mirror(save_dir, mirror_dir, only_partial=True)
        print(f"  seed {s}: {dt:.0f} s" + (f"  [saved to {save_dir}/partial.pkl]" if save_dir else ""))

    if workers > 1 and len(pending) > 1:
        import multiprocessing as mp
        print(f"[parallel] processes: {min(workers, len(pending))}, seeds: {len(pending)}")
        try:
            ctx = mp.get_context("fork")
            global _PAR_JOB
            _PAR_JOB = _job
            with ctx.Pool(min(workers, len(pending)), initializer=_par_init) as pool:
                for res in pool.imap_unordered(_par_run, pending):
                    _store(res)
            pending = []
        except Exception as e:          # fallback: sequentially what did not finish
            print(f"[parallel] error ({type(e).__name__}: {e}); will finish sequentially")
            pending = [s for s in pending if s not in done]
    for s in pending:
        _store(_job(s))
    out = {"results": results, "main": _safe(aggregate, results, budget_fracs)}
    if gbs:
        out["graph_baselines"] = _safe(aggregate_graph_baselines, gbs)
    if abls:
        out["ablation"] = _safe(aggregate_ablation, abls, tuple(budget_fracs)[1:])
    if out_dir:
        _safe(lambda: print("Figures:", plot_results(results, budget_fracs, out_dir)))
    return out


# ===========================================================================
# 7. SELF-CHECK ON SYNTHETIC DATA
# ===========================================================================
def _synthetic(seed, n=250, grid=20, k=50):
    rng = np.random.default_rng(seed)
    r = random.Random(seed)
    V = grid * grid
    popular = rng.choice(V, 25, replace=False)
    accs, X = [], np.zeros((2 * n, V), dtype=np.float32)
    H = nx.Graph()
    for o in range(n):
        personal = rng.choice(V, 6, replace=False)
        for j, p in enumerate(("tw", "fs")):
            a = f"Acc_linked{o}_{p}"
            accs.append(a)
            H.add_node(a)
            for _ in range(k):
                c = rng.choice(personal) if rng.random() < 0.6 else rng.choice(popular)
                X[2 * o + j, c] += 1
    for p in ("tw", "fs"):
        for _ in range(2 * n):
            i, j = r.sample(range(n), 2)
            H.add_edge(f"Acc_linked{i}_{p}", f"Acc_linked{j}_{p}")
    parent_of = np.array([(c // grid // 2) * grid + (c % grid) // 2 for c in range(V)])
    truth = [(f"Acc_linked{o}_tw", f"Acc_linked{o}_fs") for o in range(n)]
    return Profiles(accs, X, parent_of), H, truth


def selfcheck(seeds=2, pop=12, gens=6, out_dir="selfcheck_figures", use_gnn=None):
    use_gnn = HAS_TORCH if use_gnn is None else (use_gnn and HAS_TORCH)
    print(f"torch: {'yes' if HAS_TORCH else 'no'}; GNN attacker: {'enabled' if use_gnn else 'disabled'}")
    budgets = (0.05, 0.10, 0.20)
    res, gbs, abls = [], [], []
    for s in range(seeds):
        P, H, truth = _synthetic(s)
        res.append(run_seed(P, H, truth, s, budgets, pop, gens, max_pairs=300, use_gnn=use_gnn))
        gbs.append(run_graph_baselines(P, H, truth, s, max_pairs=300, use_gnn=use_gnn))
        abls.append(run_ablation(P, H, truth, s, budgets[1:], pop, gens, max_pairs=300))
    aggregate(res, budgets)
    aggregate_graph_baselines(gbs)
    aggregate_ablation(abls, budgets[1:])
    m = res[0]["budgets"][budgets[-1]]["nsga"]     # protected variant: both hits and misses are present
    k = max((x for x in m if x in FULL_ATTACKS), key=lambda x: m[x]["hits@1"])
    print(f"\nentropy_validity (Spearman H_post ~ hit, attack {k}, budget {budgets[-1]}): "
          f"{entropy_validity(m[k]):.3f}")
    print("Figures:", plot_results(res, budgets, out_dir))
    return res


# ===========================================================================
# 7b. TABLES FOR THE ARTICLE (reads results/partial.pkl, recomputes nothing)
# ===========================================================================
def export_tables(save_dir: str = "results", primary_budgets=(0.10, 0.20, 0.40)) -> str:
    """Ready-made markdown tables for Section 5 and additional paired comparisons.

    The primary (confirmatory) comparisons are fixed IN ADVANCE as a family for the Holm
    correction: [density_greedy vs random, density_greedy vs pmi_global, nsga vs density_greedy]
    x primary_budgets. The remaining contrasts are descriptive: the difference of means with a 95% CI (paired
    t-interval over seeds). With n = 10 the minimum p of the Wilcoxon test is 2/2^10 = 0.002,
    so a large family (>25 tests) cannot give a significant result after Holm."""
    import pickle
    with open(os.path.join(save_dir, "partial.pkl"), "rb") as f:
        d = pickle.load(f)
    R, gbs, abls = d["results"], d["gbs"], d["abls"]
    n = len(R)
    bfs = list(R[0]["budgets"])
    methods = ("density_greedy", "nsga", "random", "pmi_global")
    kinds = [k for k in R[0]["base"] if not k.startswith("_")]
    L = []
    pm = lambda v, d_=3: (lambda m_, c_: f"{m_:.{d_}f} ± {c_:.{d_}f}")(*mean_ci(v))

    L += [f"## Table A. Attackers without defence (n = {n} seeds; mean ± 95% CI)", "",
          "| attacker | Hits@1 | Hits@5 | MRR | bits | anonymity set |", "|---|---|---|---|---|---|"]
    for k in kinds:
        g = lambda key: [r["base"][k][key] for r in R]
        L.append(f"| {k} | {pm(g('hits@1'))} | {pm(g('hits@5'))} | {pm(g('mrr'))} | "
                 f"{pm(g('info_true_bits'), 2)} | {pm(g('anon_set'), 1)} |")
    L.append(f"| **worst-case** | {pm([r['base']['_worst_hits1'] for r in R])} | | | "
             f"{pm([r['base']['_max_info_bits'] for r in R], 2)} | |")

    base_h = np.array([r["base"]["_worst_hits1"] for r in R])
    L += ["", "## Table B. Worst-case Hits@1, relative reduction and bits by budget", "",
          "| budget | method | Hits@1 | reduction vs no defence, % | bits |", "|---|---|---|---|---|"]
    for bf in bfs:
        for m in methods:
            h = np.array([r["budgets"][bf][m]["_worst_hits1"] for r in R])
            b = [r["budgets"][bf][m]["_max_info_bits"] for r in R]
            red = 100 * (1 - h / np.clip(base_h, 1e-9, None))
            L.append(f"| {bf:.2f} | {m} | {pm(h)} | {pm(red, 1)} | {pm(b, 2)} |")

    contrasts = [("density_greedy", "random"), ("density_greedy", "pmi_global"), ("nsga", "density_greedy"),
                 ("nsga", "random"), ("nsga", "pmi_global")]
    primary = {(a, b) for a, b in contrasts[:3]}
    raw = {}
    rows = []
    for bf in bfs:
        for a, b in contrasts:
            x = np.array([r["budgets"][bf][a]["_worst_hits1"] for r in R])
            y = np.array([r["budgets"][bf][b]["_worst_hits1"] for r in R])
            diff = x - y
            try:
                p = float(wilcoxon(x, y).pvalue) if not np.allclose(x, y) else float("nan")
            except ValueError:
                p = float("nan")
            rows.append((bf, a, b, diff, p))
            if (a, b) in primary and bf in primary_budgets and not np.isnan(p):
                raw[f"{bf}:{a}:{b}"] = p
    adj = holm(raw) if raw else {}
    L += ["", f"## Table C. Paired contrasts of Hits@1 (first minus second; negative = first is better; n = {n})", "",
          f"Primary family for Holm: {len(raw)} tests (budgets {list(primary_budgets)}); "
          "for the rest p are raw and descriptive (mark «·»).", "",
          "| budget | contrast | difference ± 95% CI | seeds where the first is better | p (Wilcoxon) | p (Holm, primary) |",
          "|---|---|---|---|---|---|"]
    for bf, a, b, diff, p in rows:
        key = f"{bf}:{a}:{b}"
        ha = f"{adj[key]:.4f}" if key in adj else "·"
        pv = f"{p:.4f}" if not np.isnan(p) else "–"
        L.append(f"| {bf:.2f} | {a} vs {b} | {pm(diff, 3)} | {int((diff < 0).sum())}/{n} | {pv} | {ha} |")

    L += ["", "## Table D. Hypervolume (ref = (1, max budget); higher = better)", "", "| method | hypervolume |", "|---|---|"]
    for m in ("density_greedy", "nsga", "random", "pmi_global"):
        L.append(f"| {m} | {pm([r['hv_grid'][m] for r in R], 4)} |")
    L.append(f"| full NSGA-II front | {pm([r['hv_front'] for r in R], 4)} |")

    gb = [b for b in bfs if all("gnn" in r["budgets"][b][m] for r in R for m in methods)]
    if gb and "gnn" in R[0]["base"]:
        L += ["", "## Table E. External GNN attacker (Hits@1)", "",
              "| budget | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods),
              f"| no defence | " + " | ".join([pm([r["base"]["gnn"]["hits@1"] for r in R])] * len(methods)) + " |"]
        for bf in gb:
            L.append(f"| {bf:.2f} | " + " | ".join(
                pm([r["budgets"][bf][m]["gnn"]["hits@1"] for r in R]) for m in methods) + " |")

    if gbs:
        L += ["", f"## Table F. Graph-only methods (n = {len(gbs)})", "",
              "| method | Cost (changed edges) | worst Hits@1 | bits |", "|---|---|---|---|"]
        for name in gbs[0]:
            L.append(f"| {name} | {pm([g[name]['cost'] for g in gbs], 0)} | "
                     f"{pm([g[name]['worst_hits1'] for g in gbs])} | {pm([g[name]['info_bits'] for g in gbs], 2)} |")

    if abls:
        ab = list(abls[0]["full"])
        raw_ab, adj_ab = _ablation_pvalues(abls, ab)
        L += ["", f"## Table G. Ablation (n = {len(abls)} seeds, minimum p = {2 / 2 ** len(abls):.4f})", "",
              f"Primary Holm family: {len(adj_ab)} tests (variants {list(ABL_PRIMARY_VARIANTS)} at budgets "
              f"{list(ABL_PRIMARY_BUDGETS)}), mark h = p(Holm); r = raw p (descriptive).", "",
              "| variant | " + " | ".join(f"b={b:.2f}" for b in ab) + " |", "|---|" + "---|" * len(ab)]
        for name in abls[0]:
            cells = []
            for b in ab:
                k = f"{b}:{name}"
                tag = (f" (h = {adj_ab[k]:.3f})" if k in adj_ab else (f" (r = {raw_ab[k]:.3f})" if k in raw_ab else ""))
                cells.append(pm([a[name][b]["worst_hits1"] for a in abls]) + tag)
            L.append(f"| {name} | " + " | ".join(cells) + " |")

    # Table H: does a lower posterior entropy really mean a higher probability of a hit.
    # Rows with ties (empty profile -> equal scores, expected hit 1/N) are excluded:
    # they have maximal entropy and a non-zero "expected hit", which distorts the correlation.
    from scipy.stats import rankdata

    def valid(m):
        h, t = np.asarray(m["_H"]), np.asarray(m["_hit"])
        keep = (t == 0) | (t == 1)
        share = float(keep.mean())
        h, t = h[keep], t[keep]
        n1 = float(t.sum())
        n0 = float(len(t) - n1)
        if n1 == 0 or n0 == 0 or np.ptp(h) == 0:
            return float("nan"), float("nan"), share
        rho_ = float(spearmanr(h, t)[0])
        auc_ = float((rankdata(-h)[t == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))   # AUC: lower entropy -> hit
        return rho_, auc_, share

    def fmt(vals, d_=3):
        v = [x for x in vals if not np.isnan(x)]
        return pm(v, d_) if v else "–"

    b20 = min(bfs, key=lambda b: abs(b - 0.20))
    L += ["", f"## Table H. Validity of entropy as a risk measure (n = {n}; rows with ties excluded)", "",
          "ρ: Spearman correlation between the account's H_post and its top-1 hit (expected negative). "
          "AUC: probability that a correctly linked account has a lower entropy than a wrongly linked one "
          "(0.5 = entropy is uninformative, >0.5 = informative).", "",
          f"| attacker | no defence: ρ | AUC | share of rows without ties | NSGA-II {b20:.2f}: ρ | AUC | share |",
          "|---|---|---|---|---|---|---|"]
    for k in kinds:
        a = [valid(r["base"][k]) for r in R]
        b = [valid(r["budgets"][b20]["nsga"][k]) for r in R if k in r["budgets"][b20]["nsga"]]
        L.append(f"| {k} | {fmt([x[0] for x in a])} | {fmt([x[1] for x in a])} | {fmt([x[2] for x in a], 2)} | "
                 f"{fmt([x[0] for x in b])} | {fmt([x[1] for x in b])} | {fmt([x[2] for x in b], 2)} |")

    text = "\n".join(L)
    with open(os.path.join(save_dir, "tables.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"\nSaved: {save_dir}/tables.md")
    return text


# ===========================================================================
# 8. ONE-CLICK RUN OF EVERYTHING (paste the file into one Colab cell and run it)
# ===========================================================================
CONFIG = {
    "preset": "final",          # "smoke" -- check (minutes); "quick" -- 3 seeds; "final" -- 10 seeds for the article
    "download": True,           # download the Twitter-Foursquare dataset if it is missing
    "dataset_dir": "Twitter-Foursquare",   # where to download (relative to the current folder)
    "data_dir": None,           # None -> auto-search/download; or an explicit path to the data folder
    "selfcheck": False,         # check on synthetic data (~6 min with GNN); True only when the code changes
    "rank": "pmi_density",      # how to choose accounts: pmi_density | pmi | random | volume | attack_margin | self_audit
    "scope": "linked",          # "linked" -- accounts with a linked pair are protected; "all" -- all accounts
    "mode": "all_datasets",     # default: all four datasets (see "datasets"); "main" -- one dataset from "data_dir"; "main" -- main experiment (+ H); "ablation_only" -- complete the ablation; "holdout_only" -- H only; "holdout_gnn_only" -- the GNN part of H only; "review_only" -- tables K and L only; "revision_only" -- the revision stage only (tables M-Q); "revision2_only" -- tables T, U; "entropy_diag" -- table S; "all_datasets" -- all datasets from cfg["datasets"] in turn
    "ablation_range": (3, 10),  # seeds for the ablation_only mode (a re-run continues from where it stopped)
    "ablation": True,
    "workers": 1,               # how many seeds to compute in parallel (processes); 1 = sequentially. Set = number of CPU cores
    "ablation_seeds": 10,       # the ablation is computed on the first N seeds (10 = all; set 3 for a faster run)
    "gnn_budgets": (0.10, 0.20, 0.40),   # the GNN is the most expensive: trained only at these budgets (None -> at all)
    "graph_baselines": True,
    "resume": True,             # continue from results/partial.pkl if the settings match
    "out_dir": "results",       # here: partial.pkl, results.pkl, run_info.json, figures/
    "drive": True,              # True: mount Drive; progress is copied to MyDrive/osint_results after each seed and
                                # is RESTORED automatically in a new session (recommended for long runs)
    "mirror_dir": None,         # or any other folder for a copy of the results
    "holdout": True,            # after the main experiment run experiment H (held-out users)
    "diag_sets": None,          # for mode="entropy_diag": a list (name, folder, check-in subsample); None -> data_dir
    "holdout_seeds": 10,        # 10 seeds are needed for confirmation (with 5 significance is unattainable)
    "holdout_budgets": (0.05, 0.10, 0.20, 0.40),
    "max_checkins": 20000,      # size of the check-in subsample per platform
    "datasets": None,           # for mode="all_datasets": a list of names from DATASETS; None = all four
    "fetch": True,              # automatically download and prepare missing datasets (internet required)
    "split": "time",            # split for the semi-synthetic datasets: "time" or "random"
    "datasets_raw": None,       # folder with the raw files (default <datasets_root>/raw)
    "datasets_root": None,      # folder with the datasets (on Drive: /content/drive/MyDrive/osint_datasets)
    "preset_extra": "robust",   # preset for datasets other than Twitter-Foursquare (for it "preset" applies, to pick up finished results)
    "graph": "cooccurrence",     # "social" -- explicit social links from social_edges_*.txt (see prepare_dataset.py)
    "revision": False,          # stage additional robustness checks: open world, user-level bootstrap, calibration, aggregation, ranker
    "review": True,             # tables K (subsample overlap) and L (utility loss)
    "holdout_gnn": True,        # H against the external GNN attacker (torch required; the longest part)
}
PRESETS = {
    "smoke": dict(seeds=1, pop=8, gens=3),
    "quick": dict(seeds=3, pop=24, gens=10),
    "robust": dict(seeds=10, pop=24, gens=10),   # for additional datasets: 10 seeds, a lighter NSGA-II
    "final": dict(seeds=10, pop=40, gens=20),
    "full":  dict(seeds=10, pop=60, gens=30),
}

DATASET_REPO = "https://github.com/whd14/SIMP.git"
DATASET_SUBDIR = ("Datasets", "Twitter-Foursquare")
DATASET_RAW = tuple(f"https://raw.githubusercontent.com/whd14/SIMP/{br}/Datasets/Twitter-Foursquare/"
                    for br in ("master", "main"))


def _has_data(d) -> bool:
    return bool(d) and os.path.isfile(os.path.join(d, "tt_data.txt")) and \
        os.path.isfile(os.path.join(d, "fs_data.txt"))


def ensure_dataset(target: str = "Twitter-Foursquare", repo: str = DATASET_REPO,
                   subdir=DATASET_SUBDIR, raw_bases=DATASET_RAW, force: bool = False) -> str:
    """Ensures that tt_data.txt and fs_data.txt are present in the target folder.
    1) git clone --depth 1 (as in your notebook), 2) fallback: direct download of the files."""
    import shutil
    import subprocess
    import tempfile
    import urllib.request
    if not force and _has_data(target):
        print(f"[data] already present: {target}")
        return target
    tmp = tempfile.mkdtemp()
    try:
        try:
            print(f"[data] git clone {repo} ...")
            subprocess.run(["git", "clone", "--depth", "1", "-q", repo, os.path.join(tmp, "repo")],
                           check=True, timeout=600)
            src = os.path.join(tmp, "repo", *subdir)
            if os.path.isdir(target):
                shutil.rmtree(target)
            shutil.copytree(src, target)
        except Exception as e:
            print(f"[data] git failed ({type(e).__name__}: {e}); trying direct file download")
            os.makedirs(target, exist_ok=True)
            for base in raw_bases:
                try:
                    for name in ("tt_data.txt", "fs_data.txt", "README.md"):
                        urllib.request.urlretrieve(base + name, os.path.join(target, name))
                    if _has_data(target):
                        break
                except Exception as e2:
                    print(f"[data]   {base}: {type(e2).__name__}: {e2}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not _has_data(target):
        raise RuntimeError(f"Could not obtain the data. Download tt_data.txt and fs_data.txt manually into '{target}' "
                           "(repository whd14/SIMP, Datasets/Twitter-Foursquare) and run again.")
    print(f"--- Contents of {target}/ ---")
    for fn in sorted(os.listdir(target)):
        print(f"  {fn}: {os.path.getsize(os.path.join(target, fn))} bytes")
    rd = os.path.join(target, "README.md")
    if os.path.exists(rd):
        print("--- dataset README (take the source reference for the article from here) ---")
        print(open(rd, errors="ignore").read()[:3000])
    return target


def find_data_dir(hint: str | None = None) -> str | None:
    """Looks for the directory that contains both tt_data.txt and fs_data.txt."""
    for d in (hint, "Twitter-Foursquare", "/content/Twitter-Foursquare", "/content", ".",
              "/content/drive/MyDrive/Twitter-Foursquare"):
        if _has_data(d):
            return d
    for root in ("/content", os.getcwd()):
        for dp, dn, _ in os.walk(root):
            if dp.count(os.sep) - root.count(os.sep) > 3:
                dn[:] = []
                continue
            if _has_data(dp):
                return dp
    return None


def save_run_info(cfg: dict, pr: dict, data_dir: str, out_dir: str):
    """Records library versions, settings and data checksums (for the reproducibility section)."""
    import hashlib
    import json
    import platform
    import sys
    import networkx, scipy, sklearn
    files = {}
    for fn in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, fn)
        if os.path.isfile(p) and fn.endswith((".txt", ".md")):
            files[fn] = {"bytes": os.path.getsize(p), "md5": hashlib.md5(open(p, "rb").read()).hexdigest()}
    info = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__, "networkx": networkx.__version__,
            "sklearn": sklearn.__version__, "torch": torch.__version__ if HAS_TORCH else None,
            "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "preset_params": pr, "data_dir": data_dir, "data_files": files}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return info


def _put_table(tables_path, label, md):
    """Replaces (or appends at the end) the section '## Table <label>.' in tables.md; other sections are left untouched."""
    if not os.path.exists(tables_path):
        return
    txt = open(tables_path, encoding="utf-8").read()
    parts = re.split(r"(?m)^(?=## Table )", txt)
    head = f"## Table {label}."
    parts = [p for p in parts if not p.startswith(head)]
    parts = [p.rstrip() + "\n\n" for p in parts if p.strip()]
    parts.append(md.rstrip() + "\n")
    open(tables_path, "w", encoding="utf-8").write("".join(parts))


# ===========================================================================
# 7c. EXPERIMENT H: HELD-OUT USERS + LEARNED RANKER (ML on the defender's side)
#
# Protocol (fixed BEFORE the run):
#   * seed pairs (30%) = the training cohort: vulnerability labels are built on them and
#     the logistic regression is trained; the model does NOT see the test users;
#   * only accounts of the TEST pairs are protected; evaluation on the same test pairs;
#   * all account-selection methods -- at the same edit budget (full hiding
#     of the accounts' check-ins in priority order);
#   * PRIMARY FAMILY: 3 contrasts (ml_ranker vs density, attack_margin, random)
#     x budgets 10/20/40% = 9 tests, paired Wilcoxon + Holm correction.
#     attack_margin is a heuristic of a simulated attack (margin of the 1st match over the 2nd by
#     cosine), it is NOT machine learning. The only learned ranker is ml_ranker.
# ===========================================================================
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HOLDOUT_METHODS = ("ml_ranker", "density", "attack_margin", "volume", "random", "pmi_global")
PRIMARY_BASELINES = ("density", "attack_margin", "random")
PRIMARY_BUDGETS = (0.10, 0.20, 0.40)


def account_features(P):
    """Account features from its profile only (no knowledge of pairs)."""
    X = P.X0
    vol = X.sum(1)
    ncell = (X > 0).sum(1)
    rare = ((X > 0) & (P.df0[None, :] <= 2)).sum(1) / np.clip(ncell, 1, None)
    pa = X / np.clip(vol[:, None], 1, None)
    ent = -np.where(pa > 0, pa * np.log2(np.clip(pa, 1e-12, None)), 0.0).sum(1)
    dens = P.exposure / (vol + 1.0)
    return np.c_[np.log1p(vol), np.log1p(ncell), np.log1p(P.exposure), dens,
                 rare, P.S.max(1), ent, P._attack_margin()]


def vulnerability_labels(P, tw, fs):
    """1 if a simple attack (profile cosine) unambiguously links an account to its pair
    among ALL accounts of the other platform. Returns (labels for tw, labels for fs)."""
    Z = _l2(P.X0)
    plat_tw = P.plat[tw[0]]
    all_fs = np.where(P.plat != plat_tw)[0]
    all_tw = np.where(P.plat == plat_tw)[0]

    def side(src, dst, pool):
        S = Z[src] @ Z[pool].T
        pos = {int(j): k for k, j in enumerate(pool)}
        col = np.array([pos[int(j)] for j in dst])
        true = S[np.arange(len(src)), col]
        S2 = S.copy()
        S2[np.arange(len(src)), col] = -np.inf
        return ((true > S2.max(1)) & (true > 0)).astype(int)
    return side(tw, fs, all_fs), side(fs, tw, all_tw)


def suppress_by_order(P, order, budget):
    """Full hiding of the accounts' check-ins in the given order while the budget allows."""
    X = P.X0.copy()
    left = int(budget)
    for i in order:
        if left <= 0:
            break
        for c in P.order[i]:
            if left <= 0:
                break
            d = min(int(X[i, c]), left)
            if d > 0:
                X[i, c] -= d
                left -= d
    return X


def _holdout_setup(P, H, truth, seed, max_pairs=600, frac_seed=0.3):
    """Shared preparation for the fast and GNN attackers: split, ranker training,
    account selection orders, protection scope = test accounts only."""
    sp_ = make_split(P, truth, max_pairs, frac_seed, seed)
    F = account_features(P)
    ytw, yfs = vulnerability_labels(P, sp_["tw_seed"], sp_["fs_seed"])
    tr_idx = np.concatenate([sp_["tw_seed"], sp_["fs_seed"]])
    ytr = np.concatenate([ytw, yfs])
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
    ok_train = len(np.unique(ytr)) == 2
    if ok_train:
        clf.fit(F[tr_idx], ytr)
    te_idx = np.concatenate([sp_["tw_test"], sp_["fs_test"]])
    vol = P.X0.sum(1)
    p_vul = clf.predict_proba(F[te_idx])[:, 1] if ok_train else np.full(len(te_idx), 0.5)
    ytw_t, yfs_t = vulnerability_labels(P, sp_["tw_test"], sp_["fs_test"])
    yte = np.concatenate([ytw_t, yfs_t])
    dens_te = P.exposure[te_idx] / (vol[te_idx] + 1.0)
    two = len(np.unique(yte)) == 2
    extras = {"coef": (clf[-1].coef_[0].tolist() if ok_train else None),
              "auc_ml": roc_auc_score(yte, p_vul) if two else float("nan"),
              "auc_density": roc_auc_score(yte, dens_te) if two else float("nan"),
              "n_train": int(len(tr_idx)), "pos_rate_train": float(ytr.mean())}
    P.mask = np.zeros(len(P.accounts), bool)
    P.mask[te_idx] = True
    P.scope_idx = np.where(P.mask)[0]
    P.df_scope0 = (P.X0[P.scope_idx] > 0).sum(0)
    total = float(P.X0[P.scope_idx].sum())
    rng = np.random.default_rng(seed)
    margin = P._attack_margin()
    orders = {
        "ml_ranker": te_idx[np.argsort(-(p_vul / (vol[te_idx] + 1.0)))],
        "density": te_idx[np.argsort(-dens_te)],
        "attack_margin": te_idx[np.argsort(-margin[te_idx])],
        "volume": te_idx[np.argsort(-vol[te_idx])],
        "random": rng.permutation(te_idx),
    }
    return sp_, te_idx, orders, total, extras


def run_holdout_seed(P, H, truth, seed, budget_fracs=(0.05, 0.10, 0.20, 0.40),
                     max_pairs=600, frac_seed=0.3):
    sp_, te_idx, orders, total, ex = _holdout_setup(P, H, truth, seed, max_pairs, frac_seed)
    worst = lambda X: max(hits1(attack_scores(k, X, P, H, sp_, seed)) for k in FAST_ATTACKS)
    out = dict(ex, base=worst(P.X0), budgets={})
    for bf in budget_fracs:
        b = int(round(bf * total))
        out["budgets"][bf] = {name: worst(suppress_by_order(P, order, b))
                              for name, order in orders.items()}
        out["budgets"][bf]["pmi_global"] = worst(pmi_global_suppression(P, b))
    return out


def holdout_stats(res, budgets=None):
    """Means ± 95% CI by method and primary contrasts (Wilcoxon + Holm)."""
    budgets = budgets or list(res[0]["budgets"])
    n = len(res)
    st = {"n": n, "base": mean_ci([r["base"] for r in res]),
          "auc_ml": float(np.nanmean([r["auc_ml"] for r in res])),
          "auc_density": float(np.nanmean([r["auc_density"] for r in res])),
          "n_train": res[0]["n_train"], "means": {}, "contrasts": {}}
    for bf in budgets:
        st["means"][bf] = {m: mean_ci([r["budgets"][bf][m] for r in res]) for m in HOLDOUT_METHODS}
    raw = {}
    for bf in PRIMARY_BUDGETS:
        if bf not in res[0]["budgets"]:
            continue
        for bl in PRIMARY_BASELINES:
            d = np.array([r["budgets"][bf]["ml_ranker"] - r["budgets"][bf][bl] for r in res])
            try:
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                p = 1.0
            raw[(bf, bl)] = {"p": p, "diff": float(d.mean()), "ci": mean_ci(d)[1], "wins": int((d < 0).sum())}
    hp = holm({k: v["p"] for k, v in raw.items()})
    for k, v in raw.items():
        v["p_holm"] = hp[k]
    st["contrasts"] = raw
    st["min_p"] = 2 / 2 ** n
    return st


def holdout_markdown(st):
    pm = lambda t, d_=3: f"{t[0]:.{d_}f} ± {t[1]:.{d_}f}"
    L = [f"## Table I. Experiment H: held-out users, learned ranker (n = {st['n']} seeds)", "",
         f"No defence (test users), worst-case Hits@1: {pm(st['base'])}. "
         f"AUC of vulnerability prediction on held-out users: learned {st['auc_ml']:.3f}, "
         f"density {st['auc_density']:.3f}; training accounts: {st['n_train']}.", "",
         "| budget | ml_ranker | density | attack_margin | volume | random | pmi_global |",
         "|---|---|---|---|---|---|---|"]
    for bf, row in st["means"].items():
        L.append(f"| {int(round(bf * 100))}% | " + " | ".join(pm(row[m]) for m in HOLDOUT_METHODS) + " |")
    L += ["", f"Primary contrasts (ml_ranker − baseline; negative = ML better), paired Wilcoxon, "
              f"Holm correction over {len(st['contrasts'])} tests; smallest attainable p = {st['min_p']:.4f}:", "",
          "| budget | baseline | difference ± 95% CI | ML better in seeds | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for (bf, bl), v in st["contrasts"].items():
        L.append(f"| {int(round(bf * 100))}% | {bl} | {v['diff']:+.3f} ± {v['ci']:.3f} | "
                 f"{v['wins']}/{st['n']} | {v['p']:.3f} | {v['p_holm']:.3f} |")
    return "\n".join(L) + "\n"


def run_holdout_stage(builder, seeds, budgets=(0.05, 0.10, 0.20, 0.40), out_dir="results",
                      mirror=None, resume=True):
    """builder(seed) -> (P, H, truth). The result of each seed is saved to out_dir/holdout.pkl."""
    import pickle
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "holdout.pkl")
    sig = {"budgets": list(budgets), "version": 1}
    res, done = [], []
    if resume and os.path.exists(path):
        d0 = pickle.load(open(path, "rb"))
        if d0.get("sig") == sig:
            res, done = d0["res"], d0["done"]
            print(f"[holdout] found saved seeds {done}; continuing")
    for s in seeds:
        if s in done:
            continue
        t0 = time.time()
        P, H, truth = builder(s)
        res.append(run_holdout_seed(P, H, truth, s, budgets))
        done.append(s)
        pickle.dump({"res": res, "done": done, "sig": sig}, open(path, "wb"))
        if mirror:
            try:
                import shutil
                os.makedirs(mirror, exist_ok=True)
                shutil.copy2(path, os.path.join(mirror, "holdout.pkl"))
            except Exception as e:
                print(f"[mirror] holdout.pkl was not copied ({type(e).__name__})")
        r = res[-1]
        print(f"  [holdout seed {s}] base={r['base']:.3f}  AUC(ml)={r['auc_ml']:.3f}  "
              f"AUC(dens)={r['auc_density']:.3f}  {time.time() - t0:.0f} c")
    st = holdout_stats(res, budgets)
    md = holdout_markdown(st)
    print("\n" + md)
    with open(os.path.join(out_dir, "holdout_tables.md"), "w", encoding="utf-8") as f:
        f.write(md)
    _put_table(os.path.join(out_dir, "tables.md"), "I", md)
    return {"res": res, "stats": st}



# ---------------------------------------------------------------------------
# Experiment H with an EXTERNAL GNN attacker (the same _scores_gnn as in the main experiment).
# Secondary family, fixed before the run: 3 contrasts (ml_ranker vs density, attack_margin,
# random) x budgets 10/20/40% = 9 tests, Wilcoxon + Holm.
# ---------------------------------------------------------------------------
HOLDOUT_GNN_METHODS = ("ml_ranker", "density", "attack_margin", "random")
HOLDOUT_GNN_BUDGETS = (0.10, 0.20, 0.40)


def run_holdout_gnn_seed(P, H, truth, seed, budgets=HOLDOUT_GNN_BUDGETS, max_pairs=600, frac_seed=0.3):
    sp_, te_idx, orders, total, _ = _holdout_setup(P, H, truth, seed, max_pairs, frac_seed)
    g = lambda X: hits1(attack_scores("gnn", X, P, H, sp_, seed))
    out = {"base": g(P.X0), "budgets": {}}
    for bf in budgets:
        b = int(round(bf * total))
        out["budgets"][bf] = {m: g(suppress_by_order(P, orders[m], b)) for m in HOLDOUT_GNN_METHODS}
    return out


def holdout_gnn_stats(res):
    budgets = list(res[0]["budgets"])
    n = len(res)
    st = {"n": n, "base": mean_ci([r["base"] for r in res]), "means": {}, "contrasts": {},
          "min_p": 2 / 2 ** n}
    for bf in budgets:
        st["means"][bf] = {m: mean_ci([r["budgets"][bf][m] for r in res]) for m in HOLDOUT_GNN_METHODS}
    raw = {}
    for bf in budgets:
        for bl in ("density", "attack_margin", "random"):
            d = np.array([r["budgets"][bf]["ml_ranker"] - r["budgets"][bf][bl] for r in res])
            try:
                p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            except ValueError:
                p = 1.0
            raw[(bf, bl)] = {"p": p, "diff": float(d.mean()), "ci": mean_ci(d)[1], "wins": int((d < 0).sum())}
    hp = holm({k: v["p"] for k, v in raw.items()})
    for k, v in raw.items():
        v["p_holm"] = hp[k]
    st["contrasts"] = raw
    return st


def holdout_gnn_markdown(st):
    pm = lambda t, d_=3: f"{t[0]:.{d_}f} ± {t[1]:.{d_}f}"
    L = [f"## Table J. Experiment H against the external GNN attacker (Hits@1, n = {st['n']} seeds)", "",
         f"No defence (test users): {pm(st['base'])}.", "",
         "| budget | ml_ranker | density | attack_margin | random |", "|---|---|---|---|---|"]
    for bf, row in st["means"].items():
        L.append(f"| {int(round(bf * 100))}% | " + " | ".join(pm(row[m]) for m in HOLDOUT_GNN_METHODS) + " |")
    L += ["", f"Contrasts (ml_ranker − baseline; negative = ML better), paired Wilcoxon, Holm correction over "
              f"{len(st['contrasts'])} tests; smallest attainable p = {st['min_p']:.4f}:", "",
          "| budget | baseline | difference ± 95% CI | ML better in seeds | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for (bf, bl), v in st["contrasts"].items():
        L.append(f"| {int(round(bf * 100))}% | {bl} | {v['diff']:+.3f} ± {v['ci']:.3f} | "
                 f"{v['wins']}/{st['n']} | {v['p']:.3f} | {v['p_holm']:.3f} |")
    return "\n".join(L) + "\n"


def run_holdout_gnn_stage(builder, seeds, out_dir="results", mirror=None, resume=True):
    import pickle, shutil
    if not HAS_TORCH:
        print("[holdout-gnn] torch is unavailable: the GNN part is skipped")
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "holdout_gnn.pkl")
    sig = {"budgets": list(HOLDOUT_GNN_BUDGETS), "methods": list(HOLDOUT_GNN_METHODS), "version": 1}
    res, done = [], []
    if resume and os.path.exists(path):
        d0 = pickle.load(open(path, "rb"))
        if d0.get("sig") == sig:
            res, done = d0["res"], d0["done"]
            print(f"[holdout-gnn] found saved seeds {done}; continuing")
    for s in seeds:
        if s in done:
            continue
        t0 = time.time()
        P, H, truth = builder(s)
        res.append(run_holdout_gnn_seed(P, H, truth, s))
        done.append(s)
        pickle.dump({"res": res, "done": done, "sig": sig}, open(path, "wb"))
        if mirror:
            try:
                os.makedirs(mirror, exist_ok=True)
                shutil.copy2(path, os.path.join(mirror, "holdout_gnn.pkl"))
            except Exception as e:
                print(f"[mirror] holdout_gnn.pkl was not copied ({type(e).__name__})")
        r = res[-1]
        print(f"  [holdout-gnn seed {s}] base={r['base']:.3f}  ml@20%={r['budgets'][0.20]['ml_ranker']:.3f}  "
              f"density@20%={r['budgets'][0.20]['density']:.3f}  {time.time() - t0:.0f} c")
    st = holdout_gnn_stats(res)
    md = holdout_gnn_markdown(st)
    print("\n" + md)
    with open(os.path.join(out_dir, "holdout_gnn_tables.md"), "w", encoding="utf-8") as f:
        f.write(md)
    _put_table(os.path.join(out_dir, "tables.md"), "J", md)
    return {"res": res, "stats": st}


# ---------------------------------------------------------------------------
# Additional checks: (K) overlap of subsamples between repetitions; (L) what exactly the user loses.
# ---------------------------------------------------------------------------
def _jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else float("nan")


def subsample_overlap(directory, seeds, max_total=None):
    """Reproduces the same check-in subsample as build_dataset (the same rng and call order),
    and computes the pairwise Jaccard similarity between repetitions."""
    max_total = max_total or MAX_CHECKINS
    tw0 = _read_trajectory_file(os.path.join(directory, "tt_data.txt"))
    fs0 = _read_trajectory_file(os.path.join(directory, "fs_data.txt"))
    n_tw = sum(len(v) for v in tw0.values())
    n_fs = sum(len(v) for v in fs0.values())
    sets = {"Twitter check-ins": [], "Foursquare check-ins": [], "Twitter accounts": [],
            "Foursquare accounts": [], "verified pairs": []}
    for sd in seeds:
        rng = random.Random(sd)
        tw = _subsample(tw0, max_total, rng)
        fs = _subsample(fs0, max_total, rng)
        sets["Twitter check-ins"].append({(u, *r) for u, rs in tw.items() for r in rs})
        sets["Foursquare check-ins"].append({(u, *r) for u, rs in fs.items() for r in rs})
        sets["Twitter accounts"].append(set(tw))
        sets["Foursquare accounts"].append(set(fs))
        sets["verified pairs"].append(set(tw) & set(fs))
    out = {"n_total": {"Twitter": n_tw, "Foursquare": n_fs}, "max_total": max_total, "rows": {}}
    for name, lst in sets.items():
        js = [_jaccard(lst[i], lst[j]) for i in range(len(lst)) for j in range(i + 1, len(lst))]
        out["rows"][name] = {"per_seed": float(np.mean([len(x) for x in lst])),
                             "union": len(set().union(*lst)), "jac_mean": float(np.mean(js)),
                             "jac_min": float(np.min(js)), "jac_max": float(np.max(js))}
    return out


def utility_stats(directory, seeds, budgets=(0.10, 0.20, 0.40)):
    """What the user loses under density-based selection: the share of fully hidden accounts in the protection
    scope and their activity (median check-ins) compared with all accounts in the scope."""
    res = {bf: {"hidden_share": [], "med_hidden": [], "med_scope": []} for bf in budgets}
    for sd in seeds:
        P, H, truth = build_dataset(directory, sd)
        P.set_scope(truth, "linked")
        sc = P.scope_idx
        vol = P.X0.sum(1)
        order = sc[np.argsort(-(P.exposure[sc] / (vol[sc] + 1.0)))]
        total = float(P.X0[sc].sum())
        for bf in budgets:
            X = suppress_by_order(P, order, int(round(bf * total)))
            hid = [i for i in sc if vol[i] > 0 and X[i].sum() == 0]
            res[bf]["hidden_share"].append(len(hid) / len(sc))
            res[bf]["med_hidden"].append(float(np.median(vol[hid])) if hid else float("nan"))
            res[bf]["med_scope"].append(float(np.median(vol[sc])))
    return res


def review_markdown(ov, ut, n_seeds):
    L = [f"## Table K. Overlap of subsamples between {n_seeds} repetitions (Jaccard similarity over pairs of repetitions)", "",
         f"Files: Twitter {ov['n_total']['Twitter']} check-ins, Foursquare {ov['n_total']['Foursquare']}; "
         f"in each repetition {ov['max_total']} check-ins per platform were drawn at random (without replacement). "
         "The expected overlap of two independent samples of share p equals p/(2−p).", "",
         "| object | in one subsample (mean) | distinct across all repetitions | Jaccard, mean | min–max |",
         "|---|---|---|---|---|"]
    for name, r in ov["rows"].items():
        L.append(f"| {name} | {r['per_seed']:.0f} | {r['union']} | {r['jac_mean']:.2f} | {r['jac_min']:.2f}–{r['jac_max']:.2f} |")
    L += ["", f"## Table L. What the user loses: density-based selection (n = {n_seeds} seeds)", "",
          "| budget | share of fully hidden accounts in the scope | median check-ins in hidden accounts | median check-ins in all accounts of the scope |",
          "|---|---|---|---|"]
    for bf, r in ut.items():
        L.append(f"| {int(round(bf * 100))}% | {np.mean(r['hidden_share']) * 100:.1f}% ± {mean_ci(r['hidden_share'])[1] * 100:.1f} | "
                 f"{np.nanmean(r['med_hidden']):.1f} | {np.mean(r['med_scope']):.1f} |")
    return "\n".join(L) + "\n"


def run_review_stage(directory, seeds, out_dir="results"):
    seeds = list(seeds)
    ov = subsample_overlap(directory, seeds)
    ut = utility_stats(directory, seeds)
    md = review_markdown(ov, ut, len(seeds))
    print("\n" + md)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "review_tables.md"), "w", encoding="utf-8") as f:
        f.write(md)
    parts = md.split("## Table L.")
    _put_table(os.path.join(out_dir, "tables.md"), "K", parts[0])
    _put_table(os.path.join(out_dir, "tables.md"), "L", "## Table L." + parts[1])
    return {"overlap": ov, "utility": ut}


# ---------------------------------------------------------------------------
# REVISION STAGE: additional robustness checks (open world, user-level bootstrap, calibration, aggregation, ranker).
#   M  open world: candidates = all Foursquare accounts (including unlinked ones);
#   N  user-level bootstrap for the key contrasts (main experiment and experiment H);
#   O  sensitivity of bits to the way the scaling parameter is calibrated;
#   P  sensitivity of the conclusions to the way PMI contributions are aggregated;
#   Q  ranker: contribution of features (coefficients) and comparison with another model.
# The result of each seed is saved to revision.pkl (can be interrupted and resumed).
# ---------------------------------------------------------------------------
from sklearn.ensemble import GradientBoostingClassifier

REV_BUDGETS = (0.10, 0.20, 0.40)
REV_ATT = tuple(FAST_ATTACKS)


def _row_metrics(S):
    """Hits@1, Hits@5 and mean reciprocal rank for each row (with tie resolution)."""
    n_gt, n_eq = _tie_counts(S)
    h1 = (n_gt == 0) / n_eq
    h5 = np.clip((5 - n_gt) / n_eq, 0.0, 1.0)
    rr = 1.0 / (n_gt + (n_eq + 1) / 2.0)
    return h1, h5, rr


def extend_candidates(P, truth, sp_):
    """Open world: all Foursquare accounts without a verified pair in the sample are added to the
    test Foursquare candidates (negative candidates). The seed anchors are not among the candidates."""
    linked = {P.idx[b] for a, b in truth if a in P.idx and b in P.idx}
    plat_fs = P.plat[sp_["fs_test"][0]]
    extra = np.array([i for i in range(len(P.accounts)) if P.plat[i] == plat_fs and i not in linked], dtype=np.int64)
    sp2 = dict(sp_)
    sp2["fs_test"] = np.concatenate([sp_["fs_test"], extra])
    return sp2, int(len(extra))


def _uids(P, idx):
    return np.array([P.accounts[i].rsplit("_", 1)[0] for i in idx])


def bits_with_T(S, T):
    n, N = S.shape
    Pm = _softmax_rows(S, T)
    p_true = Pm[np.arange(n), np.arange(n)]
    return float(math.log2(N) + np.mean(np.log2(np.clip(p_true, 1e-12, None))))


def bits_crossfit(S, folds=2, seed=0, grid=np.logspace(-3, 0.5, 40)):
    """T is calibrated on one half of the test rows and the bits are computed on the other (and vice versa):
    the ground truth of a row never takes part in tuning its own entropy."""
    n, N = S.shape
    parts = np.array_split(np.random.default_rng(seed).permutation(n), folds)
    tot, cnt = 0.0, 0
    for f in range(folds):
        ev = parts[f]
        fit = np.concatenate([parts[g] for g in range(folds) if g != f])
        best, bt = float("inf"), grid[0]
        for T in grid:
            nll = -np.mean(np.log(np.clip(_softmax_rows(S[fit], T)[np.arange(len(fit)), fit], 1e-12, None)))
            if nll < best:
                best, bt = nll, float(T)
        p_true = _softmax_rows(S[ev], bt)[np.arange(len(ev)), ev]
        tot += float(np.sum(math.log2(N) + np.log2(np.clip(p_true, 1e-12, None))))
        cnt += len(ev)
    return tot / cnt


def exposure_variants(P):
    X = P.X0.astype(np.float64)
    p_c = X.sum(0) / max(X.sum(), 1.0)
    tot_a = np.clip(X.sum(1, keepdims=True), 1, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log2((X / tot_a) / np.clip(p_c, 1e-12, None))
    pos = np.where(X > 0, np.maximum(pmi, 0.0), 0.0)
    sgn = np.where(np.isfinite(pmi) & (X > 0), pmi, 0.0)
    return {
        "main: n·PMI⁺": (X * pos).sum(1),
        "no repeats: PMI⁺ once per cell": ((X > 0) * pos).sum(1),
        "with negative PMI: n·PMI": (X * sgn).sum(1),
        "smoothed repeats: log(1+n)·PMI⁺": (np.log1p(X) * pos).sum(1),
    }


def _worst_fast(P, H, X, sp_, seed):
    return max(hits1(attack_scores(k, X, P, H, sp_, seed)) for k in REV_ATT)


def revision_seed(P, H, truth, seed, with_gnn=True):
    out = {"seed": seed}
    P.set_scope(truth, "linked")
    sp_ = make_split(P, truth, 600, 0.3, seed)
    sp_open, n_extra = extend_candidates(P, truth, sp_)
    total = float(P.X0[P.scope_idx].sum())
    atts = list(REV_ATT) + (["gnn"] if (with_gnn and HAS_TORCH) else [])
    conds = {"none": P.X0}
    for bf in REV_BUDGETS:
        b = int(round(bf * total))
        conds[f"density@{bf}"] = density_greedy_suppression(P, b)
        conds[f"random@{bf}"] = random_suppression(P, b, np.random.default_rng(seed))
        conds[f"pmi@{bf}"] = pmi_global_suppression(P, b)
    # ---- M: open vs closed world; user-level hits for the bootstrap (closed world)
    uid_main = _uids(P, sp_["tw_test"])
    out["n_cand_closed"] = int(len(sp_["fs_test"]))
    out["n_cand_open"] = int(len(sp_open["fs_test"]))
    out["uids_main"] = uid_main
    out["closed"], out["open"], out["hits_main"] = {}, {}, {}
    for cname, X in conds.items():
        out["closed"][cname], out["open"][cname], out["hits_main"][cname] = {}, {}, {}
        for k in atts:
            Sc = attack_scores(k, X, P, H, sp_, seed)
            h1, h5, rr = _row_metrics(Sc)
            out["closed"][cname][k] = (float(h1.mean()), float(h5.mean()), float(rr.mean()))
            out["hits_main"][cname][k] = h1.astype(np.float32)
            So = attack_scores(k, X, P, H, sp_open, seed)
            h1, h5, rr = _row_metrics(So)
            out["open"][cname][k] = (float(h1.mean()), float(h5.mean()), float(rr.mean()))
    # ---- O: sensitivity of bits to the calibration of T (no defence and density@20%)
    sp_seed = dict(sp_, tw_test=sp_["tw_seed"], fs_test=sp_["fs_seed"])
    out["bits"] = {}
    for cname in ("none", "density@0.2"):
        X = conds[cname]
        out["bits"][cname] = {}
        for k in REV_ATT:
            Sc = attack_scores(k, X, P, H, sp_, seed)
            cur = leakage_metrics(Sc)["info_true_bits"]
            cf = bits_crossfit(Sc, 2, seed)
            sd = None
            if k in ("own", "idf", "context"):      # no training: T can be taken from the seed anchors
                Ss = attack_scores(k, X, P, H, sp_seed, seed)
                sd = bits_with_T(Sc, calibrate_temperature(Ss))
            out["bits"][cname][k] = (float(cur), float(cf), None if sd is None else float(sd))
    # ---- P: alternative ways to aggregate PMI contributions
    out["agg"] = {}
    scope = P.scope_idx
    vol = P.X0.sum(1)
    base_rank = None
    for name, E in exposure_variants(P).items():
        dens = E[scope] / (vol[scope] + 1.0)
        order = scope[np.argsort(-dens)]
        if base_rank is None:
            base_rank = set(order[: max(1, len(order) // 5)].tolist())
        top = set(order[: max(1, len(order) // 5)].tolist())
        out["agg"][name] = {"jacc_top20": len(top & base_rank) / len(top | base_rank), "worst": {}}
        for bf in REV_BUDGETS:
            X = suppress_by_order(P, order, int(round(bf * total)))
            out["agg"][name]["worst"][bf] = float(_worst_fast(P, H, X, sp_, seed))
    # ---- Q + bootstrap for H: held-out users
    sp2, te_idx, orders, totH, ex = _holdout_setup(P, H, truth, seed)
    out["coef"] = ex.get("coef")
    F = account_features(P)
    ytw, yfs = vulnerability_labels(P, sp2["tw_seed"], sp2["fs_seed"])
    tr_idx = np.concatenate([sp2["tw_seed"], sp2["fs_seed"]])
    ytr = np.concatenate([ytw, yfs])
    volH = P.X0.sum(1)
    if len(np.unique(ytr)) == 2:
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=seed).fit(F[tr_idx], ytr)
        orders["gbm_ranker"] = te_idx[np.argsort(-(gb.predict_proba(F[te_idx])[:, 1] / (volH[te_idx] + 1.0)))]
    out["uids_H"] = _uids(P, sp2["tw_test"])
    out["hits_H"], out["H_worst"] = {}, {}
    for name in ("ml_ranker", "gbm_ranker", "density", "random"):
        if name not in orders:
            continue
        for bf in REV_BUDGETS:
            X = suppress_by_order(P, orders[name], int(round(bf * totH)))
            key = f"{name}@{bf}"
            out["hits_H"][key] = {}
            for k in REV_ATT:
                out["hits_H"][key][k] = _row_metrics(attack_scores(k, X, P, H, sp2, seed))[0].astype(np.float32)
            out["H_worst"][key] = max(float(v.mean()) for v in out["hits_H"][key].values())
    return out


def user_bootstrap(recs, key_hits, uid_key, cond_a, cond_b, B=2000, seed=0):
    """User-level bootstrap (pairs): users are drawn with replacement from the pooled set of
    verified users of all repetitions; the metric of each repetition (worst-case over the fast
    attackers) is recomputed with weights = the number of times the user was drawn."""
    rng = np.random.default_rng(seed)
    uni = sorted({u for r in recs for u in r[uid_key]})
    ix = {u: i for i, u in enumerate(uni)}
    U = len(uni)
    sidx = [np.array([ix[u] for u in r[uid_key]]) for r in recs]

    def stat(w):
        diffs = []
        for r, si in zip(recs, sidx):
            ww = w[si].astype(float)
            sw = ww.sum()
            if sw == 0:
                continue
            ma = max((ww * r[key_hits][cond_a][k]).sum() / sw for k in REV_ATT)
            mb = max((ww * r[key_hits][cond_b][k]).sum() / sw for k in REV_ATT)
            diffs.append(ma - mb)
        return float(np.mean(diffs))
    point = stat(np.ones(U))
    boots = np.array([stat(np.bincount(rng.integers(0, U, U), minlength=U)) for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi), int(U)


FEATURES = ["log(volume)", "log(number of cells)", "log(exposure)", "density D(a)",
            "share of rare cells", "largest contribution s(a,c)", "profile entropy", "best-match margin"]


def revision_markdown(recs):
    n = len(recs)
    pm = lambda v, d=3: "%.*f ± %.*f" % (d, np.mean(v), d, mean_ci(list(v))[1])
    L = []
    # --- M
    L += [f"## Table M. Closed and open world (n = {n} seeds; mean ± 95% CI)", "",
          f"Closed world: candidates are only the test Foursquare accounts (on average {np.mean([r['n_cand_closed'] for r in recs]):.0f}). "
          f"Open world: all Foursquare accounts without a verified pair are added (on average {np.mean([r['n_cand_open'] for r in recs]):.0f} candidates); "
          "the chance level of Hits@1 = 1/(number of candidates). The figures are worst-case over the fast attackers "
          "(maximum over own, idf, context, linear separately for each metric).", "",
          "| condition | closed Hits@1 | open Hits@1 | open Hits@5 | open MRR | GNN: closed / open Hits@1 |", "|---|---|---|---|---|---|"]
    rl = np.mean([1.0 / r["n_cand_open"] for r in recs])
    for cname in ["none"] + [f"{m}@{bf}" for bf in REV_BUDGETS for m in ("density", "random", "pmi")]:
        w = lambda src, i: [max(r[src][cname][k][i] for k in REV_ATT) for r in recs]
        gnn = ""
        if all("gnn" in r["closed"][cname] for r in recs):
            gnn = pm([r["closed"][cname]["gnn"][0] for r in recs]) + " / " + pm([r["open"][cname]["gnn"][0] for r in recs])
        label = cname.replace("@", " ").replace("none", "no defence")
        L.append(f"| {label} | {pm(w('closed', 0))} | {pm(w('open', 0))} | {pm(w('open', 1))} | {pm(w('open', 2))} | {gnn} |")
    L.append(f"\nChance level of Hits@1 in the open world ≈ {rl:.4f}.\n")
    # --- N
    L += [f"## Table N. User-level bootstrap (2000 resamples; worst-case over the fast attackers)", "",
          "Difference first minus second (negative = the first is better); 95% percentile interval; U = number of distinct users.", "",
          "| comparison | budget | difference | 95% CI (user-level bootstrap) | U |", "|---|---|---|---|---|"]
    for bf in REV_BUDGETS:
        for a, b, lab in (("density", "random", "density-greedy − random"), ("density", "pmi", "density-greedy − global PMI")):
            p, lo, hi, U = user_bootstrap(recs, "hits_main", "uids_main", f"{a}@{bf}", f"{b}@{bf}")
            L.append(f"| {lab} | {int(bf * 100)}% | {p:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {U} |")
    recsH = [r for r in recs if r["hits_H"]]
    for bf in REV_BUDGETS:
        for b, lab in (("density", "learned − density (H)"), ("random", "learned − random (H)")):
            p, lo, hi, U = user_bootstrap(recsH, "hits_H", "uids_H", f"ml_ranker@{bf}", f"{b}@{bf}")
            L.append(f"| {lab} | {int(bf * 100)}% | {p:+.3f} | [{lo:+.3f}; {hi:+.3f}] | {U} |")
    # --- O
    L += ["", "## Table O. Bits about the true identity under different calibrations of the scaling parameter", "",
          "Hits@1, Hits@5 and MRR do not depend on the scaling parameter. «on test» -- as in the main experiment; «from seed anchors» -- "
          "the parameter is fitted on the seed pairs (only for attackers without training); «cross-fit» -- the parameter is fitted on one half of "
          "the test rows and the bits are computed on the other.", "",
          "| condition | attacker | on test | from seed anchors | cross-fit |", "|---|---|---|---|---|"]
    for cname, lab in (("none", "no defence"), ("density@0.2", "density-greedy 20%")):
        for k in REV_ATT:
            cur = [r["bits"][cname][k][0] for r in recs]
            cf = [r["bits"][cname][k][1] for r in recs]
            sd = [r["bits"][cname][k][2] for r in recs if r["bits"][cname][k][2] is not None]
            L.append(f"| {lab} | {k} | {pm(cur, 2)} | {pm(sd, 2) if sd else '—'} | {pm(cf, 2)} |")
    # --- P
    L += ["", "## Table P. Sensitivity to the way PMI contributions are aggregated (worst-case Hits@1; ranking by Ψ(a)/(n(a)+1))", "",
          "| variant Ψ(a) | overlap of the top 20% with the main one (Jaccard) | 10% | 20% | 40% |", "|---|---|---|---|---|"]
    for name in recs[0]["agg"]:
        j = np.mean([r["agg"][name]["jacc_top20"] for r in recs])
        L.append(f"| {name} | {j:.2f} | " + " | ".join(pm([r['agg'][name]['worst'][bf] for r in recs]) for bf in REV_BUDGETS) + " |")
    # --- Q
    L += ["", "## Table Q. Learned ranker: standardised logistic regression coefficients and another model", "",
          "| feature | coefficient (mean ± SD over seeds) | seeds with a positive sign |", "|---|---|---|"]
    cs = np.array([r["coef"] for r in recs if r["coef"]])
    for j, f in enumerate(FEATURES):
        L.append(f"| {f} | {cs[:, j].mean():+.2f} ± {cs[:, j].std(ddof=1) if len(cs) > 1 else 0:.2f} | {int((cs[:, j] > 0).sum())}/{len(cs)} |")
    L += ["", "| budget | logistic regression | gradient boosting | density | random |", "|---|---|---|---|---|"]
    for bf in REV_BUDGETS:
        g = lambda nm: pm([r["H_worst"][f"{nm}@{bf}"] for r in recsH if f"{nm}@{bf}" in r["H_worst"]])
        L.append(f"| {int(bf * 100)}% | {g('ml_ranker')} | {g('gbm_ranker')} | {g('density')} | {g('random')} |")
    return "\n".join(L) + "\n"


def run_revision_stage(builder, seeds, out_dir="results", mirror=None, resume=True, with_gnn=True):
    import pickle, shutil
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "revision.pkl")
    sig = {"v": 1, "budgets": list(REV_BUDGETS), "gnn": bool(with_gnn and HAS_TORCH)}
    recs, done = [], []
    if resume and os.path.exists(path):
        d0 = pickle.load(open(path, "rb"))
        if d0.get("sig") == sig:
            recs, done = d0["recs"], d0["done"]
            print(f"[revision] found saved seeds {done}; continuing")
    for s in seeds:
        if s in done:
            continue
        t0 = time.time()
        P, H, truth = builder(s)
        recs.append(revision_seed(P, H, truth, s, with_gnn))
        done.append(s)
        pickle.dump({"recs": recs, "done": done, "sig": sig}, open(path, "wb"))
        if mirror:
            try:
                os.makedirs(mirror, exist_ok=True)
                shutil.copy2(path, os.path.join(mirror, "revision.pkl"))
            except Exception as e:
                print(f"[mirror] revision.pkl was not copied ({type(e).__name__})")
        r = recs[-1]
        print(f"  [revision seed {s}] candidates: closed {r['n_cand_closed']}, open {r['n_cand_open']}; "
              f"Hits@1 without defence: closed {max(v[0] for v in r['closed']['none'].values() ):.3f}, "
              f"open {max(v[0] for k, v in r['open']['none'].items() if k in REV_ATT):.3f}  {time.time() - t0:.0f} s")
    md = revision_markdown(recs)
    print("\n" + md)
    with open(os.path.join(out_dir, "revision_tables.md"), "w", encoding="utf-8") as f:
        f.write(md)
    tp = os.path.join(out_dir, "tables.md")
    for part in md.split("## Table ")[1:]:
        _put_table(tp, part[0], "## Table " + part)
    return {"recs": recs}



# ---------------------------------------------------------------------------
# DIAGNOSTIC: why is the entropy AUC < 0.5 on some datasets (e.g. Facebook–Twitter)?
# Hypothesis: confidently wrong matches occur for accounts with many check-ins in popular cells
# (low entropy without a correct answer). We check: (1) whether correct and wrong matches differ
# in the volume/popularity of the account's cells; (2) whether the AUC stays < 0.5 within volume terciles;
# (3) whether wrong top-1 hits land on "large" candidates more often than by chance.
# Nothing is trained; attackers without training + linear; no defence.
# ---------------------------------------------------------------------------
def entropy_diagnostic_seed(P, H, truth, seed, kinds=("own", "idf", "context", "linear")):
    import warnings
    warnings.simplefilter("ignore")
    from sklearn.metrics import roc_auc_score
    P.set_scope(truth, "linked")
    sp_ = make_split(P, truth, 600, 0.3, seed)
    vol = P.X0.sum(1)
    logdf = np.log10(np.clip(P.df0, 1, None))
    pop = (P.X0 * logdf[None, :]).sum(1) / np.clip(vol, 1, None)      # mean log10 popularity of the account's cells
    tw, fs = sp_["tw_test"], sp_["fs_test"]
    out = {}
    for k in kinds:
        S = attack_scores(k, P.X0, P, H, sp_, seed)
        mt = leakage_metrics(S)
        Hh, hit = np.asarray(mt["_H"]), np.asarray(mt["_hit"])
        keep = (hit == 0) | (hit == 1)
        T = mt["T"]
        pmax = _softmax_rows(S, T).max(1)
        top = S.argmax(1)
        h, y = Hh[keep], hit[keep].astype(int)
        n_a, pop_a = vol[tw][keep], pop[tw][keep]
        n_c, pop_c = vol[fs][top][keep], pop[fs][top][keep]
        r = {"share_rows": float(keep.mean()), "hit": float(y.mean())}
        two = len(np.unique(y)) == 2
        r["auc_H"] = float(roc_auc_score(y, -h)) if two else float("nan")       # >0.5: lower entropy -> hit
        r["auc_vol"] = float(roc_auc_score(y, n_a)) if two else float("nan")    # does a larger volume -> hit
        r["H_vs_logvol"] = float(spearmanr(h, np.log1p(n_a))[0]) if np.ptp(h) > 0 else float("nan")
        r["H_vs_pop"] = float(spearmanr(h, pop_a)[0]) if np.ptp(h) > 0 else float("nan")
        for nm, msk in (("correct", y == 1), ("wrong", y == 0)):
            if msk.any():
                r[f"med_vol_{nm}"] = float(np.median(n_a[msk]))
                r[f"mean_pop_{nm}"] = float(np.mean(pop_a[msk]))
                r[f"med_H_{nm}"] = float(np.median(h[msk]))
        wrong = y == 0
        hc = y == 1
        if wrong.any() and hc.any():
            conf = wrong & (h < np.median(h[hc]))                 # wrong, but more confident than a typical correct one
            r["conf_wrong_share_of_wrong"] = float(conf.sum() / wrong.sum())
            if conf.any():
                r["med_vol_conf_wrong"] = float(np.median(n_a[conf]))
                r["mean_pop_conf_wrong"] = float(np.mean(pop_a[conf]))
            q = np.quantile(vol[fs], 0.95)
            r["wrong_top1_on_big_cand"] = float((vol[fs][top][keep][wrong] >= q).mean())   # expected 0.05
            r["med_vol_wrong_top1_cand"] = float(np.median(n_c[wrong]))
            r["med_vol_all_cand"] = float(np.median(vol[fs]))
        terc = np.quantile(n_a, [1 / 3, 2 / 3])
        ts = []
        for lo, hi in ((-np.inf, terc[0]), (terc[0], terc[1]), (terc[1], np.inf)):
            msk = (n_a > lo) & (n_a <= hi)
            yy = y[msk]
            ts.append(float(roc_auc_score(yy, -h[msk])) if msk.sum() > 5 and len(np.unique(yy)) == 2 else float("nan"))
        r["auc_H_by_vol_tercile"] = ts
        tp = np.quantile(pop_a, [1 / 3, 2 / 3])
        tps = []
        for lo, hi in ((-np.inf, tp[0]), (tp[0], tp[1]), (tp[1], np.inf)):
            msk = (pop_a > lo) & (pop_a <= hi)
            yy = y[msk]
            tps.append(float(roc_auc_score(yy, -h[msk])) if msk.sum() > 5 and len(np.unique(yy)) == 2 else float("nan"))
        r["auc_H_by_pop_tercile"] = tps
        out[k] = r
    return out


def entropy_diagnostic_markdown(res, label):
    L = [f"## Table S. Entropy diagnostic as a risk feature: {label} (n = {len(res)} seeds; mean ± 95% CI)", "",
         "AUC_H > 0.5: lower entropy means a hit; < 0.5: the reverse. AUC_H by terciles is the same within thirds of accounts by check-in volume "
         "(lower / middle / upper). Volume and popularity (mean log10 of the number of accounts in the cells) are for the Twitter-side accounts of the test pairs. "
         "«confidently wrong» = wrong top-1 with an entropy below the median of the correct ones.", "",
         "| attacker | AUC_H | AUC_H by volume terciles | AUC_H by popularity terciles (low / middle / high) | AUC of volume | ρ(H, log volume) | ρ(H, popularity) |", "|---|---|---|---|---|---|---|"]
    kinds = list(res[0])
    f = lambda v, d=3: ("%.*f ± %.*f" % (d, np.nanmean(v), d, mean_ci([x for x in v if not np.isnan(x)])[1])) if any(not np.isnan(x) for x in v) else "–"
    for k in kinds:
        g = lambda key: [r[k][key] for r in res if key in r[k]]
        t3 = [np.nanmean([r[k]["auc_H_by_vol_tercile"][i] for r in res]) for i in range(3)]
        tp3 = [np.nanmean([r[k]["auc_H_by_pop_tercile"][i] for r in res]) for i in range(3)]
        L.append(f"| {k} | {f(g('auc_H'))} | {t3[0]:.2f} / {t3[1]:.2f} / {t3[2]:.2f} | {tp3[0]:.2f} / {tp3[1]:.2f} / {tp3[2]:.2f} | {f(g('auc_vol'))} | {f(g('H_vs_logvol'))} | {f(g('H_vs_pop'))} |")
    L += ["", "| attacker | median volume: correct / wrong / confidently wrong | cell popularity: correct / wrong / confidently wrong | share of confidently wrong among wrong | wrong top-1 on the 5% largest candidates (expected 0.05) | median volume of the wrong top-1 candidate / of all candidates |", "|---|---|---|---|---|---|"]
    m_ = lambda k, key: float(np.nanmean([r[k][key] for r in res if key in r[k]] or [float("nan")]))
    for k in kinds:
        L.append(f"| {k} | {m_(k,'med_vol_correct'):.1f} / {m_(k,'med_vol_wrong'):.1f} / {m_(k,'med_vol_conf_wrong'):.1f} | "
                 f"{m_(k,'mean_pop_correct'):.2f} / {m_(k,'mean_pop_wrong'):.2f} / {m_(k,'mean_pop_conf_wrong'):.2f} | "
                 f"{m_(k,'conf_wrong_share_of_wrong'):.2f} | {m_(k,'wrong_top1_on_big_cand'):.2f} | "
                 f"{m_(k,'med_vol_wrong_top1_cand'):.1f} / {m_(k,'med_vol_all_cand'):.1f} |")
    return "\n".join(L) + "\n"


def run_entropy_diag(sets, seeds=range(10), out_dir="results"):
    """sets: a list of (name, data folder, check-in subsample size per platform). The result goes to out_dir/entropy_diag.md."""
    global MAX_CHECKINS
    os.makedirs(out_dir, exist_ok=True)
    md_all = []
    for name, d, cap in sets:
        MAX_CHECKINS = int(cap)
        res = []
        for s in seeds:
            t0 = time.time()
            P, H, truth = build_dataset(d, s)
            res.append(entropy_diagnostic_seed(P, H, truth, s))
            print(f"  [entropy_diag {name} seed {s}] {time.time() - t0:.0f} c")
        md = entropy_diagnostic_markdown(res, name)
        print("\n" + md)
        md_all.append(md)
    with open(os.path.join(out_dir, "entropy_diag.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_all))
    return md_all


# ---------------------------------------------------------------------------
# REVISION-2: (T) does the "best-match margin" feature duplicate the label of the learned ranker;
#             (U) calibration of the scaling parameter of the linear attacker on the training (seed) pairs only.
# ---------------------------------------------------------------------------
RANKER_VARIANTS = {          # feature indices: see FEATURES (0 volume, 1 cells, 2 exposure, 3 density,
    "all features": [0, 1, 2, 3, 4, 5, 6, 7],             # 4 rare, 5 max contribution, 6 entropy, 7 margin)
    "without margin": [0, 1, 2, 3, 4, 5, 6],
    "without margin and density": [0, 1, 2, 4, 5, 6],
    "margin only": [7],
    "density only": [3],
}


def ranker_feature_seed(P, H, truth, seed, budgets=(0.10, 0.20, 0.40)):
    import warnings
    warnings.simplefilter("ignore")
    sp_, te_idx, orders, total, ex = _holdout_setup(P, H, truth, seed)
    F = account_features(P)
    ytw, yfs = vulnerability_labels(P, sp_["tw_seed"], sp_["fs_seed"])
    tr_idx = np.concatenate([sp_["tw_seed"], sp_["fs_seed"]])
    ytr = np.concatenate([ytw, yfs])
    ytw_t, yfs_t = vulnerability_labels(P, sp_["tw_test"], sp_["fs_test"])
    yte = np.concatenate([ytw_t, yfs_t])
    vol = P.X0.sum(1)
    out = {"variants": {}, "stats": {}}
    marg = F[:, 7]
    two_tr, two_te = len(np.unique(ytr)) == 2, len(np.unique(yte)) == 2
    out["stats"] = {
        "rho_margin_label_train": float(spearmanr(marg[tr_idx], ytr)[0]) if two_tr else float("nan"),
        "auc_margin_train": float(roc_auc_score(ytr, marg[tr_idx])) if two_tr else float("nan"),
        "auc_margin_test": float(roc_auc_score(yte, marg[te_idx])) if two_te else float("nan"),
        "pos_rate_train": float(ytr.mean())}
    worst = lambda X: max(hits1(attack_scores(k, X, P, H, sp_, seed)) for k in FAST_ATTACKS)
    for name, cols in RANKER_VARIANTS.items():
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
        if not two_tr:
            continue
        clf.fit(F[tr_idx][:, cols], ytr)
        pv = clf.predict_proba(F[te_idx][:, cols])[:, 1]
        order = te_idx[np.argsort(-(pv / (vol[te_idx] + 1.0)))]
        r = {"auc": float(roc_auc_score(yte, pv)) if two_te else float("nan")}
        for bf in budgets:
            r[bf] = float(worst(suppress_by_order(P, order, int(round(bf * total)))))
        out["variants"][name] = r
    out["variants"]["density (no training)"] = {"auc": ex["auc_density"],
        **{bf: float(worst(suppress_by_order(P, orders["density"], int(round(bf * total))))) for bf in budgets}}
    return out


def ranker_feature_markdown(res, budgets=(0.10, 0.20, 0.40)):
    pm = lambda v, d=3: "%.*f ± %.*f" % (d, np.nanmean(v), d, mean_ci([x for x in v if not np.isnan(x)])[1])
    st = {k: [r["stats"][k] for r in res] for k in res[0]["stats"]}
    L = [f"## Table T. Does the \"best-match margin\" feature duplicate the vulnerability label (n = {len(res)} seeds; held-out users)", "",
         f"Vulnerability label: 1 if the cosine attack unambiguously links an account to its pair among all accounts of the other platform (requires the ground truth). "
         f"The \"margin\" feature: the difference between the two highest cosine similarities of an account with the accounts of the other platform (does not use the ground truth). "
         f"Spearman correlation of the feature with the label in the training group: {pm(st['rho_margin_label_train'])}; AUC of the feature as a predictor of the label: "
         f"training group {pm(st['auc_margin_train'])}, test {pm(st['auc_margin_test'])}; share of positive labels {pm(st['pos_rate_train'])}.", "",
         "| variant | AUC of vulnerability prediction | " + " | ".join(f"worst-case Hits@1, {int(round(b * 100))}%" for b in budgets) + " |",
         "|---|---|" + "---|" * len(budgets)]
    for name in res[0]["variants"]:
        L.append(f"| {name} | {pm([r['variants'][name]['auc'] for r in res])} | " +
                 " | ".join(pm([r["variants"][name][b] for r in res]) for b in budgets) + " |")
    return "\n".join(L) + "\n"


def linear_theta_seed(P, H, truth, seed, folds=5, grid=np.logspace(-3, 0.5, 40)):
    """Bits for the linear attacker when theta is fitted on the training (seed) pairs only, by cross-folds:
    Procrustes is trained on k-1 folds of seed pairs and evaluated on the held-out fold against ALL seed accounts
    of the second platform; theta minimises the total negative log-likelihood of the ground truth. The test pairs are not used."""
    import warnings
    warnings.simplefilter("ignore")
    P.set_scope(truth, "linked")
    sp_ = make_split(P, truth, 600, 0.3, seed)
    total = float(P.X0[P.scope_idx].sum())
    conds = {"none": P.X0, "density@0.2": density_greedy_suppression(P, int(round(0.2 * total)))}
    tw_s, fs_s = sp_["tw_seed"], sp_["fs_seed"]
    parts = np.array_split(np.random.default_rng(seed).permutation(len(tw_s)), folds)
    out = {}
    for cname, X in conds.items():
        Ss = []
        for f in range(folds):
            tr = np.concatenate([parts[g] for g in range(folds) if g != f])
            sp_f = {"tw_seed": tw_s[tr], "fs_seed": fs_s[tr], "tw_test": tw_s[parts[f]], "fs_test": fs_s}
            Ss.append((_scores_linear(X, P, H, sp_f, seed), parts[f]))
        best, bt = float("inf"), grid[0]
        for T in grid:
            nll, cnt = 0.0, 0
            for S, tru in Ss:
                Pm = _softmax_rows(S, T)
                nll -= float(np.sum(np.log(np.clip(Pm[np.arange(len(tru)), tru], 1e-12, None))))
                cnt += len(tru)
            if nll / cnt < best:
                best, bt = nll / cnt, float(T)
        St = attack_scores("linear", X, P, H, sp_, seed)
        out[cname] = {"test": float(leakage_metrics(St)["info_true_bits"]), "seed_oof": float(bits_with_T(St, bt)),
                      "crossfit": float(bits_crossfit(St, 2, seed)), "T_seed": bt, "T_test": float(calibrate_temperature(St))}
    return out


def linear_theta_markdown(res):
    pm = lambda v, d=2: "%.*f ± %.*f" % (d, np.mean(v), d, mean_ci(list(v))[1])
    L = [f"## Table U. Linear attacker: bits at theta fitted on the training pairs only (n = {len(res)} seeds)", "",
         "theta (seed, cross-folds) is fitted on held-out folds of seed pairs (Procrustes trained on the remaining folds), the test pairs are not used; "
         "theta (test) -- as in the main tables; cross-fit -- on halves of the test rows.", "",
         "| condition | bits, theta on test | bits, theta from seed (cross-folds) | bits, cross-fit on test | theta test / theta seed (mean) |", "|---|---|---|---|---|"]
    for cname, lab in (("none", "no defence"), ("density@0.2", "density, 20%")):
        g = lambda k: [r[cname][k] for r in res]
        L.append(f"| {lab} | {pm(g('test'))} | {pm(g('seed_oof'))} | {pm(g('crossfit'))} | {np.mean(g('T_test')):.3f} / {np.mean(g('T_seed')):.3f} |")
    return "\n".join(L) + "\n"


def run_revision2(directory, seeds=range(10), out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    rf, lt = [], []
    for sd in seeds:
        t0 = time.time()
        P, H, truth = build_dataset(directory, sd)
        lt.append(linear_theta_seed(P, H, truth, sd))
        P, H, truth = build_dataset(directory, sd)
        rf.append(ranker_feature_seed(P, H, truth, sd))
        print(f"  [revision2 seed {sd}] {time.time() - t0:.0f} c")
    md = ranker_feature_markdown(rf) + "\n" + linear_theta_markdown(lt)
    print("\n" + md)
    with open(os.path.join(out_dir, "revision2_tables.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return {"ranker": rf, "linear_theta": lt}


# ---------------------------------------------------------------------------
# DATASET PREPARATION (all in one file): download from the official sources and conversion to the format of this script.
# Gowalla / Brightkite / Foursquare NYC -- SEMI-SYNTHETIC: "platforms" A and B are formed by splitting the check-ins of one
# user into two parts (split="time": early -> A, late -> B; "random": at random). This is not cross-platform.
# The terms of use of the data are set by their sources (SNAP; D. Yang's site); the data are not republished.
# ---------------------------------------------------------------------------
import csv, gzip, glob, hashlib, json, shutil, subprocess, sys, urllib.request, zipfile
from collections import defaultdict
from datetime import datetime


def _ds_open(path):
    return gzip.open(path, "rt", errors="ignore") if path.endswith(".gz") else open(path, errors="ignore")


def _ds_compact(ts):
    """ISO 2010-07-24T13:45:06Z -> 20100724T134506 (without '_' and '-', because '_' is the format separator)."""
    return re.sub(r"[^0-9T]", "", ts)


def ds_read_snap(path):
    data = defaultdict(list)
    with _ds_open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                p = line.split()
            if len(p) < 4:
                continue
            try:
                data[p[0]].append((_ds_compact(p[1]), float(p[2]), float(p[3])))
            except ValueError:
                continue
    return data


def ds_read_tsmc(path):
    data = defaultdict(list)
    with _ds_open(path) as f:
        rd = csv.DictReader(f)
        for r in rd:
            try:
                ts = datetime.strptime(r["utcTimestamp"], "%a %b %d %H:%M:%S %z %Y").strftime("%Y%m%dT%H%M%S")
                data[r["userId"]].append((ts, float(r["latitude"]), float(r["longitude"])))
            except (KeyError, ValueError):
                continue
    return data


def ds_read_edges(path):
    out = []
    with _ds_open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and p[0] != p[1]:
                out.append((p[0], p[1]))
    return out


def ds_prepare(data, edges, out, split, n_linked, n_only_a, n_only_b, min_side, max_per_user, social_keep, seed, sample="random"):
    rng = random.Random(seed)
    # selection of users: only those with enough check-ins; per-user limit (the last max_per_user)
    elig = [u for u, r in data.items() if len(r) >= 2 * min_side]
    rng.shuffle(elig)
    if sample == "core" and edges:
        # dense core of the social graph: when thousands of users are drawn at random from a network of hundreds of thousands of nodes
        # almost no friendship links remain between them; we take the users with the largest core number
        import networkx as _nx
        es = set(elig)
        G_ = _nx.Graph()
        G_.add_edges_from((u, v) for u, v in edges if u in es and v in es)
        G_.remove_edges_from(list(_nx.selfloop_edges(G_)))
        core = _nx.core_number(G_)
        ranked = sorted(core, key=lambda u: (-core[u], -G_.degree(u), u))
        need0 = n_linked + n_only_a + n_only_b
        pick = ranked[:need0]
        rest = [u for u in elig if u not in set(pick)]
        elig = pick[:]
        rng.shuffle(elig)          # roles (linked / A only / B only) are assigned at random within the core
        elig += rest
    need = n_linked + n_only_a + n_only_b
    if len(elig) < need:
        print(f"WARNING: eligible users {len(elig)} < {need}; reducing the sample proportionally")
        k = len(elig) / need
        n_linked, n_only_a, n_only_b = int(n_linked * k), int(n_only_a * k), int(n_only_b * k)
    linked, only_a, only_b = (elig[:n_linked], elig[n_linked:n_linked + n_only_a],
                              elig[n_linked + n_only_a:n_linked + n_only_a + n_only_b])
    A, B = defaultdict(list), defaultdict(list)
    kept_linked = []
    for u in linked:
        recs = sorted(data[u])[-max_per_user:]
        if split == "time":
            h = len(recs) // 2
            a, b = recs[:h], recs[h:]
        else:
            a, b = [], []
            for r in recs:
                (a if rng.random() < 0.5 else b).append(r)
        if len(a) >= min_side and len(b) >= min_side:
            A["u" + u] = a
            B["u" + u] = b
            kept_linked.append(u)
    for u in only_a:
        A["a" + u] = sorted(data[u])[-max_per_user:]
    for u in only_b:
        B["b" + u] = sorted(data[u])[-max_per_user:]
    os.makedirs(out, exist_ok=True)

    def dump(d, name):
        with open(os.path.join(out, name), "w") as f:
            for uid, recs in d.items():
                for ts, la, lo in recs:
                    f.write(f"{uid}_{ts}_{la:.6f}_{lo:.6f}\n")
    dump(A, "tt_data.txt")
    dump(B, "fs_data.txt")
    stats = {"linked": len(kept_linked), "only_a": len(only_a), "only_b": len(only_b),
             "checkins_a": sum(len(v) for v in A.values()), "checkins_b": sum(len(v) for v in B.values())}
    if edges:
        role = {}
        for u in kept_linked:
            role[u] = ("u" + u, "u" + u)
        for u in only_a:
            role[u] = ("a" + u, None)
        for u in only_b:
            role[u] = (None, "b" + u)
        ea, eb = [], []
        for u, v in edges:
            if u in role and v in role:
                if role[u][0] and role[v][0] and rng.random() < social_keep:
                    ea.append((role[u][0], role[v][0]))
                if role[u][1] and role[v][1] and rng.random() < social_keep:
                    eb.append((role[u][1], role[v][1]))
        for name, e in (("social_edges_tt.txt", ea), ("social_edges_fs.txt", eb)):
            with open(os.path.join(out, name), "w") as f:
                f.writelines(f"{a} {b}\n" for a, b in e)
        stats.update({"social_edges_a": len(ea), "social_edges_b": len(eb)})
    with open(os.path.join(out, "PREPARED.txt"), "w", encoding="utf-8") as f:
        f.write("Semi-synthetic dataset (the check-ins of one user are split into two \"platforms\").\n")
        f.write(f"split={split}, seed={seed}, min_side={min_side}, max_per_user={max_per_user}, social_keep={social_keep}\n")
        f.write(str(stats) + "\n")
    print("Done:", stats)
    return stats






DS_SNAP = "https://snap.stanford.edu/data/"
DS_RAW_FILES = {   # file name -> URL (checked against the DS_SNAP pages)
    "loc-gowalla_totalCheckins.txt.gz": DS_SNAP + "loc-gowalla_totalCheckins.txt.gz",
    "loc-gowalla_edges.txt.gz": DS_SNAP + "loc-gowalla_edges.txt.gz",
    "loc-brightkite_totalCheckins.txt.gz": DS_SNAP + "loc-brightkite_totalCheckins.txt.gz",
    "loc-brightkite_edges.txt.gz": DS_SNAP + "loc-brightkite_edges.txt.gz",
}
DS_YANG_GDRIVE_ID = "1VE67jfSN-GV6fkCfuyBEQJzk_qy-SfOk"   # "NYC and Tokyo Check-in Dataset" from D. Yang's page

DS_PLAN = {   # preparation parameters (number of users); ds_prepare() reduces them automatically if there are few eligible users
    "gowalla":          dict(src="snap", checkins="loc-gowalla_totalCheckins.txt.gz", edges="loc-gowalla_edges.txt.gz",
                             n_linked=400, n_only_a=800, n_only_b=2000),
    "gowalla_core":     dict(src="snap", checkins="loc-gowalla_totalCheckins.txt.gz", edges="loc-gowalla_edges.txt.gz",
                             n_linked=400, n_only_a=800, n_only_b=2000, sample="core"),
    "brightkite_core":  dict(src="snap", checkins="loc-brightkite_totalCheckins.txt.gz", edges="loc-brightkite_edges.txt.gz",
                             n_linked=400, n_only_a=800, n_only_b=2000, sample="core"),
    "brightkite":       dict(src="snap", checkins="loc-brightkite_totalCheckins.txt.gz", edges="loc-brightkite_edges.txt.gz",
                             n_linked=400, n_only_a=800, n_only_b=2000),
    "foursquare_nyc":   dict(src="tsmc", checkins="dataset_TSMC2014_NYC.csv", edges=None,
                             n_linked=350, n_only_a=250, n_only_b=400),
    "foursquare_tokyo": dict(src="tsmc", checkins="dataset_TSMC2014_TKY.csv", edges=None,
                             n_linked=600, n_only_a=500, n_only_b=900),
}
DS_CITATIONS = {
    "gowalla": "Cho E., Myers S. A., Leskovec J. Friendship and Mobility: User Movement in Location-Based Social Networks. KDD 2011. Data: https://snap.stanford.edu/data/loc-Gowalla.html",
    "brightkite": "Cho E., Myers S. A., Leskovec J. Friendship and Mobility: User Movement in Location-Based Social Networks. KDD 2011. Data: https://snap.stanford.edu/data/loc-Brightkite.html",
    "foursquare_nyc": "Yang D., Zhang D., Zheng V. W., Yu Z. Modeling User Activity Preference by Leveraging User Spatial Temporal Characteristics in LBSNs. IEEE Trans. SMC: Systems 45(1), 129-142, 2015. Data: https://sites.google.com/site/yangdingqi/home/foursquare-dataset",
    "gowalla_core": "Cho E., Myers S. A., Leskovec J. Friendship and Mobility. KDD 2011 (social-graph core). Data: https://snap.stanford.edu/data/loc-Gowalla.html",
    "brightkite_core": "Cho E., Myers S. A., Leskovec J. Friendship and Mobility. KDD 2011 (social-graph core). Data: https://snap.stanford.edu/data/loc-Brightkite.html",
    "foursquare_tokyo": "Yang D. et al., IEEE Trans. SMC: Systems 45(1), 129-142, 2015 (the same dataset, Tokyo).",
}


def _ds_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ds_download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  already present: {dest}")
        return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  downloading {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (osint-datasets)"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        return os.path.getsize(dest) > 0
    except Exception as e:
        print(f"  !!! failed ({type(e).__name__}: {e}). Download manually: {url}")
        return False


def ds_fetch_yang(raw_dir):
    """The NYC/Tokyo file is on the author's Google Drive; we download it through gdown (available in Colab)."""
    need = [os.path.join(raw_dir, "dataset_TSMC2014_NYC.csv")]
    if all(os.path.exists(p) for p in need):
        print("  Foursquare NYC/TKY: already present")
        return True
    try:
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
            import gdown
        zpath = os.path.join(raw_dir, "yang_nyc_tokyo.zip")
        out = gdown.download(id=DS_YANG_GDRIVE_ID, output=zpath, quiet=False)
        if not out:
            raise RuntimeError("gdown returned an empty result (Google Drive quota?)")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw_dir)
        for p in glob.glob(os.path.join(raw_dir, "**", "dataset_TSMC2014_*.csv"), recursive=True):
            shutil.copy2(p, os.path.join(raw_dir, os.path.basename(p)))
        return all(os.path.exists(p) for p in need)
    except Exception as e:
        print(f"  !!! Foursquare NYC/TKY was not downloaded ({type(e).__name__}: {e}).\n"
              f"      Download it manually from https://sites.google.com/site/yangdingqi/home/foursquare-dataset "
              f"(section \"NYC and Tokyo Check-in Dataset\"), unpack it and put dataset_TSMC2014_NYC.csv (and _TKY.csv) into {raw_dir}.")
        return False




# ---------------------------------------------------------------------------
# XSiteTraj v1.0 (Fu J., Li Y., Data in Brief 2023, DOI 10.1016/j.dib.2023.109783; Zenodo 10.5281/zenodo.10035739):
# A REAL cross-site dataset (Facebook, Foursquare, Twitter), ground-truth labels of identical users from linked accounts.
# Structure: one folder per platform, in each a csv file per user; the file name = ID, the same name in different
# folders = the same person. Columns: PoI, Time (e.g. 2014/8/17 18:09), coordinates. The article title says
# "(Longitude, Latitude)", but in the example the latitude comes first (38.96, -74.85 -- New Jersey), so by default the
# order is "latlon"; check it on the files and change XSITE_COORD_ORDER if needed.
# ---------------------------------------------------------------------------
XSITE_ZENODO_IDS = ("10035720", "10035739")   # 10035720 -- the v1.0.0 record (software, zip 43.3 MB); 10035739 -- the DOI from the article
XSITE_SOURCES = ("https://github.com/NPURG/XSiteTraj/archive/refs/tags/v1.0.0.zip",)   # the repository that Zenodo refers to
XSITE_COORD_ORDER = "latlon"    # "latlon" or "lonlat"
XSITE_PAIRS = {"xsitetraj_fs_tw": ("foursquare", "twitter"),
               "xsitetraj_fb_tw": ("facebook", "twitter"),
               "xsitetraj_fb_fs": ("facebook", "foursquare")}
_XS_TIME = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})[ T]+(\d{1,2}):(\d{2})")
_XS_NUM = re.compile(r"-?\d+\.\d+")


def ds_fetch_zenodo(record_id, dest):
    """Downloads all files of an open Zenodo record (REST API) into dest and unpacks the archives."""
    os.makedirs(dest, exist_ok=True)
    try:
        req = urllib.request.Request(f"https://zenodo.org/api/records/{record_id}",
                                     headers={"User-Agent": "Mozilla/5.0 (osint-datasets)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            meta = json.loads(r.read().decode("utf-8"))
        files = meta.get("files") or []
        print(f"  Zenodo {record_id}: files {len(files)}; license: {(meta.get('metadata') or {}).get('license')}")
        for fl in files:
            url = (fl.get("links") or {}).get("self") or (fl.get("links") or {}).get("download")
            name = fl.get("key") or fl.get("filename") or os.path.basename(url or "")
            if not url:
                continue
            ds_download(url, os.path.join(dest, name))
        _ds_extract_all(dest)
        return True
    except Exception as e:
        print(f"  !!! Zenodo {record_id} was not downloaded ({type(e).__name__}: {e}).\n"
              f"      Download manually: https://doi.org/10.5281/zenodo.{record_id} and unpack into {dest}.")
        return False


def _ds_extract_all(dest, passes=3):
    """Unpacks all archives in dest, including nested ones (up to `passes` levels)."""
    import tarfile
    done = set()
    for _ in range(passes):
        new = False
        for dp, _dn, fns in os.walk(dest):
            for fn in fns:
                p = os.path.join(dp, fn)
                if p in done:
                    continue
                try:
                    if fn.endswith(".zip"):
                        with zipfile.ZipFile(p) as z:
                            z.extractall(dp)
                        new = True
                    elif fn.endswith((".tar", ".tar.gz", ".tgz")):
                        with tarfile.open(p) as t:
                            t.extractall(dp)
                        new = True
                except Exception as e:
                    print(f"  (archive {fn} was not unpacked: {type(e).__name__})")
                done.add(p)
        if not new:
            break


def ds_fetch_xsite(dest):
    """First the v1.0.0 tag archive from GitHub, then Zenodo (both IDs); tested on a simulation only."""
    os.makedirs(dest, exist_ok=True)
    for url in XSITE_SOURCES:
        zp = os.path.join(dest, "XSiteTraj-v1.0.0-github.zip")
        if ds_download(url, zp):
            _ds_extract_all(dest)
        if len(_xs_dirs(dest)) >= 2:
            return True
    for rid in XSITE_ZENODO_IDS:
        if ds_fetch_zenodo(rid, dest) and len(_xs_dirs(dest)) >= 2:
            return True
    _xs_dirs(dest, report=True)
    print(f"  !!! XSiteTraj was not downloaded automatically. Download https://github.com/NPURG/XSiteTraj (release v1.0.0) manually "
          f"or https://doi.org/10.5281/zenodo.10035739 and unpack into {dest}.")
    return False


XS_ALIASES = {"facebook": ("facebook", "fb"), "foursquare": ("foursquare", "fsq", "4sq", "fs", "swarm"),
              "twitter": ("twitter", "tw", "tweet", "tweets")}
XS_EXT = (".csv", ".txt", ".tsv")


def _xs_tokens(name):
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def _xs_dirs(root, report=False):
    """Finds the platform folders inside root: by name (also the abbreviations fb, fs, tw) among folders with csv/txt files."""
    found, listing = {}, []
    for dp, dn, fn in os.walk(root):
        for d in dn:
            path = os.path.join(dp, d)
            try:
                files = [f for f in os.listdir(path) if f.lower().endswith(XS_EXT)]
            except OSError:
                continue
            if files:
                listing.append((os.path.relpath(path, root), len(files), sorted(files)[:3]))
            toks = _xs_tokens(d)
            for plat, al in XS_ALIASES.items():
                if plat not in found and files and any(t in al for t in toks):
                    found[plat] = path
    if report and len(found) < 2:
        print(f"  Structure of {root} (folders with csv/txt files: name, count, examples):")
        for rel, n, ex in listing[:30]:
            print(f"    {rel}: {n} files, e.g. {ex}")
        if not listing:
            tops = []
            for dp, dn, fn in os.walk(root):
                tops.append((os.path.relpath(dp, root), len(fn), sorted(fn)[:3]))
                if len(tops) >= 25:
                    break
            for rel, n, ex in tops:
                print(f"    {rel}: {n} files, e.g. {ex}")
    return found


def _xs_read_user(path, order):
    recs = []
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        for row in csv.reader(f):
            line = " ".join(row)
            mt = _XS_TIME.search(line)
            nums = _XS_NUM.findall(line)
            if len(nums) < 2:
                continue
            if not mt:
                ep = [c_ for c_ in row if re.fullmatch(r"\s*1\d{9}(\.\d+)?\s*", c_)]
                if not ep:
                    continue
                dt_ = datetime.utcfromtimestamp(float(ep[0]))
                tstr = dt_.strftime("%Y%m%dT%H%M%S")
            else:
                y, mo, d, h, mi = (int(x) for x in mt.groups())
                tstr = f"{y:04d}{mo:02d}{d:02d}T{h:02d}{mi:02d}00"
            a, b = float(nums[-2]), float(nums[-1])
            lat, lon = (a, b) if order == "latlon" else (b, a)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            recs.append((tstr, lat, lon))
    return recs


def ds_prepare_xsite(root, pair, out, min_side=2, max_per_user=200, order=None, n_only_a=1500, n_only_b=2000, seed=0):
    """XSiteTraj -> tt_data.txt (platform pair[0]) and fs_data.txt (pair[1]). Identical users = the same file name."""
    order = order or XSITE_COORD_ORDER
    dirs = _xs_dirs(root)
    for p in pair:
        if p not in dirs:
            raise FileNotFoundError(f"platform folder '{p}' with csv files was not found in {root}")
    names = {p: {os.path.splitext(fn)[0] for fn in os.listdir(dirs[p]) if fn.lower().endswith(XS_EXT)} for p in pair}
    ext_of = {p: {os.path.splitext(fn)[0]: fn for fn in os.listdir(dirs[p]) if fn.lower().endswith(XS_EXT)} for p in pair}
    both = names[pair[0]] & names[pair[1]]
    A, B, kept = {}, {}, 0
    rng_x = random.Random(seed)
    only_cap = {pair[0]: n_only_a, pair[1]: n_only_b}
    for p, side in ((pair[0], A), (pair[1], B)):
        only = sorted(names[p] - both)
        rng_x.shuffle(only)
        use = sorted(both) + only[:only_cap[p]]       # all linked + random unlinked (negative candidates)
        for nm in use:
            recs = _xs_read_user(os.path.join(dirs[p], ext_of[p][nm]), order)[-max_per_user:]
            if not recs:
                continue
            if nm in both:
                side["u" + nm] = recs
            else:
                side[("a" if side is A else "b") + nm] = recs
    for nm in both:                       # linked: enough check-ins on both sides
        a, b = A.get("u" + nm), B.get("u" + nm)
        if not a or not b or len(a) < min_side or len(b) < min_side:
            A.pop("u" + nm, None)
            B.pop("u" + nm, None)
        else:
            kept += 1
    os.makedirs(out, exist_ok=True)
    for d, name in ((A, "tt_data.txt"), (B, "fs_data.txt")):
        with open(os.path.join(out, name), "w") as f:
            for uid, recs in d.items():
                for ts, la, lo in recs:
                    f.write(f"{uid}_{ts}_{la:.6f}_{lo:.6f}\n")
    stats = {"pair": list(pair), "linked": kept, "only_a": sum(k[0] == "a" for k in A), "only_b": sum(k[0] == "b" for k in B),
             "checkins_a": sum(len(v) for v in A.values()), "checkins_b": sum(len(v) for v in B.values()), "coord_order": order}
    with open(os.path.join(out, "PREPARED.txt"), "w", encoding="utf-8") as f:
        f.write("XSiteTraj v1.0 (ground-truth labels of identical users). " + str(stats) + "\n")
    print("Done:", stats)
    return stats


def ds_ensure_all(root, dirs, split="time", seed=0, with_tokyo=False, raw_dir=None):
    """Ensures that the datasets are present in root: Twitter-Foursquare (git clone SIMP) and the semi-synthetic datasets
    (download from SNAP / D. Yang's page -> split into two "platforms"). Folders that are already prepared are not touched."""
    raw = raw_dir or os.path.join(root, "raw")
    os.makedirs(root, exist_ok=True)
    manifest_path = os.path.join(root, "datasets_manifest.json")
    manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.exists(manifest_path) else {"datasets": {}}
    for dn in dirs:
        target = os.path.join(root, dn)
        if _has_data(target):
            continue
        print(f"\n== dataset preparation: {dn} ==")
        if dn == "Twitter-Foursquare":
            try:
                ensure_dataset(target)
            except Exception as e:
                print(f"  !!! Twitter-Foursquare was not downloaded ({type(e).__name__}: {e})")
            continue
        if dn in XSITE_PAIRS:
            xdir = os.path.join(raw, "xsitetraj")
            if len(_xs_dirs(xdir)) < 2:
                ds_fetch_xsite(xdir)
            try:
                stats = ds_prepare_xsite(xdir, XSITE_PAIRS[dn], target)
                with open(os.path.join(target, "CITATION.txt"), "w", encoding="utf-8") as fo:
                    fo.write("Fu J., Li Y. XSiteTraj: a cross-site user trajectory dataset. Data in Brief 2023, DOI 10.1016/j.dib.2023.109783; "
                             "Zenodo DOI 10.5281/zenodo.10035739.\n")
                manifest["datasets"][dn] = {"kind": "real", "stats": stats}
            except Exception as e:
                print(f"  !!! '{dn}' was not prepared ({type(e).__name__}: {e})")
            continue
        if dn not in DS_PLAN:
            print(f"  !!! no preparation plan for '{dn}'")
            continue
        pl = DS_PLAN[dn]
        os.makedirs(raw, exist_ok=True)
        if pl["src"] == "snap":
            for fn in (pl["checkins"], pl["edges"]):
                ds_download(DS_RAW_FILES[fn], os.path.join(raw, fn))
        else:
            ds_fetch_yang(raw)
        cpath = os.path.join(raw, pl["checkins"])
        epath = os.path.join(raw, pl["edges"]) if pl["edges"] else None
        if not os.path.exists(cpath):
            print(f"  !!! {cpath} not found; skipping '{dn}'. Download the file manually into {raw} and run again.")
            continue
        data = ds_read_snap(cpath) if pl["src"] == "snap" else ds_read_tsmc(cpath)
        edges = ds_read_edges(epath) if epath and os.path.exists(epath) else None
        stats = ds_prepare(data, edges, target, split, pl["n_linked"], pl["n_only_a"], pl["n_only_b"], 5, 200, 0.5, seed, pl.get("sample", "random"))
        with open(os.path.join(target, "CITATION.txt"), "w", encoding="utf-8") as fo:
            fo.write(DS_CITATIONS[dn] + "\nSemi-synthetic dataset: the check-ins of one user are split into two \"platforms\".\n")
        files = {fn: {"bytes": os.path.getsize(os.path.join(target, fn)), "md5": _ds_md5(os.path.join(target, fn))}
                 for fn in sorted(os.listdir(target))}
        manifest["datasets"][dn] = {"kind": "semi", "split": split, "seed": seed, "stats": stats, "files": files}
        del data
    with open(manifest_path, "w", encoding="utf-8") as fo:
        json.dump(manifest, fo, ensure_ascii=False, indent=1)




# ---------------------------------------------------------------------------
# MULTI-DATASET RUN: Twitter-Foursquare (real account pairs) + three semi-synthetic datasets
# (Gowalla, Brightkite, Foursquare NYC), prepared by fetch_datasets.py. Each dataset has its own
# results_<name>/ and a copy on Drive (osint_results_<name>); Twitter-Foursquare uses
# the usual results/ and osint_results (to pick up what has already been computed).
# ---------------------------------------------------------------------------
DATASETS = {
    "twitter_foursquare": dict(dirname="Twitter-Foursquare", graph="cooccurrence", kind="real",
                               note="Zhang, Kong, Yu (WSDM 2014); real account pairs"),
    "gowalla": dict(dirname="gowalla", graph="cooccurrence", kind="semi",
                    note="SNAP Gowalla, check-ins split into two \"platforms\" (semi-synthetic)"),
    "gowalla_core": dict(dirname="gowalla_core", graph="social", kind="semi",
                         note="Gowalla, dense core of the social graph; graph = explicit social links"),
    "brightkite": dict(dirname="brightkite", graph="cooccurrence", kind="semi",
                       note="SNAP Brightkite (semi-synthetic)"),
    "brightkite_core": dict(dirname="brightkite_core", graph="social", kind="semi",
                            note="Brightkite, dense core of the social graph; graph = explicit social links"),
    "foursquare_nyc": dict(dirname="foursquare_nyc", graph="cooccurrence", kind="semi",
                           note="Foursquare NYC (Yang et al., 2015; semi-synthetic)"),
    "xsitetraj_fs_tw": dict(dirname="xsitetraj_fs_tw", graph="cooccurrence", kind="real", cap_fraction=0.6,
                            note="XSiteTraj (Fu, Li 2023): Foursquare–Twitter, ground-truth labels of identical users"),
    "xsitetraj_fb_tw": dict(dirname="xsitetraj_fb_tw", graph="cooccurrence", kind="real", cap_fraction=0.3,
                            note="XSiteTraj: Facebook–Twitter, ground-truth labels"),
    "xsitetraj_fb_fs": dict(dirname="xsitetraj_fb_fs", graph="cooccurrence", kind="real", cap_fraction=0.3,
                            note="XSiteTraj: Facebook–Foursquare, ground-truth labels"),
    "foursquare_tokyo": dict(dirname="foursquare_tokyo", graph="cooccurrence", kind="semi",
                             note="Foursquare Tokyo (semi-synthetic, optional)"),
}
DEFAULT_REAL = ("twitter_foursquare", "xsitetraj_fs_tw", "xsitetraj_fb_tw", "xsitetraj_fb_fs")   # real account pairs only
DEFAULT_FOUR = DEFAULT_REAL
DEFAULT_SEMI = ("gowalla", "brightkite", "foursquare_nyc")   # semi-synthetic (add to "datasets" if needed)


def _summary_from_tables(path):
    """Base Hits@1 and method x budget from tables.md (tables A and B) -> a short dictionary."""
    if not os.path.exists(path):
        return None
    t = open(path, encoding="utf-8").read()
    num = r"([0-9.]+|nan)"
    m = re.search(r"\| \*\*worst-case\*\* \| " + num + r" ± " + num, t)
    out = {"base": (float(m.group(1)), float(m.group(2))) if m else None, "rows": {}}
    for mm in re.finditer(r"\| ([0-9.]+) \| (density_greedy|nsga|random|pmi_global) \| " + num + r" ± " + num + r" \|", t):
        out["rows"][(float(mm.group(1)), mm.group(2))] = (float(mm.group(3)), float(mm.group(4)))
    return out


def _count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return n


def _count_linked(d):
    """How many IDs occur in both files (the number of real pairs)."""
    ids = []
    for fn in ("tt_data.txt", "fs_data.txt"):
        s_ = set()
        with open(os.path.join(d, fn), encoding="utf-8", errors="ignore") as f:
            for line in f:
                s_.add(line.split("_", 1)[0])
        ids.append(s_)
    return len(ids[0] & ids[1])


def run_datasets(cfg=None):
    """Runs run_all sequentially for a set of datasets and builds the summary table (cross_dataset_summary.md)."""
    cfg = {**CONFIG, **(cfg or {})}
    names = list(cfg.get("datasets") or DEFAULT_FOUR)
    for nm in names:
        if nm not in DATASETS:
            raise ValueError(f"unknown dataset '{nm}'; available: {sorted(DATASETS)}")
    mirror_base = cfg.get("mirror_dir")
    root = cfg.get("datasets_root")
    if cfg["drive"]:
        if _mount_drive():
            mirror_base = mirror_base or "/content/drive/MyDrive/osint_results"
            root = root or "/content/drive/MyDrive/osint_datasets"
    root = root or "datasets"
    if cfg.get("fetch", True):
        dirs = []
        for nm in names:
            dn = DATASETS[nm]["dirname"]
            if dn not in dirs:
                dirs.append(dn)
        try:
            ds_ensure_all(root, dirs, cfg.get("split", "time"), 0, False, cfg.get("datasets_raw"))
        except Exception:
            import traceback
            traceback.print_exc()
            print("!!! Dataset preparation ended with an error (see above); running what is available.")
    summaries = {}
    for nm in names:
        spec = DATASETS[nm]
        is_tf = nm == "twitter_foursquare"
        ddir = os.path.join(root, spec["dirname"])
        c = dict(cfg, mode="main", datasets=None, drive=False, graph=spec["graph"], data_dir=ddir,
                 preset=cfg["preset"] if is_tf else cfg["preset_extra"],
                 download=is_tf and not _has_data(ddir),
                 dataset_dir=ddir,
                 out_dir=cfg["out_dir"] if is_tf else f"{cfg['out_dir']}_{nm}",
                 mirror_dir=(mirror_base if is_tf else (f"{mirror_base}_{nm}" if mirror_base else None)))
        if _has_data(ddir):
            try:
                nl = _count_linked(ddir)
                print(f"  [{nm}] real pairs (IDs in both files): {nl}")
                if nl < 30:
                    print(f"!!! Dataset '{nm}' has only {nl} pairs: too few for statistics, skipping.")
                    summaries[nm] = None
                    continue
                if spec.get("cap_fraction"):
                    a_, b_ = _count_lines(os.path.join(ddir, "tt_data.txt")), _count_lines(os.path.join(ddir, "fs_data.txt"))
                    c["max_checkins"] = max(5000, int(spec["cap_fraction"] * min(a_, b_)))
                    print(f"  [{nm}] check-ins: {a_} / {b_}; subsample per repetition: {c['max_checkins']}")
            except Exception as e:
                print(f"  (check of pairs/size skipped: {type(e).__name__}: {e})")
        print("\n" + "#" * 78 + f"\n# DATASET: {nm}  ({spec['note']})\n# folder: {ddir}; graph: {spec['graph']}; results: {c['out_dir']}\n" + "#" * 78)
        if not _has_data(ddir) and not c["download"]:
            print(f"!!! Dataset '{nm}' not found in {ddir}. It was not downloaded automatically: put the raw files into <datasets_root>/raw and run again.")
            continue
        try:
            run_all(c)
        except Exception:
            import traceback
            traceback.print_exc()
            print(f"!!! Dataset '{nm}' ended with an error (see above); continuing with the next one.")
        summaries[nm] = _summary_from_tables(os.path.join(c["out_dir"], "tables.md"))
    # summary table
    L = ["## Table R. Summary across datasets (worst-case Hits@1; mean ± 95% CI over repetitions)", "",
         "Semi-synthetic datasets (kind = semi) -- the check-ins of one user are split into two \"platforms\"; "
         "this is not cross-platform, but a robustness check of the conclusions on other mobility data.", "",
         "| dataset | type | graph | no defence | density-greedy 20% | NSGA-II 20% | random 20% | global PMI 20% |",
         "|---|---|---|---|---|---|---|---|"]
    f = lambda v: "—" if v is None else f"{v[0]:.3f} ± {v[1]:.3f}"
    for nm, sm in summaries.items():
        if not sm:
            L.append(f"| {nm} | {DATASETS[nm]['kind']} | {DATASETS[nm]['graph']} | no results | | | | |")
            continue
        L.append(f"| {nm} | {DATASETS[nm]['kind']} | {DATASETS[nm]['graph']} | {f(sm['base'])} | "
                 + " | ".join(f(sm['rows'].get((0.2, k))) for k in ("density_greedy", "nsga", "random", "pmi_global")) + " |")
    md = "\n".join(L) + "\n"
    print("\n" + md)
    with open("cross_dataset_summary.md", "w", encoding="utf-8") as fo:
        fo.write(md)
    return {"summaries": summaries}


def _mount_drive():
    """True if Google Drive is available (mounted earlier or just now)."""
    if os.path.isdir("/content/drive/MyDrive"):
        return True
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        return os.path.isdir("/content/drive/MyDrive")
    except Exception as e:
        print("!" * 70)
        print(f"!!! Google Drive is NOT mounted ({type(e).__name__}: {e}).")
        print("!!! Results and datasets will go to local Colab folders and will DISAPPEAR when the session ends.")
        print("!!! Mount Drive in a separate cell (from google.colab import drive; drive.mount('/content/drive')) and run again.")
        print("!" * 70)
        return False


def run_all(cfg: dict | None = None):
    import pickle
    import traceback
    cfg = {**CONFIG, **(cfg or {})}
    global GRAPH_MODE, MAX_CHECKINS
    GRAPH_MODE = cfg["graph"]
    MAX_CHECKINS = int(cfg["max_checkins"])
    if cfg["mode"] == "all_datasets":
        return run_datasets(cfg)
    pr = PRESETS[cfg["preset"]]
    use_gnn = HAS_TORCH
    mirror = cfg.get("mirror_dir")
    if cfg["drive"]:
        if _mount_drive():
            mirror = mirror or "/content/drive/MyDrive/osint_results"
    _restore_from_mirror(cfg["out_dir"], mirror)
    print(f"=== Mode: {cfg['preset']} {pr}; torch: {HAS_TORCH}; results: {cfg['out_dir']} ===")
    if cfg["selfcheck"]:
        try:
            selfcheck(use_gnn=use_gnn)
        except Exception:
            traceback.print_exc()
            if use_gnn:
                print("\n!!! The GNN attacker failed (the error text is above, please send it). "
                      "Continuing without the GNN.\n")
                use_gnn = False
                selfcheck(use_gnn=False)
            else:
                raise
    if cfg["mode"] == "ablation_only":
        return run_ablation_only(cfg["out_dir"], range(*cfg["ablation_range"]), cfg["data_dir"], mirror)
    if cfg["mode"] == "entropy_diag" and cfg.get("diag_sets"):
        return _safe(run_entropy_diag, cfg["diag_sets"], range(cfg["holdout_seeds"]), cfg["out_dir"])
    d = find_data_dir(cfg["data_dir"])
    if d is None and cfg["download"]:
        d = ensure_dataset(cfg["dataset_dir"])
    if d is None:
        print("\nData not found: a folder containing BOTH tt_data.txt AND fs_data.txt is required.\n"
              "Enable CONFIG['download'] or set CONFIG['data_dir'].")
        return None
    print(f"\n=== Data: {d} ===")
    if cfg["mode"] == "holdout_only":
        out_h = _safe(run_holdout_stage, lambda s_: build_dataset(d, s_), range(cfg["holdout_seeds"]),
                      cfg["holdout_budgets"], cfg["out_dir"], mirror, cfg["resume"])
        if cfg["holdout_gnn"]:
            _safe(run_holdout_gnn_stage, lambda s_: build_dataset(d, s_), range(cfg["holdout_seeds"]),
                  cfg["out_dir"], mirror, cfg["resume"])
        return out_h
    if cfg["mode"] == "revision2_only":
        return _safe(run_revision2, d, range(cfg["holdout_seeds"]), cfg["out_dir"])
    if cfg["mode"] == "entropy_diag":
        return _safe(run_entropy_diag, [("data_dir", d, cfg["max_checkins"])], range(cfg["holdout_seeds"]), cfg["out_dir"])
    if cfg["mode"] == "revision_only":
        return _safe(run_revision_stage, lambda s_: build_dataset(d, s_), range(cfg["holdout_seeds"]),
                     cfg["out_dir"], mirror, cfg["resume"])
    if cfg["mode"] == "review_only":
        return _safe(run_review_stage, d, range(cfg["holdout_seeds"]), cfg["out_dir"])
    if cfg["mode"] == "holdout_gnn_only":
        return _safe(run_holdout_gnn_stage, lambda s_: build_dataset(d, s_), range(cfg["holdout_seeds"]),
                     cfg["out_dir"], mirror, cfg["resume"])
    save_run_info(cfg, pr, d, cfg["out_dir"])
    out = run_experiment(d, range(pr["seeds"]), pop=pr["pop"], gens=pr["gens"],
                         ablation=cfg["ablation"], graph_baselines=cfg["graph_baselines"],
                         scope=cfg["scope"], rank_kind=cfg["rank"],
                         ablation_seeds=cfg["ablation_seeds"], gnn_budgets=cfg["gnn_budgets"],
                         save_dir=cfg["out_dir"], resume=cfg["resume"], mirror_dir=mirror,
                         out_dir=os.path.join(cfg["out_dir"], "figures"), use_gnn=use_gnn,
                         workers=cfg.get("workers", 1))
    os.makedirs(cfg["out_dir"], exist_ok=True)
    with open(os.path.join(cfg["out_dir"], "results.pkl"), "wb") as f:
        pickle.dump(out, f)
    _safe(export_tables, cfg["out_dir"])          # results/tables.md with all tables A-H
    if cfg["holdout"]:                            # experiment H -> table I in tables.md
        out["holdout"] = _safe(run_holdout_stage, lambda s_: build_dataset(d, s_),
                               range(cfg["holdout_seeds"]), cfg["holdout_budgets"], cfg["out_dir"],
                               mirror, cfg["resume"])
        if cfg["revision"]:                       # revision stage -> tables M-Q
            out["revision"] = _safe(run_revision_stage, lambda s_: build_dataset(d, s_), range(cfg["holdout_seeds"]),
                                    cfg["out_dir"], mirror, cfg["resume"])
        if cfg["review"]:                         # subsample overlap and utility loss -> tables K, L
            out["review"] = _safe(run_review_stage, d, range(cfg["holdout_seeds"]), cfg["out_dir"])
        if cfg["holdout_gnn"]:                    # the same H, but against the external GNN -> table J
            out["holdout_gnn"] = _safe(run_holdout_gnn_stage, lambda s_: build_dataset(d, s_),
                                       range(cfg["holdout_seeds"]), cfg["out_dir"], mirror, cfg["resume"])
    _sync_to_mirror(cfg["out_dir"], mirror)
    print(f"\nSaved: {cfg['out_dir']}/results.pkl, tables.md, run_info.json and {cfg['out_dir']}/figures/"
          + (f"; copy on Drive: {mirror}" if mirror else ""))
    try:
        from IPython.display import Image, display
        for p in sorted(os.listdir(os.path.join(cfg["out_dir"], "figures"))):
            display(Image(os.path.join(cfg["out_dir"], "figures", p)))
    except Exception:
        pass
    return out


def _cli_overrides(argv=None) -> dict:
    """Command-line parameters -> CONFIG overrides. Unknown arguments (e.g. -f in Colab) are ignored."""
    import sys
    ap = argparse.ArgumentParser(description="Protecting a geolocation digital footprint against cross-platform account linkage: "
                                             "reproduction of the experiments of the article.")
    ap.add_argument("--mode", help="all_datasets | main | holdout_only | holdout_gnn_only | review_only | "
                                   "revision_only | ablation_only")
    ap.add_argument("--datasets", help="comma-separated, e.g. twitter_foursquare,xsitetraj_fs_tw (for mode=all_datasets)")
    ap.add_argument("--data-dir", help="folder with tt_data.txt and fs_data.txt (for single-dataset modes)")
    ap.add_argument("--datasets-root", help="where to download datasets / where they are located")
    ap.add_argument("--out-dir", help="results folder (default: results)")
    ap.add_argument("--preset", choices=sorted(PRESETS), help="smoke | quick | robust | final | full")
    ap.add_argument("--workers", type=int, help="number of parallel processes for seeds")
    ap.add_argument("--holdout-seeds", type=int)
    ap.add_argument("--no-fetch", action="store_true", help="do not download datasets automatically")
    ap.add_argument("--selfcheck", action="store_true", help="check on synthetic data")
    ap.add_argument("--drive", action="store_true", help="use Google Drive (Colab only)")
    a, _ = ap.parse_known_args(argv)
    o = {}
    for k in ("mode", "data_dir", "datasets_root", "out_dir", "preset", "workers", "holdout_seeds"):
        if getattr(a, k) is not None:
            o[k] = getattr(a, k)
    if a.datasets:
        o["datasets"] = [x.strip() for x in a.datasets.split(",") if x.strip()]
    if a.no_fetch:
        o["fetch"] = False
    if a.selfcheck:
        o["selfcheck"] = True
    # outside Colab Drive is not needed; in Colab the default behaviour stays (CONFIG["drive"] = True)
    if "google.colab" not in sys.modules and not a.drive:
        o["drive"] = False
    return o


if __name__ == "__main__":   # in a Colab cell this is also true; in a terminal: python osint_all_in_one.py --help
    if any(x in ("-h", "--help") for x in __import__("sys").argv[1:]):
        _cli_overrides(["--help"])
    RESULTS = run_all(_cli_overrides())
