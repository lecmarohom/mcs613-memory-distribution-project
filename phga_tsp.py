#!/usr/bin/env python3
"""
Parallel Hybrid Genetic Algorithm (PHGA) for the Travelling Salesman Problem (TSP)
====================================================================================
Based on:
    Jebari, K., Bouroumi, A., Ettouhami, A. (2011).
    "A Parallel Genetic Approach for the TSP."
    Int. J. Soft Comput., 6(3): 68-74.

Distributed Memory implementation using MPI (mpi4py).
Emulates the PVM (Parallel Virtual Machine) master-slave architecture in the paper.

Architecture (Master-Slave):
  - Rank 0 (Master): UFL_FCM_VAL clustering, GA for cluster centers,
                     Connection Scheme, result aggregation.
  - Rank 1..U (Slaves): each runs GA for one assigned cluster (sub-tour).

Algorithms implemented:
  1. UFL   - Unsupervised Fuzzy Learning          (Bouroumi et al., 2000)
  2. FCM   - Fuzzy C-Means                        (Bezdek, 1981)
  3. UFL_FCM_VAL - Combined clustering with entropy validity criterion
  4. GA for a cluster (sub-tour): PMX crossover + Swap mutation
  5. Connection Scheme: optimal edge-swapping to merge sub-tours
  6. GA for cluster centers: PMX crossover + Inversion mutation
  7. SGA  - Standard Genetic Algorithm (baseline comparison)
  8. PHGA - Full parallel algorithm (MPI)

Metrics (from paper):
  - REP (Relative Error %): Eq. 6  =>  (f* - f) / f * 100
  - Speedup:                Eq. 7  =>  T_serial / T_parallel

Usage:
  # Parallel (MPI):
  mpiexec -n <U+1> python phga_tsp.py --problem lin105
    where U = number of clusters/slaves (e.g. 5 for lin105 per Table 1)

  # Sequential (no MPI required):
  python phga_tsp.py --problem lin105 --sequential

  # Random cities (quick test):
  python phga_tsp.py --problem random --random-n 50 --sequential

  # Run all benchmark problems:
  python phga_tsp.py --all-benchmarks --sequential
"""

import argparse
import math
import os
import random
import sys
import time
import urllib.request
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Optional MPI import
# ---------------------------------------------------------------------------
try:
    from mpi4py import MPI
    MPI_AVAILABLE = True
except (ImportError, RuntimeError):
    MPI_AVAILABLE = False

# ===========================================================================
# CONSTANTS  (directly from the paper)
# ===========================================================================

# UFL_FCM_VAL parameters
M_MIN   = 1.1
M_MAX   = 3.1
M_PAS   = 0.1    # Step for fuzzifier m
PAS     = 0.01   # Step for similarity threshold seuil
S_MIN   = 0.1    # Minimum similarity threshold
S_MAX   = 0.99   # Maximum similarity threshold

# GA parameters
P_CROSSOVER = 0.8   # Crossover probability p_c
P_MUTATION  = 0.02  # Mutation probability  p_m
T_MAX       = 100   # Maximum generations per cluster GA (paper: t_max = 100)
CONDITION1_THRESHOLD = 95  # Number_of_best / N * 100 < 95

# PHGA global control
BEST_INIT   = 60     # Initial Best threshold (paper: Best = 60)
TMAX_GLOBAL = 100    # Initial tmax (paper: tmax = 100)
COUNT       = 10     # Collect from slaves every COUNT generations

# Benchmark problem data (Table 1 & 2 in the paper).
# File names match the GitHub repo: https://github.com/mastqe/tsplib
# Note: paper lists "rat738" (typo) — correct TSPLIB file is rat783 (783 cities).
#       paper lists "rL5915"       — correct TSPLIB file is rl5915  (lowercase).
BENCHMARKS: Dict[str, Dict] = {
    "lin105":  {"n": 105,   "optimal": 14379,     "num_slaves": 5},
    "a280":    {"n": 280,   "optimal": 2579,      "num_slaves": 5},
    "lin318":  {"n": 318,   "optimal": 42029,     "num_slaves": 7},
    "att532":  {"n": 532,   "optimal": 27686,     "num_slaves": 10},
    "rat783":  {"n": 783,   "optimal": 8806,      "num_slaves": 10},  # paper: rat738
    "pr1002":  {"n": 1002,  "optimal": 259045,    "num_slaves": 15},
    "nrw1379": {"n": 1379,  "optimal": 56638,     "num_slaves": 15},
    "u2319":   {"n": 2319,  "optimal": 234256,    "num_slaves": 18},
    "pcb3038": {"n": 3038,  "optimal": 137694,    "num_slaves": 20},
    "rl5915":  {"n": 5915,  "optimal": 565530,    "num_slaves": 20},  # paper: rL5915
    "pla7397": {"n": 7397,  "optimal": 23260728,  "num_slaves": 20},
}

# ===========================================================================
# TSPLIB DATA LOADER
# ===========================================================================

def load_tsplib(filepath: str) -> np.ndarray:
    """Parse a TSPLIB .tsp file and return an (n, 2) coordinate array."""
    coords: List[List[float]] = []
    in_section = False
    with open(filepath, "r") as fh:
        for raw in fh:
            line = raw.strip()
            if line in ("NODE_COORD_SECTION", "DISPLAY_DATA_SECTION"):
                in_section = True
                continue
            if line in ("EOF", "TOUR_SECTION", "EDGE_WEIGHT_SECTION"):
                in_section = False
                continue
            if in_section and line:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        coords.append([float(parts[1]), float(parts[2])])
                    except ValueError:
                        pass
    if not coords:
        raise ValueError(f"No coordinates found in {filepath}")
    return np.array(coords, dtype=float)


def download_tsplib(problem: str, data_dir: str = "tsplib_data") -> Optional[str]:
    """
    Download a TSPLIB .tsp file from the GitHub mirror and save it locally.
    Source: https://github.com/mastqe/tsplib (plain .tsp files, no compression).
    Returns the local file path, or None on failure.
    """
    os.makedirs(data_dir, exist_ok=True)
    local_tsp = os.path.join(data_dir, f"{problem}.tsp")
    if os.path.exists(local_tsp):
        return local_tsp

    url = (
        f"https://raw.githubusercontent.com/mastqe/tsplib/master/{problem}.tsp"
    )
    try:
        print(f"  Downloading {problem} from GitHub (mastqe/tsplib) ...")
        urllib.request.urlretrieve(url, local_tsp)
        print(f"  Saved to {local_tsp}")
        return local_tsp
    except Exception as exc:
        print(f"  Download failed: {exc}")
        if os.path.exists(local_tsp):
            os.remove(local_tsp)
        return None


def generate_random_cities(n: int, seed: int = 42) -> np.ndarray:
    """Generate n random (x, y) city coordinates in [0, 1000]^2."""
    rng = np.random.default_rng(seed)
    return rng.random((n, 2)) * 1000.0


# ===========================================================================
# TSP UTILITIES
# ===========================================================================

def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Vectorised Euclidean distance matrix. Returns (n, n) float64 array."""
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def tour_length(tour: List[int], dist: np.ndarray) -> float:
    """Sum of edge distances for a closed tour (last city -> first city)."""
    n = len(tour)
    return float(sum(dist[tour[i], tour[(i + 1) % n]] for i in range(n)))


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    """Scale coordinates to the [0, 1]^d hypercube."""
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo)
    return (coords - lo) / span


# ===========================================================================
# CLUSTERING: UFL - Unsupervised Fuzzy Learning  (Bouroumi et al., 2000)
# ===========================================================================

def ufl(norm_coords: np.ndarray, s_threshold: float) -> Tuple[int, np.ndarray, np.ndarray]:
    """
    UFL: Unsupervised Fuzzy Learning.

    Iterates over cities; creates a new cluster whenever the maximum
    similarity to existing centres falls below `s_threshold`.

    Similarity (Eq. 3):
        S(i, j) = 1 - d²(V_i, C_j) / 2

    Membership (Eq. 5):
        U_{i,j} = 1 - d(V_i, C_j) / sqrt(2)

    Returns:
        c      : number of clusters
        centers: (c, d) cluster prototypes
        U      : (n, c) membership matrix
    """
    n, d = norm_coords.shape
    centers = [norm_coords[0].copy()]
    c = 1

    for i in range(1, n):
        vi = norm_coords[i]
        C = np.array(centers)                           # (c, d)
        dists_sq = ((vi - C) ** 2).sum(axis=1)         # (c,)
        sims = 1.0 - dists_sq / 2.0                    # Eq. 3

        best_j = int(np.argmax(sims))
        if sims[best_j] < s_threshold:
            # New cluster
            centers.append(vi.copy())
            c += 1
        else:
            # Update cluster centre (online average)
            alpha = 0.1
            centers[best_j] = (1 - alpha) * centers[best_j] + alpha * vi

    centers_arr = np.array(centers)   # (c, d)

    # Membership matrix - Eq. 5: U_{i,j} = max(0, 1 - d(V_i, C_j) / sqrt(2))
    diff = norm_coords[:, np.newaxis, :] - centers_arr[np.newaxis, :, :]  # (n, c, d)
    dists = np.sqrt((diff ** 2).sum(axis=-1))                              # (n, c)
    U = np.clip(1.0 - dists / math.sqrt(2), 0.0, 1.0)

    # Row-normalise so each city sums to 1
    row_sums = U.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    U = U / row_sums

    return c, centers_arr, U


# ===========================================================================
# CLUSTERING: FCM - Fuzzy C-Means  (Bezdek, 1981)
# ===========================================================================

def fcm(
    norm_coords: np.ndarray,
    c: int,
    m: float,
    max_iter: int = 50,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standard Fuzzy C-Means.

    Centre update (Eq. 4):
        C_j = sum_k (U_{k,j}^m * V_k) / sum_k (U_{k,j}^m)

    Membership update:
        U_{i,j} = 1 / sum_k (d_{ij} / d_{ik}) ^ (2 / (m-1))

    Returns:
        centers: (c, d) array of cluster prototypes
        U      : (n, c) fuzzy membership matrix
    """
    n, d = norm_coords.shape
    # Random initialisation (Dirichlet for valid membership)
    rng = np.random.default_rng()
    U = rng.dirichlet(np.ones(c), n).astype(float)  # (n, c)

    exp = 2.0 / (m - 1.0)

    for _ in range(max_iter):
        U_prev = U.copy()

        # Update centres - vectorised Eq. 4
        U_m = U ** m                            # (n, c)
        denom = U_m.sum(axis=0)                 # (c,)
        denom = np.where(denom == 0, 1e-10, denom)
        centers = (U_m.T @ norm_coords) / denom[:, np.newaxis]  # (c, d)

        # Update membership - vectorised
        diff = norm_coords[:, np.newaxis, :] - centers[np.newaxis, :, :]  # (n, c, d)
        dists = np.sqrt((diff ** 2).sum(axis=-1))   # (n, c)
        dists = np.maximum(dists, 1e-10)

        # Ratio matrix: ratio[i, j, k] = dists[i, j] / dists[i, k]
        ratio = dists[:, :, np.newaxis] / dists[:, np.newaxis, :]  # (n, c, c)
        U = 1.0 / np.sum(ratio ** exp, axis=2)      # (n, c)

        # Handle numerical issues: rows that are all zero
        row_sums = U.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1.0, row_sums)
        U = U / row_sums

        if np.max(np.abs(U - U_prev)) < eps:
            break

    return centers, U


# ===========================================================================
# CLUSTERING: UFL_FCM_VAL - Combined Clustering with Entropy Validity
# ===========================================================================

def partition_entropy(U: np.ndarray, c: int) -> float:
    """
    Partition entropy (Eq. 2):
        h(U) = -1/log(c) * 1/n * sum_i sum_j [ u_ij * log(u_ij) ]
    Lower entropy -> crisper (better) partition.
    """
    if c <= 1:
        return 0.0
    n = U.shape[0]
    eps = 1e-12
    h = -1.0 / math.log(c) * (1.0 / n) * float(np.sum(U * np.log(np.maximum(U, eps))))
    return h


def ufl_fcm_val(
    coords: np.ndarray,
    m_min: float = M_MIN,
    m_max: float = M_MAX,
    m_pas: float = M_PAS,
    s_min: float = S_MIN,
    s_max: float = S_MAX,
    pas: float = PAS,
    verbose: bool = False,
) -> Tuple[int, np.ndarray, np.ndarray, List[List[int]]]:
    """
    UFL_FCM_VAL: Grid-search over fuzzifier m and similarity threshold seuil.
    Keeps the clustering with minimum partition entropy (Eq. 2).

    To keep runtime practical, the seuil grid is coarsened for large n.

    Returns:
        c_star      : optimal number of clusters
        centers_star: (c_star, d) cluster centres
        U_star      : (n, c_star) membership matrix
        clusters    : list of city-index lists, one per cluster
    """
    norm_coords = normalize_coords(coords)
    n = len(coords)

    # Coarsen search for large instances
    effective_pas = max(pas, 0.05) if n > 300 else pas
    effective_m_pas = max(m_pas, 0.5) if n > 300 else m_pas

    m_vals = np.arange(m_min, m_max + effective_m_pas / 2, effective_m_pas)
    s_vals = np.arange(s_min, s_max + effective_pas / 2, effective_pas)

    h_min = float("inf")
    c_star: int = 5
    centers_star: Optional[np.ndarray] = None
    U_star: Optional[np.ndarray] = None

    for m in m_vals:
        for seuil in s_vals:
            # --- UFL phase ---
            c, _, _ = ufl(norm_coords, seuil)

            # Skip degenerate partitions
            if c < 2 or c > max(2, n // 4):
                continue

            # --- FCM phase ---
            try:
                centers_fcm, U_fcm = fcm(norm_coords, c, m)
            except Exception:
                continue

            # --- Validity (entropy) ---
            h = partition_entropy(U_fcm, c)
            if verbose:
                print(f"    m={m:.1f}, seuil={seuil:.2f}, c={c}, h={h:.4f}")

            if h < h_min:
                h_min = h
                c_star = c
                centers_star = centers_fcm
                U_star = U_fcm

    # Fallback if nothing valid found
    if centers_star is None:
        c_star = 5
        centers_star, U_star = fcm(norm_coords, c_star, 2.0)

    # Hard assignment: city -> cluster with highest membership
    assignments = np.argmax(U_star, axis=1)
    clusters_raw: List[List[int]] = [[] for _ in range(c_star)]
    for idx, cid in enumerate(assignments):
        clusters_raw[cid].append(idx)

    # Remove empty clusters
    clusters = [cl for cl in clusters_raw if len(cl) > 0]
    c_star = len(clusters)

    return c_star, centers_star, U_star, clusters


# ===========================================================================
# GA OPERATORS
# ===========================================================================

def pmx_crossover(
    p1: List[int], p2: List[int]
) -> Tuple[List[int], List[int]]:
    """
    Partially-Matched Crossover (PMX) - Larranaga et al., 1999.

    1. Pick crossover points A, B at random (1 ≤ A ≤ B ≤ S).
    2. Copy segment [A..B] from P1 into child.
    3. Outside [A..B]: copy from P2 cities not already present.
    4. Fill remaining gaps with yet-unused cities.
    """
    n = len(p1)
    if n <= 2:
        return p1[:], p2[:]

    a, b = sorted(random.sample(range(n), 2))

    def build_child(parent_a: List[int], parent_b: List[int]) -> List[int]:
        child = [-1] * n
        child[a : b + 1] = parent_a[a : b + 1]
        segment_set = set(child[a : b + 1])

        for i in list(range(0, a)) + list(range(b + 1, n)):
            if parent_b[i] not in segment_set:
                child[i] = parent_b[i]
                segment_set.add(parent_b[i])

        # Fill remaining gaps using positions from parent_b
        missing = [x for x in parent_b if x not in segment_set]
        mi = 0
        for i in range(n):
            if child[i] == -1:
                child[i] = missing[mi]
                mi += 1
        return child

    return build_child(p1, p2), build_child(p2, p1)


def swap_mutation(tour: List[int]) -> List[int]:
    """
    Swap Mutation (Fogel, 1993): choose two positions A, B and swap them.
    """
    n = len(tour)
    if n < 2:
        return tour[:]
    a, b = random.sample(range(n), 2)
    mutant = tour[:]
    mutant[a], mutant[b] = mutant[b], mutant[a]
    return mutant


def inversion_mutation(tour: List[int]) -> List[int]:
    """
    Inversion Mutation (Fogel, 1993): select a sub-segment, reverse it.
    Used for the GA on cluster centres (master GA).
    """
    n = len(tour)
    if n < 3:
        return tour[:]
    a, b = sorted(random.sample(range(n), 2))
    mutant = tour[:]
    mutant[a : b + 1] = mutant[a : b + 1][::-1]
    return mutant


def tournament_selection_modified(
    population: List[List[int]],
    fitnesses: List[float],
    k: int = 3,
) -> List[List[int]]:
    """
    Tournament Selection Modified (TOSM, paper §GA for a cluster).

    Each tournament round:
      1. Shuffle a slot array T_slots.
      2. Run k-way tournaments; winner enters T_ind_Winner.
      3. Best individual from sorted list also enters T_ind_Winner.
    This guards the global best each iteration.
    """
    n = len(population)
    k = max(2, min(k, n))

    sorted_idx = sorted(range(n), key=lambda i: fitnesses[i])  # best first

    selected: List[List[int]] = []
    preserve_ptr = 0
    indices = list(range(n))

    while len(selected) < n:
        random.shuffle(indices)
        for j in range(0, n - k + 1, k):
            if len(selected) >= n:
                break
            group = indices[j : j + k]
            winner = min(group, key=lambda i: fitnesses[i])
            selected.append(population[winner][:])

            # Add best-preserved individual (the "modified" part)
            if preserve_ptr < len(sorted_idx) and len(selected) < n:
                selected.append(population[sorted_idx[preserve_ptr]][:])
                preserve_ptr += 1

    return selected[:n]


def pct_best(fitnesses: List[float], margin: float = 0.01) -> float:
    """
    Compute Number_of_best / N * 100.
    "Best" = within `margin` relative to the minimum fitness.
    """
    if not fitnesses:
        return 0.0
    best = min(fitnesses)
    threshold = best * (1.0 + margin)
    count = sum(1 for f in fitnesses if f <= threshold)
    return count / len(fitnesses) * 100.0


# ===========================================================================
# GA FOR A CLUSTER  (Slave computation)
# ===========================================================================

def ga_for_cluster(
    city_indices: List[int],
    dist: np.ndarray,
    pop_size: int = 200,
    p_c: float = P_CROSSOVER,
    p_m: float = P_MUTATION,
    t_max: int = T_MAX,
) -> Tuple[List[int], float]:
    """
    Genetic Algorithm for a single cluster (sub-tour).

    Encoding : ordinal permutation of local indices 0 .. s-1  (Kargupta et al., 1992)
    Selection: Modified tournament selection (TOSM)
    Crossover: PMX with probability p_c
    Mutation : Swap mutation with probability p_m
    Replacement: Generational with elitism (best individual always survives)

    Returns:
        best_local_tour : list of *local* indices (0-based within cluster)
        best_length     : tour distance using global distance matrix
    """
    s = len(city_indices)

    # Degenerate case
    if s <= 2:
        local_tour = list(range(s))
        length = sum(
            dist[city_indices[local_tour[i]], city_indices[local_tour[(i + 1) % s]]]
            for i in range(s)
        )
        return local_tour, float(length)

    # Sub-matrix for this cluster (for fast evaluation)
    global_ids = np.array(city_indices)
    sub_dist = dist[np.ix_(global_ids, global_ids)]  # (s, s)

    def eval_local(tour: List[int]) -> float:
        return float(sum(sub_dist[tour[i], tour[(i + 1) % s]] for i in range(s)))

    # Initialise random population (permutations of 0..s-1)
    population: List[List[int]] = [
        list(np.random.permutation(s)) for _ in range(pop_size)
    ]
    fitnesses = [eval_local(ind) for ind in population]

    best_idx = int(np.argmin(fitnesses))
    best_local_tour = population[best_idx][:]
    best_length = fitnesses[best_idx]

    t = 0
    while pct_best(fitnesses) < CONDITION1_THRESHOLD and t < t_max:
        t += 1

        # Selection
        new_pop = tournament_selection_modified(population, fitnesses)

        # Crossover
        children: List[List[int]] = []
        for i in range(0, len(new_pop) - 1, 2):
            if random.random() < p_c:
                c1, c2 = pmx_crossover(new_pop[i], new_pop[i + 1])
            else:
                c1, c2 = new_pop[i][:], new_pop[i + 1][:]
            children.extend([c1, c2])
        if len(new_pop) % 2 == 1:
            children.append(new_pop[-1][:])

        # Mutation
        for i in range(len(children)):
            if random.random() < p_m:
                children[i] = swap_mutation(children[i])

        # Generational replacement with elitism
        old_best_fit = min(fitnesses)
        old_best_ind = population[int(np.argmin(fitnesses))][:]

        population = children[:pop_size]
        fitnesses = [eval_local(ind) for ind in population]

        worst_idx = int(np.argmax(fitnesses))
        if old_best_fit < fitnesses[worst_idx]:
            population[worst_idx] = old_best_ind
            fitnesses[worst_idx] = old_best_fit

        current_best = min(fitnesses)
        if current_best < best_length:
            best_length = current_best
            best_local_tour = population[int(np.argmin(fitnesses))][:]

    return best_local_tour, best_length


# ===========================================================================
# CONNECTION SCHEME
# ===========================================================================

def merge_two_tours(
    t1: List[int], t2: List[int], dist: np.ndarray
) -> List[int]:
    """
    Merge two cyclic sub-tours into one by removing one edge from each
    and reconnecting with two new edges (optimal 2-opt bridge).

    For each edge (a1,b1) in t1 and (a2,b2) in t2:
        Option 1: remove a1-b1, a2-b2; add a1-a2, b1-b2
        Option 2: remove a1-b1, a2-b2; add a1-b2, b1-a2

    The option that minimises the total added distance is chosen.
    """
    n1, n2 = len(t1), len(t2)
    best_delta = float("inf")
    best_i, best_j, best_opt = 0, 0, 1

    for i in range(n1):
        a1 = t1[i]
        b1 = t1[(i + 1) % n1]
        for j in range(n2):
            a2 = t2[j]
            b2 = t2[(j + 1) % n2]

            d_rm = dist[a1, b1] + dist[a2, b2]

            delta1 = dist[a1, a2] + dist[b1, b2] - d_rm   # option 1
            delta2 = dist[a1, b2] + dist[b1, a2] - d_rm   # option 2

            if delta1 < best_delta:
                best_delta, best_i, best_j, best_opt = delta1, i, j, 1
            if delta2 < best_delta:
                best_delta, best_i, best_j, best_opt = delta2, i, j, 2

    i, j = best_i, best_j

    # Reorder t1 to start at b1: [b1, ..., a1]
    t1_path = t1[(i + 1) % n1 :] + t1[: (i + 1) % n1]
    # Reorder t2 to start at b2: [b2, ..., a2]
    t2_path = t2[(j + 1) % n2 :] + t2[: (j + 1) % n2]

    if best_opt == 1:
        # New edges: a1->a2, b2->b1  ⟹  [b1,...,a1] + reversed([b2,...,a2])
        return t1_path + t2_path[::-1]
    else:
        # New edges: a1->b2, a2->b1  ⟹  [b1,...,a1] + [b2,...,a2]
        return t1_path + t2_path


def connection_scheme(
    sub_tours: List[List[int]],
    cluster_order: List[int],
    dist: np.ndarray,
) -> List[int]:
    """
    Connection Scheme (paper §Connection of Clusters):

    Iteratively merges sub-tours following `cluster_order` using the
    optimal 2-opt bridge (merge_two_tours).

    Returns the merged global tour.
    """
    if not sub_tours:
        return []
    if len(sub_tours) == 1:
        return sub_tours[0][:]

    # Re-order sub-tours according to cluster_order
    available = list(range(len(sub_tours)))
    order = [x for x in cluster_order if x in available]
    remaining = [x for x in available if x not in order]
    order = order + remaining  # ensure all included

    current = sub_tours[order[0]][:]
    for k in range(1, len(order)):
        nxt = sub_tours[order[k]]
        if not nxt:
            continue
        current = merge_two_tours(current, nxt, dist)

    return current


# ===========================================================================
# GA FOR CLUSTER CENTRES  (Master computation)
# ===========================================================================

def ga_for_cluster_centers(
    cluster_centers: np.ndarray,
    dist_centers: np.ndarray,
    pop_size: int = 100,
    p_c: float = P_CROSSOVER,
    p_m: float = P_MUTATION,
    t_max: int = T_MAX,
) -> List[int]:
    """
    GA that finds the optimal ordering (tour) of cluster centres.

    Differences from GA_for_cluster:
      - Individuals are permutations of cluster indices (not city indices).
      - Mutation: Inversion mutation (not Swap mutation).

    Returns:
        best_order: list of cluster indices in optimal visit order.
    """
    c = len(cluster_centers)
    if c <= 2:
        return list(range(c))

    def eval_order(order: List[int]) -> float:
        return float(sum(
            dist_centers[order[i], order[(i + 1) % c]] for i in range(c)
        ))

    population: List[List[int]] = [
        list(np.random.permutation(c)) for _ in range(pop_size)
    ]
    fitnesses = [eval_order(ind) for ind in population]

    best_order = population[int(np.argmin(fitnesses))][:]
    best_length = min(fitnesses)

    t = 0
    while pct_best(fitnesses) < CONDITION1_THRESHOLD and t < t_max:
        t += 1

        new_pop = tournament_selection_modified(population, fitnesses)

        children: List[List[int]] = []
        for i in range(0, len(new_pop) - 1, 2):
            if random.random() < p_c:
                c1, c2 = pmx_crossover(new_pop[i], new_pop[i + 1])
            else:
                c1, c2 = new_pop[i][:], new_pop[i + 1][:]
            children.extend([c1, c2])
        if len(new_pop) % 2 == 1:
            children.append(new_pop[-1][:])

        for i in range(len(children)):
            if random.random() < p_m:
                children[i] = inversion_mutation(children[i])  # ← inversion

        old_best_fit = min(fitnesses)
        old_best_ind = population[int(np.argmin(fitnesses))][:]

        population = children[:pop_size]
        fitnesses = [eval_order(ind) for ind in population]

        worst_idx = int(np.argmax(fitnesses))
        if old_best_fit < fitnesses[worst_idx]:
            population[worst_idx] = old_best_ind
            fitnesses[worst_idx] = old_best_fit

        cur_best = min(fitnesses)
        if cur_best < best_length:
            best_length = cur_best
            best_order = population[int(np.argmin(fitnesses))][:]

    return best_order


# ===========================================================================
# STANDARD GENETIC ALGORITHM  (SGA - sequential baseline)
# ===========================================================================

def sga(
    coords: np.ndarray,
    dist: np.ndarray,
    pop_size: int = 500,
    p_c: float = P_CROSSOVER,
    p_m: float = P_MUTATION,
    t_max: int = 1000,
) -> Tuple[List[int], float, float]:
    """
    Standard (sequential) GA for TSP. Used as baseline (paper Table 1, Table 2).

    Returns: best_tour, best_length, wall_clock_time
    """
    n = len(coords)
    t0 = time.perf_counter()

    population: List[List[int]] = [
        list(np.random.permutation(n)) for _ in range(pop_size)
    ]
    fitnesses = [tour_length(ind, dist) for ind in population]

    best_tour = population[int(np.argmin(fitnesses))][:]
    best_length = min(fitnesses)

    t = 0
    while pct_best(fitnesses) < CONDITION1_THRESHOLD and t < t_max:
        t += 1

        new_pop = tournament_selection_modified(population, fitnesses)

        children: List[List[int]] = []
        for i in range(0, len(new_pop) - 1, 2):
            if random.random() < p_c:
                c1, c2 = pmx_crossover(new_pop[i], new_pop[i + 1])
            else:
                c1, c2 = new_pop[i][:], new_pop[i + 1][:]
            children.extend([c1, c2])
        if len(new_pop) % 2 == 1:
            children.append(new_pop[-1][:])

        for i in range(len(children)):
            if random.random() < p_m:
                children[i] = swap_mutation(children[i])

        old_best_fit = min(fitnesses)
        old_best_ind = population[int(np.argmin(fitnesses))][:]

        population = children[:pop_size]
        fitnesses = [tour_length(ind, dist) for ind in population]

        worst_idx = int(np.argmax(fitnesses))
        if old_best_fit < fitnesses[worst_idx]:
            population[worst_idx] = old_best_ind
            fitnesses[worst_idx] = old_best_fit

        cur_best = min(fitnesses)
        if cur_best < best_length:
            best_length = cur_best
            best_tour = population[int(np.argmin(fitnesses))][:]

    return best_tour, best_length, time.perf_counter() - t0


# ===========================================================================
# PHGA - Sequential fallback  (no MPI)
# ===========================================================================

def phga_sequential(
    coords: np.ndarray,
    dist: np.ndarray,
    pop_size: int = 200,
    verbose: bool = True,
) -> Tuple[List[int], float, float]:
    """
    Sequential PHGA: runs all phases in order (no parallelism).
    Useful for testing on single machines without MPI.

    Returns: best_tour, best_length, wall_clock_time
    """
    t0 = time.perf_counter()
    n = len(coords)
    if verbose:
        print(f"  [PHGA-seq] {n} cities - clustering ...")

    # Phase 1: Clustering
    c_star, centers_star, U_star, clusters = ufl_fcm_val(coords)
    if verbose:
        sizes = [len(cl) for cl in clusters]
        print(f"  [PHGA-seq] {c_star} clusters: sizes {sizes}")

    # Phase 2: GA for cluster centres (optimal ordering)
    cluster_coords = np.array(
        [coords[cl].mean(axis=0) for cl in clusters]
    )
    dist_centers = compute_distance_matrix(cluster_coords)
    cluster_order = ga_for_cluster_centers(
        cluster_coords, dist_centers, pop_size=min(pop_size, 100)
    )

    # Phase 3: GA per cluster (sequential emulation of parallel slaves)
    sub_tours: List[List[int]] = []
    for idx, cluster in enumerate(clusters):
        if verbose:
            print(f"  [PHGA-seq] GA cluster {idx + 1}/{c_star} "
                  f"({len(cluster)} cities) ...")
        local_tour, _ = ga_for_cluster(
            cluster, dist, pop_size=min(pop_size, 200), t_max=T_MAX
        )
        global_sub = [cluster[i] for i in local_tour]
        sub_tours.append(global_sub)

    # Phase 4: Connection Scheme
    if verbose:
        print("  [PHGA-seq] Connecting sub-tours ...")
    global_tour = connection_scheme(sub_tours, cluster_order, dist)

    if not global_tour:
        global_tour = list(range(n))  # failsafe

    length = tour_length(global_tour, dist)
    elapsed = time.perf_counter() - t0

    if verbose:
        print(f"  [PHGA-seq] Tour length = {length:.2f}  time = {elapsed:.2f}s")

    return global_tour, length, elapsed


# ===========================================================================
# PHGA - MPI Master  (Rank 0)
# ===========================================================================

def phga_master(
    coords: np.ndarray,
    dist: np.ndarray,
    comm,
    size: int,
    pop_size: int = 200,
) -> Tuple[List[int], float, float]:
    """
    PHGA Master (MPI rank 0).

    Protocol:
      1. Cluster cities with UFL_FCM_VAL.
      2. Broadcast number of clusters U; send each slave its city list.
      3. Loop (up to tmax generations):
           a. Run GA for cluster centres (master-side).
           b. Every COUNT generations: recv sub-tours from all slaves,
              run Connection Scheme, update global best.
           c. Broadcast updated (Best, tmax, continue) to slaves.
      4. Signal slaves to stop; return best tour.

    Returns: best_tour, best_length, wall_clock_time
    """
    t0 = time.perf_counter()
    num_slaves = size - 1

    print(f"[Master] PHGA starting - {len(coords)} cities, {num_slaves} slave(s)")

    # ---- Clustering --------------------------------------------------------
    print("[Master] Running UFL_FCM_VAL ...")
    c_star, centers_star, U_star, clusters = ufl_fcm_val(coords)
    print(f"[Master] {c_star} clusters: {[len(c) for c in clusters]}")

    # Limit to available slaves
    while len(clusters) > num_slaves and num_slaves > 0:
        # Merge smallest two clusters
        sizes = [len(c) for c in clusters]
        i_min = int(np.argmin(sizes))
        # Find nearest cluster to merge with
        cl_coords = np.array([coords[cl].mean(axis=0) for cl in clusters])
        dists_to_others = [
            np.linalg.norm(cl_coords[i_min] - cl_coords[j])
            if j != i_min else float("inf")
            for j in range(len(clusters))
        ]
        j_min = int(np.argmin(dists_to_others))
        clusters[j_min] = clusters[i_min] + clusters[j_min]
        clusters.pop(i_min)

    c_star = len(clusters)
    print(f"[Master] Adjusted to {c_star} clusters for {num_slaves} slaves")

    # Cluster centres for master GA
    cluster_coords = np.array([coords[cl].mean(axis=0) for cl in clusters])
    dist_centers = compute_distance_matrix(cluster_coords)

    # ---- Send cluster assignments to slaves --------------------------------
    for slave_rank in range(1, size):
        cluster_idx = (slave_rank - 1) % c_star
        payload = {
            "city_indices": clusters[cluster_idx],
            "dist": dist,
            "pop_size": pop_size,
            "p_c": P_CROSSOVER,
            "p_m": P_MUTATION,
            "t_max": T_MAX,
        }
        comm.send(payload, dest=slave_rank, tag=1)
        print(f"[Master] -> Slave {slave_rank}: cluster {cluster_idx} "
              f"({len(clusters[cluster_idx])} cities)")

    # ---- Main PHGA loop ----------------------------------------------------
    best_global_tour: Optional[List[int]] = None
    best_global_length = float("inf")

    Best = BEST_INIT
    tmax = TMAX_GLOBAL
    generation = 0

    while generation <= tmax:
        generation += 1

        # Master runs GA for cluster centres (Eq. connection ordering)
        cluster_order = ga_for_cluster_centers(
            cluster_coords, dist_centers,
            pop_size=min(pop_size, 100), t_max=20
        )

        # Every COUNT generations: collect sub-tours from slaves
        if generation % COUNT == 0 or generation == tmax:
            sub_tours: List[List[int]] = []
            for slave_rank in range(1, size):
                result = comm.recv(source=slave_rank, tag=2)
                if result is not None:
                    sub_tours.append(result["global_tour"])

            if sub_tours:
                global_tour = connection_scheme(sub_tours, cluster_order, dist)
                if global_tour:
                    gl = tour_length(global_tour, dist)
                    if gl < best_global_length:
                        best_global_length = gl
                        best_global_tour = global_tour[:]
                    print(f"[Master] Gen {generation}: "
                          f"length={gl:.2f}  best={best_global_length:.2f}")

            # Update PHGA parameters (paper §PHGA pseudocode)
            if Best <= 96:
                Best += 10
                tmax += 300

        # Broadcast updated parameters to all slaves
        keep_going = generation < tmax
        update = {"Best": Best, "tmax": tmax, "continue": keep_going}
        for slave_rank in range(1, size):
            comm.send(update, dest=slave_rank, tag=3)

        if not keep_going:
            break

    # Fallback if no tour collected
    if best_global_tour is None:
        best_global_tour = list(range(len(coords)))
        best_global_length = tour_length(best_global_tour, dist)

    return best_global_tour, best_global_length, time.perf_counter() - t0


# ===========================================================================
# PHGA - MPI Slave  (Rank 1..U)
# ===========================================================================

def phga_slave(comm, rank: int) -> None:
    """
    PHGA Slave (MPI rank ≥ 1).

    Protocol:
      1. Receive cluster assignment from master.
      2. Loop:
           a. Run GA for sub-tour (GA_for_a_cluster).
           b. Send best sub-tour to master.
           c. Receive updated parameters.
           d. If continue=False, stop.
    """
    # Receive cluster assignment
    data = comm.recv(source=0, tag=1)
    if data is None:
        return

    city_indices: List[int] = data["city_indices"]
    dist: np.ndarray = data["dist"]
    pop_size: int = data["pop_size"]
    p_c: float = data["p_c"]
    p_m: float = data["p_m"]
    t_max: int = data["t_max"]

    print(f"[Slave {rank}] Received cluster of {len(city_indices)} cities")

    local_best_tour: Optional[List[int]] = None
    local_best_length = float("inf")
    continue_flag = True

    while continue_flag:
        # Run GA for this cluster's sub-tour
        local_tour, local_len = ga_for_cluster(
            city_indices, dist, pop_size=pop_size,
            p_c=p_c, p_m=p_m, t_max=t_max
        )

        if local_len < local_best_length:
            local_best_length = local_len
            local_best_tour = local_tour[:]

        # Convert local indices -> global city indices
        global_tour = [city_indices[i] for i in (local_best_tour or local_tour)]

        # Send result to master (every iteration - master buffers if not ready)
        comm.send({"global_tour": global_tour, "rank": rank}, dest=0, tag=2)

        # Receive updated parameters from master
        update = comm.recv(source=0, tag=3)
        continue_flag = update.get("continue", False)

        # Optionally extend local GA's t_max as per paper's tmax+300
        t_max = min(t_max + 10, 500)

    print(f"[Slave {rank}] Done. Best sub-tour length: {local_best_length:.2f}")


# ===========================================================================
# METRICS  (Equations 6 and 7 from the paper)
# ===========================================================================

def relative_error_percentage(f_star: float, f_opt: float) -> float:
    """
    REP - Eq. 6: Δf/f = (f* − f) / f * 100
      f* = solution found by algorithm
      f  = known optimal
    """
    if f_opt == 0:
        return 0.0
    return abs(f_star - f_opt) / f_opt * 100.0


def speedup(t_serial: float, t_parallel: float) -> float:
    """
    Speedup - Eq. 7: S_p = T_s / T_p
    """
    if t_parallel <= 0:
        return float("inf")
    return t_serial / t_parallel


# ===========================================================================
# EXPERIMENT RUNNER
# ===========================================================================

def run_experiment(
    problem_name: str,
    coords: np.ndarray,
    dist: np.ndarray,
    known_optimal: float,
    pop_size: int = 200,
    use_mpi: bool = False,
    comm=None,
    rank: int = 0,
    size: int = 1,
) -> Dict:
    """
    Run SGA (baseline) and PHGA on a single TSP problem.
    Returns a results dict (only populated on rank 0).
    """
    results: Dict = {
        "problem": problem_name,
        "n_cities": len(coords),
        "known_optimal": known_optimal,
    }

    # ---- SGA baseline (rank 0 only) ----------------------------------------
    if rank == 0:
        print(f"\n{'-'*60}")
        print(f" Problem : {problem_name}  ({len(coords)} cities)")
        print(f" Optimal : {known_optimal}")
        print(f"{'-'*60}")
        print(" Running SGA (baseline) ...")
        sga_tour, sga_len, sga_time = sga(coords, dist, pop_size=pop_size)
        sga_rep = relative_error_percentage(sga_len, known_optimal)
        results.update({
            "sga_length": sga_len,
            "sga_rep": sga_rep,
            "sga_time": sga_time,
        })
        print(f"  SGA  -> length={sga_len:.2f}  REP={sga_rep:.2f}%  "
              f"time={sga_time:.2f}s")

    # ---- PHGA ---------------------------------------------------------------
    if use_mpi and MPI_AVAILABLE:
        if rank == 0:
            print(" Running PHGA (MPI) ...")
            phga_tour, phga_len, phga_time = phga_master(
                coords, dist, comm, size, pop_size
            )
        else:
            phga_slave(comm, rank)
            return {}   # slaves return nothing
    else:
        if rank == 0:
            print(" Running PHGA (sequential) ...")
            phga_tour, phga_len, phga_time = phga_sequential(
                coords, dist, pop_size=pop_size
            )

    if rank == 0:
        phga_rep = relative_error_percentage(phga_len, known_optimal)
        sp = speedup(results.get("sga_time", phga_time), phga_time)
        results.update({
            "phga_length": phga_len,
            "phga_rep": phga_rep,
            "phga_time": phga_time,
            "speedup": sp,
        })
        print(f"  PHGA -> length={phga_len:.2f}  REP={phga_rep:.2f}%  "
              f"time={phga_time:.2f}s  speedup={sp:.2f}x")

    return results


def print_results_tables(all_results: List[Dict]) -> None:
    """
    Print Table 1 (REP comparison) and Table 2 (Speedup),
    mirroring the format in the paper.
    """
    sep = "-" * 72
    print(f"\n{'='*72}")
    print("  Table 1 - Relative Error in Percentage (REP)  [paper Eq. 6]")
    print(f"{'='*72}")
    print(f"  {'Problem':<12} {'N':>6}  {'Optimal':>12}  "
          f"{'PHGA REP':>10}  {'SGA REP':>10}")
    print(sep)
    for r in all_results:
        phga_rep = r.get("phga_rep", float("nan"))
        sga_rep  = r.get("sga_rep",  float("nan"))
        print(f"  {r['problem']:<12} {r['n_cities']:>6}  {r['known_optimal']:>12}  "
              f"{phga_rep:>10.2f}  {sga_rep:>10.2f}")

    print(f"\n{'='*40}")
    print("  Table 2 - Speedup  [paper Eq. 7]")
    print(f"{'='*40}")
    print(f"  {'Problem':<12}  {'Speedup':>10}")
    print("-" * 30)
    for r in all_results:
        sp = r.get("speedup", float("nan"))
        print(f"  {r['problem']:<12}  {sp:>10.2f}")
    print()


# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PHGA - Parallel Hybrid GA for TSP (Jebari et al., 2011)"
    )
    parser.add_argument(
        "--problem", default="lin105",
        choices=list(BENCHMARKS.keys()) + ["random"],
        help="TSP benchmark problem or 'random'",
    )
    parser.add_argument(
        "--tsp-file", default=None,
        help="Path to a local TSPLIB .tsp file (overrides --problem)",
    )
    parser.add_argument(
        "--random-n", type=int, default=50,
        help="Number of cities when --problem random (default: 50)",
    )
    parser.add_argument(
        "--pop-size", type=int, default=200,
        help="GA population size (paper uses 500/1000/2000; default: 200)",
    )
    parser.add_argument(
        "--sequential", action="store_true",
        help="Force sequential mode even if MPI is available",
    )
    parser.add_argument(
        "--all-benchmarks", action="store_true",
        help="Run all 11 TSPLIB benchmark problems from the paper",
    )
    parser.add_argument(
        "--data-dir", default="tsplib_data",
        help="Directory for TSPLIB data files (default: tsplib_data)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- MPI setup ---------------------------------------------------------
    if MPI_AVAILABLE and not args.sequential:
        comm  = MPI.COMM_WORLD
        rank  = comm.Get_rank()
        size  = comm.Get_size()
        use_mpi = (size > 1)
    else:
        comm, rank, size, use_mpi = None, 0, 1, False

    if rank == 0:
        print("=" * 60)
        print("  PHGA: Parallel Hybrid Genetic Algorithm for TSP")
        print("  Jebari, Bouroumi, Ettouhami - Int. J. Soft Comput. 2011")
        print(f"  MPI : {'available' if MPI_AVAILABLE else 'not installed'}")
        print(f"  Mode: {'MPI parallel' if use_mpi else 'sequential'}")
        print(f"  Processes: {size}")
        print("=" * 60)

    # ---- Determine which problems to run -----------------------------------
    if args.all_benchmarks:
        problems = list(BENCHMARKS.keys())
    elif args.problem == "random":
        problems = ["random"]
    else:
        problems = [args.problem]

    all_results: List[Dict] = []

    for prob_name in problems:
        # ---- Load / generate city data (only on rank 0, then broadcast) ----
        if rank == 0:
            if prob_name == "random":
                coords = generate_random_cities(args.random_n, seed=args.seed)
                known_opt = 0.0
                print(f"\nGenerated {args.random_n} random cities.")

            elif args.tsp_file:
                coords = load_tsplib(args.tsp_file)
                known_opt = float(BENCHMARKS.get(prob_name, {}).get("optimal", 0))

            else:
                # Try local file -> download -> random fallback
                local = os.path.join(args.data_dir, f"{prob_name}.tsp")
                if not os.path.exists(local):
                    print(f"\nAttempting download for {prob_name} ...")
                    local = download_tsplib(prob_name, args.data_dir)

                if local and os.path.exists(local):
                    print(f"Loading {local} ...")
                    coords = load_tsplib(local)
                else:
                    n_fallback = BENCHMARKS[prob_name]["n"]
                    print(f"Using random {n_fallback} cities as fallback.")
                    coords = generate_random_cities(n_fallback, seed=args.seed)

                known_opt = float(BENCHMARKS[prob_name]["optimal"])

            dist = compute_distance_matrix(coords)
            print(f"Distance matrix computed ({len(coords)}x{len(coords)}).")
        else:
            coords = None
            dist    = None
            known_opt = 0.0

        # Broadcast to all MPI ranks
        if use_mpi:
            coords    = comm.bcast(coords,    root=0)
            dist      = comm.bcast(dist,      root=0)
            known_opt = comm.bcast(known_opt, root=0)

        # ---- Run experiment -------------------------------------------------
        result = run_experiment(
            problem_name=prob_name,
            coords=coords,
            dist=dist,
            known_optimal=known_opt,
            pop_size=args.pop_size,
            use_mpi=use_mpi,
            comm=comm,
            rank=rank,
            size=size,
        )

        if rank == 0 and result:
            all_results.append(result)

    # ---- Print summary tables (rank 0 only) --------------------------------
    if rank == 0 and all_results:
        print_results_tables(all_results)

    if use_mpi:
        MPI.Finalize()


if __name__ == "__main__":
    main()
