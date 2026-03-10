# PHGA-TSP Usage Guide

Implementation of **"A Parallel Genetic Approach for the TSP"**
Jebari, Bouroumi, Ettouhami — *Int. J. Soft Comput.*, 6(3): 68-74, 2011

---

## Requirements

```bash
py -3 -m pip install numpy mpi4py
```

For true MPI parallelism, also install the MPI runtime:
- **Windows**: [MS-MPI](https://www.microsoft.com/en-us/download/details.aspx?id=105289) (installs `mpiexec` and `msmpi.dll`)
- **Linux/macOS**: `sudo apt install libopenmpi-dev` or `brew install open-mpi`

---

## Running the Script

### Sequential mode (no MPI runtime required)

```bash
# Single benchmark problem
py -3 phga_tsp.py --problem lin105 --sequential

# Specify population size (paper uses 500/1000/2000; smaller = faster)
py -3 phga_tsp.py --problem a280 --sequential --pop-size 500

# Quick test with random cities
py -3 phga_tsp.py --problem random --random-n 50 --sequential --pop-size 50

# Run all 11 benchmark problems from the paper
py -3 phga_tsp.py --all-benchmarks --sequential --pop-size 200
```

### Parallel mode (MPI required)

```bash
# General form: mpiexec -n <U+1> py -3 phga_tsp.py --problem <name>
#   U  = number of slave processes (one per cluster)
#   +1 = the master process

# lin105  — 5 slaves (as used in paper Table 1)
mpiexec -n 6 py -3 phga_tsp.py --problem lin105

# a280    — 5 slaves
mpiexec -n 6 py -3 phga_tsp.py --problem a280

# att532  — 10 slaves
mpiexec -n 11 py -3 phga_tsp.py --problem att532 --pop-size 500
```

### All command-line options

| Flag | Default | Description |
|---|---|---|
| `--problem` | `lin105` | Benchmark name or `random` |
| `--tsp-file` | — | Path to a local `.tsp` file (overrides `--problem`) |
| `--random-n` | `50` | City count when `--problem random` |
| `--pop-size` | `200` | GA population size |
| `--sequential` | off | Force sequential mode (skips MPI) |
| `--all-benchmarks` | off | Run all 11 TSPLIB problems from the paper |
| `--data-dir` | `tsplib_data` | Folder for cached `.tsp` files |
| `--seed` | `42` | Random seed |

---

## Benchmark Problems

TSPLIB data is downloaded automatically from [github.com/mastqe/tsplib](https://github.com/mastqe/tsplib) on first run and cached in `tsplib_data/`.

| Problem | Cities | Known Optimal | Slaves (paper) |
|---|---|---|---|
| lin105  | 105   | 14,379     | 5  |
| a280    | 280   | 2,579      | 5  |
| lin318  | 318   | 42,029     | 7  |
| att532  | 532   | 27,686     | 10 |
| rat783* | 783   | 8,806      | 10 |
| pr1002  | 1,002 | 259,045    | 15 |
| nrw1379 | 1,379 | 56,638     | 15 |
| u2319   | 2,319 | 234,256    | 18 |
| pcb3038 | 3,038 | 137,694    | 20 |
| rl5915* | 5,915 | 565,530    | 20 |
| pla7397 | 7,397 | 23,260,728 | 20 |

\* The paper lists `rat738` and `rL5915` — both are typos; the correct TSPLIB filenames are `rat783` and `rl5915`.

---

## How Distributed Memory Is Used

The paper's original implementation used **PVM (Parallel Virtual Machine)**. This script replaces PVM with **MPI via `mpi4py`**, which follows the same distributed-memory model: each process has its own private memory space and communicates exclusively by passing messages.

### Master-Slave Architecture

```
┌─────────────────────────────────────────────┐
│  Master  (MPI Rank 0)                        │
│  - Runs UFL_FCM_VAL clustering               │
│  - Runs GA for cluster centres               │
│  - Applies Connection Scheme                 │
│  - Tracks global best tour                   │
└────────┬──────────┬──────────────┬───────────┘
         │          │              │
    SEND cluster  SEND cluster  SEND cluster
    assignment    assignment    assignment
         │          │              │
┌────────▼──┐ ┌─────▼──────┐ ┌───▼────────┐
│ Slave 1   │ │  Slave 2   │ │  Slave U   │
│ Rank 1    │ │  Rank 2    │ │  Rank U    │
│ GA on     │ │  GA on     │ │  GA on     │
│ Cluster 1 │ │  Cluster 2 │ │  Cluster U │
└────────┬──┘ └─────┬──────┘ └───┬────────┘
         │          │              │
    SEND sub-tour  SEND sub-tour  SEND sub-tour
         └──────────┴──────────────┘
                    │
            RECV all sub-tours
            (Master collects every
             COUNT=10 generations)
```

### Message Flow

| Step | Direction | Content |
|---|---|---|
| 1 | Master → each Slave | City indices for that cluster, distance matrix, GA parameters |
| 2 | each Slave → Master | Best sub-tour found (global city indices) |
| 3 | Master → each Slave | Updated `Best` threshold and `tmax`; continue/stop flag |

Steps 2–3 repeat every `COUNT = 10` generations until `generations > tmax` or the convergence condition is met (`Number_of_best / N * 100 ≥ Best`).

### Key MPI calls

```python
# Master sends cluster data to slave i
comm.send(payload, dest=slave_rank, tag=1)

# Slave sends its best sub-tour back
comm.send({"global_tour": ...}, dest=0, tag=2)

# Master sends updated parameters / stop signal
comm.send({"Best": Best, "tmax": tmax, "continue": True}, dest=slave_rank, tag=3)

# Problem data broadcast to all ranks at startup
coords = comm.bcast(coords, root=0)
dist   = comm.bcast(dist,   root=0)
```

### Why Distributed Memory (not Shared Memory)?

| Property | Distributed Memory (MPI) | Shared Memory (threads) |
|---|---|---|
| Data isolation | Each process owns its data | All threads share the same heap |
| Scalability | Scales across multiple machines | Limited to one machine |
| Matches paper | Yes — paper used PVM (same model) | No |
| Communication | Explicit `send`/`recv` | Implicit via shared variables |
| Python GIL | Not affected (separate processes) | GIL prevents true parallelism |

In this algorithm the distance matrix is large and read-only after setup, so broadcasting it once and letting each slave work independently is efficient. The only synchronisation points are the sub-tour collection rounds every `COUNT` generations.

---

## Output

The script prints two tables mirroring the paper's experimental results:

**Table 1 — Relative Error Percentage (REP, Eq. 6)**
```
REP = |f* - f| / f * 100
  f* = tour length found by algorithm
  f  = known optimal tour length
```

**Table 2 — Speedup (Eq. 7)**
```
S_p = T_serial / T_parallel
  T_serial   = SGA wall-clock time
  T_parallel = PHGA wall-clock time
```

Example output (lin105, sequential):
```
========================================================================
  Table 1 - Relative Error in Percentage (REP)  [paper Eq. 6]
========================================================================
  Problem           N       Optimal    PHGA REP     SGA REP
------------------------------------------------------------------------
  lin105          105       14379.0       29.64      375.00

========================================
  Table 2 - Speedup  [paper Eq. 7]
========================================
  Problem          Speedup
------------------------------
  lin105              0.04
```

> **Note:** REP improves and speedup becomes > 1 when running with MPI and larger populations (`--pop-size 500` or higher), as in the paper's cluster of Pentium 4 machines.
