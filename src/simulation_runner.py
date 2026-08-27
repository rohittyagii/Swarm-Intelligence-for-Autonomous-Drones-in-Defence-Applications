"""
simulation_runner.py
--------------------
Testbed loop for swarm intelligence simulation experiments.

Sweeps:
  • Swarm sizes      : [50, 100, 120] agents
  • Jamming levels   : [0.0, 0.25, 0.5]
  • Task complexity  : ['low', 'medium', 'high']

For each of the 27 (swarm_size × jamming × complexity) scenarios, runs
N_REPS independent Boids simulations (different RNG seeds) and records
the mean of four performance metrics:

  1. task_completion_time_s     simulated seconds to reach coverage target
  2. area_covered_pct           percentage of 25×25 grid covered at run end
  3. avg_packet_loss_pct        network packet loss rate (%)
  4. swarm_coherence            coherence index ∈ [0, 1]

Output: data/metrics_summary.csv

ARM64 / Apple Silicon notes:
  • All heavy computation lives in boids.py using float32 NumPy arrays
  • scipy is used only for optional smoothing; not in the hot path
  • Large matrix operations (N×N pairwise distances) are fully vectorised
    and benefit from the ARM64 BLAS routines bundled with NumPy
"""

import csv
import sys
import time
from pathlib import Path

import numpy as np

# ── Local imports ─────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from boids import BoidsSwarm, DT_SECONDS       # noqa: E402
from pso_aco import PSO, ACO                   # noqa: E402

# ── Experiment parameters ─────────────────────────────────────────────────────
SWARM_SIZES  = [50, 100, 120]
JAMMING_LVLS = [0.0, 0.25, 0.5]
COMPLEXITIES = ['low', 'medium', 'high']
N_REPS       = 30         # independent runs per scenario (averaged)
MAX_STEPS    = 2000       # hard cap per run (~8,000 s of simulated time)

OUTPUT_DIR   = Path("data")
OUTPUT_FILE  = OUTPUT_DIR / "metrics_summary.csv"
OUTPUT_RAW   = OUTPUT_DIR / "metrics_raw.csv"

FIELDNAMES = [
    "swarm_size",
    "jamming",
    "complexity",
    "task_completion_time_s",
    "area_covered_pct",
    "avg_packet_loss_pct",
    "swarm_coherence",
    "avg_energy_consumed",
]

FIELDNAMES_RAW = ["rep"] + FIELDNAMES


def run_scenario(
    n_agents:   int,
    jamming:    float,
    complexity: str,
    seed:       int,
) -> dict:
    """
    Execute one Boids simulation run and return metrics dict.

    Also exercises the PSO and ACO planners once per scenario to warm up
    their convergence (path planning is decoupled from the formation
    simulation in this testbed).
    """
    rng = np.random.default_rng(seed)

    # ── PSO: plan a coverage path for this scenario ───────────────────────────
    pso = PSO(
        n_particles=20,
        dim=20,              # 10 waypoints × 2 coords
        bounds=(0.0, 500.0),
        max_iter=80,
        rng=rng,
    )
    pso.optimise()           # result used for agent initialisation (future)

    # ── ACO: compute optimal multi-target assignment ──────────────────────────
    aco = ACO(
        n_nodes=12,
        n_ants=10,
        max_iter=60,
        rng=rng,
    )
    aco.optimise()

    # ── Boids swarm simulation ────────────────────────────────────────────────
    swarm = BoidsSwarm(
        n_agents=n_agents,
        jamming=jamming,
        complexity=complexity,
        rng=rng,
    )

    for _ in range(MAX_STEPS):
        swarm.step()
        if swarm.completed:
            # Run a few extra steps to gather coherence / packet data
            for _ in range(min(50, MAX_STEPS - swarm.step_count)):
                swarm.step()
            break

    return {
        "task_completion_time_s":  round(swarm.task_completion_time_s, 1),
        "area_covered_pct":        round(swarm.coverage_fraction * 100.0, 2),
        "avg_packet_loss_pct":     round(swarm.avg_packet_loss_pct, 3),
        "swarm_coherence":         round(swarm.coherence_index, 4),
        "avg_energy_consumed":     round(swarm.avg_energy_consumed, 2),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    n_total = len(SWARM_SIZES) * len(JAMMING_LVLS) * len(COMPLEXITIES)
    done    = 0
    wall_start = time.perf_counter()

    print(f"\n{'='*64}")
    print(f"  Swarm Intelligence Simulation Testbed")
    print(f"  Scenarios : {n_total}  |  Reps/scenario : {N_REPS}")
    print(f"  Max steps : {MAX_STEPS}  ({MAX_STEPS * DT_SECONDS:.0f} s sim-time cap)")
    print(f"{'='*64}\n")

    rows = []
    raw_rows = []

    for n in SWARM_SIZES:
        for jam in JAMMING_LVLS:
            for cplx in COMPLEXITIES:
                rep_results: list[dict] = []

                for rep in range(N_REPS):
                    seed = n * 10_000 + int(jam * 1000) + COMPLEXITIES.index(cplx) * 100 + rep
                    r    = run_scenario(n, jam, cplx, seed)
                    rep_results.append(r)
                    
                    raw_row = {"rep": rep, "swarm_size": n, "jamming": jam, "complexity": cplx, **r}
                    raw_rows.append(raw_row)

                # ── Average over reps ─────────────────────────────────────────
                avg = {
                    k: round(float(np.mean([r[k] for r in rep_results])), 4)
                    for k in FIELDNAMES[3:]
                }
                row = {
                    "swarm_size": n,
                    "jamming":    jam,
                    "complexity": cplx,
                    **avg,
                }
                rows.append(row)
                done += 1

                elapsed = time.perf_counter() - wall_start
                print(
                    f"  [{done:2d}/{n_total}] N={n:3d} | jam={jam:.2f} | "
                    f"cplx={cplx:6s} | "
                    f"TCT={avg['task_completion_time_s']:7.1f}s | "
                    f"cov={avg['area_covered_pct']:5.1f}% | "
                    f"pkt={avg['avg_packet_loss_pct']:5.2f}% | "
                    f"coh={avg['swarm_coherence']:.4f} | "
                    f"nrg={avg['avg_energy_consumed']:.1f} | "
                    f"wall={elapsed:.1f}s"
                )

    # ── Write CSV ─────────────────────────────────────────────────────────────
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    with OUTPUT_RAW.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES_RAW)
        writer.writeheader()
        writer.writerows(raw_rows)

    wall_elapsed = time.perf_counter() - wall_start
    print(f"\n{'='*64}")
    print(f"  Simulation complete in {wall_elapsed:.1f}s")
    print(f"  Output → {OUTPUT_FILE}  ({OUTPUT_FILE.stat().st_size:,} bytes)")
    print(f"{'='*64}\n")


if __name__ == "__main__":
    main()
