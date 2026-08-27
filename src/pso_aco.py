"""
pso_aco.py
----------
Vectorised NumPy implementations of:

  1. Particle Swarm Optimisation (PSO)
     - Inertia-weight variant (Shi & Eberhart, 1998)
     - Vectorised swarm update: all particles updated in one matrix op
     - Returns gbest position and convergence history

  2. Ant Colony Optimisation (ACO)
     - Ant System (AS) with pheromone evaporation
     - Models the Multiple Travelling Salesman Problem (MTSP) used in
       multi-UAV path planning
     - Pheromone matrix and heuristic matrix are stored as float32 arrays
       for ARM64 cache efficiency

Both algorithms are designed to run as lightweight planners within the
simulation testbed and are not the primary performance bottleneck.
"""

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray


# ═══════════════════════════════════════════════════════════════════════════════
#  PARTICLE SWARM OPTIMISATION
# ═══════════════════════════════════════════════════════════════════════════════

class PSO:
    """
    Inertia-weight Particle Swarm Optimiser.

    Minimises an objective function f: R^d → R.

    Parameters
    ----------
    n_particles : int
        Swarm size.
    dim : int
        Problem dimensionality (number of waypoints × 2 for path planning).
    bounds : tuple[float, float]
        (lower_bound, upper_bound) applied to all dimensions.
    w : float
        Inertia weight (controls momentum; typically 0.4 – 0.9).
    c1 : float
        Cognitive coefficient (attraction to personal best).
    c2 : float
        Social coefficient (attraction to global best).
    max_iter : int
        Maximum number of iterations.
    rng : np.random.Generator
        Seeded random generator.
    """

    def __init__(
        self,
        n_particles: int = 30,
        dim:         int = 20,
        bounds:      tuple[float, float] = (0.0, 500.0),
        w:           float = 0.72,
        c1:          float = 1.49,
        c2:          float = 1.49,
        max_iter:    int   = 200,
        rng:         np.random.Generator | None = None,
    ) -> None:
        self.n   = n_particles
        self.dim = dim
        self.lo, self.hi = bounds
        self.w, self.c1, self.c2 = w, c1, c2
        self.max_iter = max_iter
        self.rng = rng or np.random.default_rng(0)

        span = self.hi - self.lo
        self.pos = self.rng.uniform(
            self.lo, self.hi, (n_particles, dim)
        ).astype(np.float32)
        self.vel = self.rng.uniform(
            -span * 0.1, span * 0.1, (n_particles, dim)
        ).astype(np.float32)

        self.pbest_pos = self.pos.copy()
        self.pbest_val = np.full(n_particles, np.inf, dtype=np.float64)
        self.gbest_pos = self.pos[0].copy()
        self.gbest_val = np.inf
        self.convergence: list[float] = []

    # ── Objective (Euclidean path length, minimise) ──────────────────────────
    @staticmethod
    def _path_cost(positions: NDArray[np.float32]) -> NDArray[np.float64]:
        """
        Vectorised path cost: sum of Euclidean distances between consecutive
        waypoints in each particle's encoded solution.

        positions : (N, dim) where dim = n_waypoints * 2
        Returns   : (N,) cost array
        """
        n, d = positions.shape
        pts = positions.reshape(n, d // 2, 2)          # (N, W, 2)
        segs = pts[:, 1:, :] - pts[:, :-1, :]          # (N, W-1, 2)
        return np.linalg.norm(segs, axis=-1).sum(axis=-1)  # (N,)

    # ── Main optimisation loop ───────────────────────────────────────────────
    def optimise(self) -> tuple[NDArray[np.float32], list[float]]:
        """
        Run PSO for self.max_iter iterations.

        Returns
        -------
        gbest_pos : (dim,) float32 – best path found
        convergence : list[float] – gbest cost per iteration
        """
        for _ in range(self.max_iter):
            costs = self._path_cost(self.pos)           # (N,)

            # ── Update personal bests ────────────────────────────────────────
            improved = costs < self.pbest_val
            self.pbest_pos[improved] = self.pos[improved]
            self.pbest_val[improved] = costs[improved]

            # ── Update global best ───────────────────────────────────────────
            idx = int(np.argmin(self.pbest_val))
            if self.pbest_val[idx] < self.gbest_val:
                self.gbest_val = float(self.pbest_val[idx])
                self.gbest_pos = self.pbest_pos[idx].copy()

            self.convergence.append(self.gbest_val)

            # ── Vectorised velocity update (PSO equations) ───────────────────
            r1 = self.rng.random((self.n, self.dim), dtype=np.float32)
            r2 = self.rng.random((self.n, self.dim), dtype=np.float32)

            cognitive = self.c1 * r1 * (self.pbest_pos - self.pos)
            social    = self.c2 * r2 * (self.gbest_pos - self.pos)
            self.vel  = (self.w * self.vel + cognitive + social).astype(
                np.float32
            )

            # ── Position update + boundary clamping ──────────────────────────
            self.pos = np.clip(
                self.pos + self.vel, self.lo, self.hi
            ).astype(np.float32)

        return self.gbest_pos, self.convergence


# ═══════════════════════════════════════════════════════════════════════════════
#  ANT COLONY OPTIMISATION  (Ant System variant)
# ═══════════════════════════════════════════════════════════════════════════════

class ACO:
    """
    Ant System for tour optimisation (MTSP / coverage path planning proxy).

    Parameters
    ----------
    n_nodes : int
        Number of waypoints / targets to visit.
    n_ants : int
        Number of artificial ants per iteration.
    alpha : float
        Pheromone exponent (∝ importance of pheromone trails).
    beta : float
        Heuristic exponent (∝ importance of distance heuristic).
    rho : float
        Pheromone evaporation rate ∈ (0, 1).
    Q : float
        Pheromone deposit constant.
    max_iter : int
        Number of ACO iterations.
    rng : np.random.Generator
    """

    def __init__(
        self,
        n_nodes:  int   = 20,
        n_ants:   int   = 15,
        alpha:    float = 1.0,
        beta:     float = 2.5,
        rho:      float = 0.15,
        Q:        float = 100.0,
        max_iter: int   = 150,
        rng:      np.random.Generator | None = None,
    ) -> None:
        self.n_nodes  = n_nodes
        self.n_ants   = n_ants
        self.alpha    = alpha
        self.beta     = beta
        self.rho      = rho
        self.Q        = Q
        self.max_iter = max_iter
        self.rng      = rng or np.random.default_rng(0)

        # ── Random node positions ────────────────────────────────────────────
        self.nodes = self.rng.uniform(0, 500, (n_nodes, 2)).astype(np.float32)

        # ── Distance matrix ──────────────────────────────────────────────────
        d      = self.nodes[:, None, :] - self.nodes[None, :, :]   # (N,N,2)
        self.dist = np.linalg.norm(d, axis=-1).astype(np.float32)  # (N,N)
        np.fill_diagonal(self.dist, 1e-8)

        # ── Pheromone matrix (float32, initialised uniformly) ────────────────
        self.pheromone = np.ones((n_nodes, n_nodes), dtype=np.float32)

        # ── Heuristic matrix η = 1/dist ──────────────────────────────────────
        self.eta = (1.0 / self.dist).astype(np.float32)

        self.best_tour:   list[int]  = []
        self.best_length: float      = np.inf
        self.convergence: list[float] = []

    # ── Vectorised probability computation ──────────────────────────────────
    def _tour_prob(self, current: int, unvisited: list[int]) -> NDArray[np.float64]:
        """
        Compute selection probabilities for unvisited nodes from `current`.
        Uses pheromone^alpha × eta^beta, fully vectorised.
        """
        ph  = self.pheromone[current, unvisited] ** self.alpha
        et  = self.eta[current, unvisited] ** self.beta
        score = (ph * et).astype(np.float64)
        total = score.sum()
        if total < 1e-12:
            # Fallback: uniform distribution over unvisited nodes
            return np.ones(len(unvisited), dtype=np.float64) / len(unvisited)
        p = score / total
        # Ensure exact sum-to-one for numpy's strict check
        p = p / p.sum()
        return p

    def _construct_tour(self) -> tuple[list[int], float]:
        """Build one ant's complete tour using probabilistic next-node selection."""
        start     = int(self.rng.integers(0, self.n_nodes))
        tour      = [start]
        unvisited = list(range(self.n_nodes))
        unvisited.remove(start)
        length    = 0.0

        while unvisited:
            probs = self._tour_prob(tour[-1], unvisited)
            nxt   = unvisited[int(self.rng.choice(len(unvisited), p=probs))]
            length += float(self.dist[tour[-1], nxt])
            tour.append(nxt)
            unvisited.remove(nxt)

        length += float(self.dist[tour[-1], tour[0]])   # return to start
        return tour, length

    def optimise(self) -> tuple[list[int], list[float]]:
        """
        Run ACO for self.max_iter iterations.

        Returns
        -------
        best_tour : list[int]
        convergence : list[float] – best tour length per iteration
        """
        for _ in range(self.max_iter):
            tours: list[tuple[list[int], float]] = [
                self._construct_tour() for _ in range(self.n_ants)
            ]

            # ── Pheromone evaporation (global, vectorised) ───────────────────
            self.pheromone *= (1.0 - self.rho)

            # ── Pheromone deposit ────────────────────────────────────────────
            delta = np.zeros_like(self.pheromone)
            for tour, length in tours:
                deposit = self.Q / length
                for i in range(len(tour) - 1):
                    a, b = tour[i], tour[i + 1]
                    delta[a, b] += deposit
                    delta[b, a] += deposit
                delta[tour[-1], tour[0]] += deposit
                delta[tour[0], tour[-1]] += deposit

                if length < self.best_length:
                    self.best_length = length
                    self.best_tour   = tour[:]

            self.pheromone = np.clip(
                self.pheromone + delta, 1e-4, 1e4
            ).astype(np.float32)
            self.convergence.append(self.best_length)

        return self.best_tour, self.convergence
