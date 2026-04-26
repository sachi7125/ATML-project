"""
ga_optimizer.py  —  Step 3: Genetic Algorithm Policy Optimizer  (V3 — UNIFIED)
==================================================================================
Project: Mobile Money Fraud Detection
Reference: Azamuke et al. MoMTSim (2025)

V3 CHANGES (over V2)
--------------------
1. **Unified cost calculation.** The fitness function now CALLS
   CostEngine.calculate_total_cost() instead of duplicating the cost logic.
   This was a maintenance landmine in V2 — the GA had its own copy of the
   cost matrix, so changing the cost constants in cost_engine.py would
   silently leave the GA optimising a stale objective. Now there is one
   source of truth.

2. **Direct cost storage (no float reconstruction).** V2 stored fitness
   as 1/(|cost|+1) and reconstructed cost from fitness via the inverse.
   When cost is in the millions, fitness becomes 1e-7 and the inverse
   accumulates float error. V3 stores the actual cost alongside fitness
   so the per-generation log is exact.

3. **Vectorised population diversity.** O(n²) Python loop replaced with
   scipy.spatial.distance.pdist — same answer, ~50x faster.

4. **Configurable cost constants.** PolicyOptimizer now takes optional
   cost_friction and cost_review parameters that propagate to the
   CostEngine instance. No more silent hard-coded duplication.

Inherited from V2 (still in place):
  - Real-valued [t_low, t_high] encoding
  - Tournament selection (size 3)
  - Arithmetic crossover
  - Gaussian mutation with adaptive σ schedule
  - Strict elitism of 1
  - Multi-seed evaluation helper
  - Diversity tracking
"""

import numpy as np
import pandas as pd
import warnings
from scipy.spatial.distance import pdist

from cost_engine import CostEngine

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# THE FITNESS FUNCTION  (V3 — calls CostEngine, no duplication)
# ─────────────────────────────────────────────────────────────────

def evaluate_candidate(t_low: float,
                       t_high: float,
                       engine: CostEngine,
                       actual_labels: np.ndarray,
                       risk_scores:   np.ndarray,
                       amounts:       np.ndarray) -> tuple[float, float]:
    """
    Evaluate one (t_low, t_high) candidate.

    Returns
    -------
    (fitness, cost) tuple where:
        fitness — value to MAXIMISE  (= 1 / (|cost| + 1))
        cost    — exact total cost (negative number, the loss)

    Returning both means the caller never has to reconstruct cost from
    fitness via the inverse, which loses precision for large costs.
    """
    if t_low >= t_high:
        return 0.0, -np.inf   # invalid — worst fitness, worst cost

    result = engine.calculate_total_cost(
        actual_labels, risk_scores, amounts, t_low, t_high
    )
    cost    = float(result["total_cost"])
    fitness = 1.0 / (abs(cost) + 1.0)
    return fitness, cost


# Backwards-compatibility shim for any external caller that still uses
# the V2 single-return fitness_function() name.
def fitness_function(t_low, t_high, actual_labels, risk_scores, amounts,
                     cost_friction: float = 10.0,
                     cost_review:   float = 2.0) -> float:
    """Legacy V2-compatible wrapper. Returns fitness only."""
    engine = CostEngine(cost_friction=cost_friction, cost_review=cost_review)
    fit, _ = evaluate_candidate(t_low, t_high, engine,
                                actual_labels, risk_scores, amounts)
    return fit


# ─────────────────────────────────────────────────────────────────
# THE GENETIC ALGORITHM
# ─────────────────────────────────────────────────────────────────

class PolicyOptimizer:
    """
    Genetic Algorithm that finds the best (t_low, t_high) pair.

    Parameters
    ----------
    actual_labels       : ground truth array (0/1)
    risk_scores         : risk scores from the ML model
    amounts             : transaction amounts
    pop_size            : individuals per generation (default 20)
    n_generations       : how many generations to evolve (default 50)
    mutation_rate       : probability of mutating each gene (default 0.15)
    mutation_sigma_init : initial std of Gaussian mutation noise (default 0.05)
    mutation_sigma_final: final std of Gaussian mutation noise (default 0.01)
    seed                : random seed for reproducibility
    """

    def __init__(self,
                 actual_labels:        np.ndarray,
                 risk_scores:          np.ndarray,
                 amounts:              np.ndarray,
                 pop_size:             int   = 20,
                 n_generations:        int   = 50,
                 mutation_rate:        float = 0.15,
                 mutation_sigma_init:  float = 0.05,
                 mutation_sigma_final: float = 0.01,
                 cost_friction:        float = 10.0,
                 cost_review:          float = 2.0,
                 seed:                 int   = 42):

        self.actual_labels       = np.asarray(actual_labels)
        self.risk_scores         = np.asarray(risk_scores)
        self.amounts             = np.asarray(amounts, dtype=float)
        self.pop_size            = pop_size
        self.n_generations       = n_generations
        self.mutation_rate       = mutation_rate
        self.sigma_init          = mutation_sigma_init
        self.sigma_final         = mutation_sigma_final
        self.cost_friction       = cost_friction
        self.cost_review         = cost_review
        self.rng                 = np.random.default_rng(seed)

        # Single shared CostEngine — same source of truth as the rest of the project
        self.engine = CostEngine(cost_friction=cost_friction,
                                 cost_review=cost_review)

        # Tracking lists — filled during run()
        self.best_fitness_per_gen = []
        self.best_cost_per_gen    = []
        self.diversity_per_gen    = []
        self.best_solution        = None
        self.best_fitness         = -1.0
        self.best_cost            = -np.inf  # exact, not reconstructed

    # ── STEP 1: Create the initial population ─────────────────────

    def _initialise_population(self) -> np.ndarray:
        pop = self.rng.uniform(0.01, 0.99, size=(self.pop_size, 2))
        pop = np.sort(pop, axis=1)   # enforce t_low < t_high
        return pop

    # ── STEP 2: Score every individual ────────────────────────────

    def _evaluate_population(self, population: np.ndarray):
        """
        Score every individual in the population.

        Returns
        -------
        (fitness_scores, costs) — two parallel arrays of length pop_size.
        We return COSTS directly so the run loop never has to reconstruct
        them from fitness via the lossy 1/(|cost|+1) inverse.
        """
        fitness_scores = np.zeros(len(population))
        costs          = np.zeros(len(population))
        for i, ind in enumerate(population):
            fit, cost = evaluate_candidate(
                ind[0], ind[1],
                self.engine,
                self.actual_labels,
                self.risk_scores,
                self.amounts,
            )
            fitness_scores[i] = fit
            costs[i]          = cost
        return fitness_scores, costs

    # ── STEP 3: Selection — tournament (size 3) ───────────────────

    def _selection(self,
                   population: np.ndarray,
                   fitness_scores: np.ndarray,
                   n_parents: int) -> np.ndarray:
        """
        Tournament selection: randomly pick 3 individuals, keep the best.
        Compares ranks (not magnitudes), so robust to compressed fitness.
        """
        parents = []
        for _ in range(n_parents):
            contenders = self.rng.choice(len(population), size=3, replace=False)
            winner_idx = contenders[np.argmax(fitness_scores[contenders])]
            parents.append(population[winner_idx])
        return np.array(parents)

    # ── STEP 4: Crossover — ARITHMETIC (NEW in V2) ────────────────

    def _crossover(self, parents: np.ndarray) -> np.ndarray:
        """
        ARITHMETIC (whole-arithmetic) crossover.

        For each pair of parents (p1, p2), draw α ~ Uniform(0, 1) and produce:
            child1 = α * p1 + (1 - α) * p2
            child2 = (1 - α) * p1 + α * p2

        WHY THIS IS BETTER THAN SINGLE-POINT FOR REAL-VALUED GAs:
        ─────────────────────────────────────────────────────────
        With 2 genes, single-point crossover just swaps t_high between
        parents — it cannot produce any value that wasn't already in a
        parent. Arithmetic crossover creates a genuinely new intermediate
        point in the convex hull of the two parents.

            Parent A: [0.25, 0.75]
            Parent B: [0.40, 0.60]
            α = 0.3
            Child 1:  [0.30*0.25 + 0.70*0.40,  0.30*0.75 + 0.70*0.60]
                   =  [0.355,  0.645]     ← brand-new intermediate pair
            Child 2:  [0.70*0.25 + 0.30*0.40,  0.70*0.75 + 0.30*0.60]
                   =  [0.295,  0.705]

        This gives the GA a real "exploration of the space between solutions"
        operator, which is what crossover is supposed to do.
        """
        children = []
        idx = self.rng.permutation(len(parents))
        parents = parents[idx]

        for i in range(0, len(parents) - 1, 2):
            p1, p2 = parents[i], parents[i + 1]

            # Draw a random mixing coefficient
            alpha = self.rng.uniform(0.0, 1.0)

            child1 = alpha * p1 + (1.0 - alpha) * p2
            child2 = (1.0 - alpha) * p1 + alpha * p2

            # Enforce t_low < t_high ordering
            child1 = np.sort(child1)
            child2 = np.sort(child2)

            children.extend([child1, child2])

        # Carry over unpaired parent if odd count
        if len(parents) % 2 == 1:
            children.append(parents[-1])

        return np.array(children)

    # ── STEP 5: Mutation — Gaussian with ADAPTIVE σ (NEW in V2) ───

    def _mutation(self, children: np.ndarray, current_sigma: float) -> np.ndarray:
        """
        Gaussian mutation with a generation-dependent σ.

        Early generations: σ = 0.05 (broad exploration)
        Late generations:  σ = 0.01 (fine-tuning / exploitation)

        The schedule is computed in run() and passed in each generation.
        """
        mutated = children.copy()
        for i in range(len(mutated)):
            for j in range(2):
                if self.rng.random() < self.mutation_rate:
                    noise = self.rng.normal(0, current_sigma)
                    mutated[i, j] = np.clip(mutated[i, j] + noise, 0.01, 0.99)
            mutated[i] = np.sort(mutated[i])
        return mutated

    # ── DIVERSITY METRIC (V3 — vectorised) ─────────────────────────

    def _population_diversity(self, population: np.ndarray) -> float:
        """
        Mean pairwise Euclidean distance between individuals.

        High value → individuals are spread out (exploring).
        Low value  → individuals have converged to the same region.

        Uses scipy.spatial.distance.pdist, which computes all pairwise
        distances in one vectorised pass — much faster than the V2
        Python double-loop.
        """
        if len(population) < 2:
            return 0.0
        return float(pdist(population).mean())

    # ── Main run loop ─────────────────────────────────────────────

    def run(self, verbose: bool = True) -> dict:
        """
        Run the full GA. Returns a dict with best thresholds, convergence
        history, and diversity history.
        """
        if verbose:
            print("=" * 60)
            print("  STEP 3 — Genetic Algorithm Policy Optimizer (V2)")
            print("=" * 60)
            print(f"  Pop: {self.pop_size}  |  Gens: {self.n_generations}  |  "
                  f"Mut rate: {self.mutation_rate}")
            print(f"  σ schedule: {self.sigma_init} → {self.sigma_final} "
                  f"(linear decay)")
            print(f"  Crossover: arithmetic  |  Selection: tournament-3  |  "
                  f"Elitism: 1")
            print(f"\n  {'Gen':>4} {'t_low':>8} {'t_high':>8} "
                  f"{'Fitness':>10} {'Cost ($)':>12} {'Diversity':>10}")
            print("  " + "-" * 58)

        population = self._initialise_population()

        self.best_fitness_per_gen = []
        self.best_cost_per_gen    = []
        self.diversity_per_gen    = []
        self.best_solution        = population[0]
        self.best_fitness         = 0.0
        self.best_cost            = -np.inf

        for gen in range(self.n_generations):

            # 1. Score every individual — V3 returns BOTH fitness and exact cost
            fitness_scores, costs = self._evaluate_population(population)

            # 2. Track best-of-generation (cost is exact, not reconstructed)
            gen_best_idx     = int(np.argmax(fitness_scores))
            gen_best_fitness = float(fitness_scores[gen_best_idx])
            gen_best_cost    = float(costs[gen_best_idx])
            gen_best_ind     = population[gen_best_idx]

            # 3. Track diversity
            diversity = self._population_diversity(population)

            self.best_fitness_per_gen.append(gen_best_fitness)
            self.best_cost_per_gen.append(gen_best_cost)
            self.diversity_per_gen.append(diversity)

            # Update global best
            if gen_best_fitness > self.best_fitness:
                self.best_fitness  = gen_best_fitness
                self.best_cost     = gen_best_cost
                self.best_solution = gen_best_ind.copy()

            if verbose and (gen % 5 == 0 or gen == self.n_generations - 1):
                print(f"  {gen+1:>4} {gen_best_ind[0]:>8.4f} "
                      f"{gen_best_ind[1]:>8.4f} "
                      f"{gen_best_fitness:>10.6f} "
                      f"${gen_best_cost:>14,.2f} "
                      f"{diversity:>10.4f}")

            # 4. Selection
            n_parents = self.pop_size // 2
            parents   = self._selection(population, fitness_scores, n_parents)

            # 5. Crossover (arithmetic)
            children  = self._crossover(parents)

            # 6. Mutation with decayed σ
            progress      = gen / max(1, self.n_generations - 1)
            current_sigma = self.sigma_init * (1 - progress) + self.sigma_final * progress
            children      = self._mutation(children, current_sigma)

            # 7. Elitism + replacement
            elite = population[gen_best_idx:gen_best_idx + 1].copy()
            needed   = self.pop_size - 1
            children = children[:needed]
            while len(children) < needed:
                extra = self._initialise_population()[:needed - len(children)]
                children = np.vstack([children, extra])

            population = np.vstack([elite, children])

        # ── Final result ─────────────────────────────────────────
        best_t_low  = float(self.best_solution[0])
        best_t_high = float(self.best_solution[1])
        best_cost   = float(self.best_cost)   # exact, never reconstructed

        if verbose:
            print("\n" + "=" * 60)
            print("  OPTIMIZATION COMPLETE")
            print("=" * 60)
            print(f"  Best t_low   = {best_t_low:.4f}")
            print(f"  Best t_high  = {best_t_high:.4f}")
            print(f"  Best fitness = {self.best_fitness:.6f}")
            print(f"  Best cost    = ${best_cost:,.2f}")
            print("=" * 60)

        return {
            "best_t_low":            best_t_low,
            "best_t_high":           best_t_high,
            "best_fitness":          self.best_fitness,
            "best_cost":             best_cost,
            "best_fitness_per_gen":  self.best_fitness_per_gen,
            "best_cost_per_gen":     self.best_cost_per_gen,
            "diversity_per_gen":     self.diversity_per_gen,
        }


# ─────────────────────────────────────────────────────────────────
# MULTI-SEED EVALUATION (NEW in V2)
# ─────────────────────────────────────────────────────────────────

def run_multiple_seeds(actual_labels: np.ndarray,
                       risk_scores:   np.ndarray,
                       amounts:       np.ndarray,
                       n_seeds:       int  = 30,
                       pop_size:      int  = 20,
                       n_generations: int  = 50,
                       mutation_rate: float = 0.15,
                       verbose:       bool = True) -> dict:
    """
    Run the GA `n_seeds` times with different random seeds to get
    statistical confidence in the result.

    This is the standard EC evaluation protocol — a single GA run proves
    nothing because the algorithm is stochastic. You need mean ± std
    across independent trials.

    Returns
    -------
    dict with:
        costs             — array of n_seeds final costs
        t_lows            — array of n_seeds final t_low values
        t_highs           — array of n_seeds final t_high values
        mean_cost         — mean of final costs
        std_cost          — std dev of final costs
        best_cost         — the best (highest) cost across all seeds
        worst_cost        — the worst (lowest) cost across all seeds
        all_fitness_curves — list of n_seeds fitness curves (for averaging)
    """
    if verbose:
        print("=" * 60)
        print(f"  MULTI-SEED EVALUATION — running GA {n_seeds} times")
        print("=" * 60)

    costs             = []
    t_lows            = []
    t_highs           = []
    all_fitness_curves = []

    for seed in range(n_seeds):
        opt = PolicyOptimizer(
            actual_labels = actual_labels,
            risk_scores   = risk_scores,
            amounts       = amounts,
            pop_size      = pop_size,
            n_generations = n_generations,
            mutation_rate = mutation_rate,
            seed          = seed,
        )
        result = opt.run(verbose=False)

        costs.append(result["best_cost"])
        t_lows.append(result["best_t_low"])
        t_highs.append(result["best_t_high"])
        all_fitness_curves.append(result["best_fitness_per_gen"])

        if verbose:
            print(f"  Seed {seed:>2}: t_low={result['best_t_low']:.4f}  "
                  f"t_high={result['best_t_high']:.4f}  "
                  f"cost=${result['best_cost']:>12,.2f}")

    costs   = np.array(costs)
    t_lows  = np.array(t_lows)
    t_highs = np.array(t_highs)

    summary = {
        "n_seeds":            n_seeds,
        "costs":              costs,
        "t_lows":             t_lows,
        "t_highs":            t_highs,
        "mean_cost":          float(np.mean(costs)),
        "std_cost":           float(np.std(costs)),
        "best_cost":          float(np.max(costs)),    # highest = least loss
        "worst_cost":         float(np.min(costs)),    # lowest  = most loss
        "mean_t_low":         float(np.mean(t_lows)),
        "mean_t_high":        float(np.mean(t_highs)),
        "all_fitness_curves": all_fitness_curves,
    }

    if verbose:
        print("\n" + "=" * 60)
        print("  MULTI-SEED SUMMARY")
        print("=" * 60)
        print(f"  Runs:              {n_seeds}")
        print(f"  Mean cost:         ${summary['mean_cost']:>14,.2f}")
        print(f"  Std dev:           ${summary['std_cost']:>14,.2f}")
        print(f"  Best cost (max):   ${summary['best_cost']:>14,.2f}")
        print(f"  Worst cost (min):  ${summary['worst_cost']:>14,.2f}")
        print(f"  Mean t_low:        {summary['mean_t_low']:.4f}")
        print(f"  Mean t_high:       {summary['mean_t_high']:.4f}")
        print("=" * 60)

    return summary


# ─────────────────────────────────────────────────────────────────
# STAND-ALONE ENTRY POINT
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from simulator    import MoMTSimSimulator
    from risk_scorer  import train_risk_model, score_dataframe
    from cost_engine  import CostEngine

    # ── Step 1: simulate ──────────────────────────────────────
    print("Generating synthetic transactions...")
    sim = MoMTSimSimulator(n_clients=300, n_steps=720,
                           fraud_rate=0.10, seed=1000)
    df = sim.run(verbose=False)

    # ── Step 2: score ─────────────────────────────────────────
    print("Training risk model and scoring...")
    model, _ = train_risk_model(df)
    df = score_dataframe(model, df)

    # ── Step 3: run GA (single seed) ──────────────────────────
    optimizer = PolicyOptimizer(
        actual_labels = df["isFraud"].values,
        risk_scores   = df["risk_score"].values,
        amounts       = df["amount"].values,
        pop_size      = 20,
        n_generations = 50,
        mutation_rate = 0.15,
        seed          = 42,
    )
    result = optimizer.run(verbose=True)

    # ── Compare: default vs optimised ─────────────────────────
    engine = CostEngine()
    print("\n  Comparing default thresholds vs GA-optimised:")

    for label, tl, th in [
        ("Default  (0.30 / 0.70)", 0.30, 0.70),
        ("GA Best  ({:.3f} / {:.3f})".format(
            result["best_t_low"], result["best_t_high"]),
         result["best_t_low"], result["best_t_high"]),
    ]:
        r = engine.calculate_total_cost(
            df["isFraud"].values, df["risk_score"].values,
            df["amount"].values, tl, th
        )
        print(f"  {label}  →  Total cost: ${r['total_cost']:,.2f}")

    # Save convergence data for plotting / Streamlit
    conv_df = pd.DataFrame({
        "generation":    list(range(1, len(result["best_fitness_per_gen"]) + 1)),
        "best_fitness":  result["best_fitness_per_gen"],
        "best_cost":     result["best_cost_per_gen"],
        "diversity":     result["diversity_per_gen"],
    })
    conv_df.to_csv("ga_convergence.csv", index=False)
    print("\n✓ Saved → ga_convergence.csv")
    print(f"  Best thresholds:  t_low = {result['best_t_low']:.4f}  |  "
          f"t_high = {result['best_t_high']:.4f}")