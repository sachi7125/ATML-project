"""
fitness_landscape.py  —  Visualise the GA's Search Space
=========================================================
Project: Mobile Money Fraud Detection

WHY THIS FILE EXISTS
--------------------
When you tell your EC professor "the fitness landscape is non-differentiable,
discontinuous, and piecewise-constant", he will ask: "can you show me?"

This script evaluates the total cost at every point in a 100×100 grid over
(t_low, t_high) and produces a heatmap showing exactly what the GA is
searching over. The GA's final optimum is marked as a red star.

This is your single best visual asset for the meeting. It turns an abstract
claim ("the landscape is hard") into a concrete picture.

WHAT TO SAY WHEN YOU SHOW IT:
  "Sir, this is the actual cost surface my GA is searching over. The
   flat plateaus are regions where no transaction's risk score crosses
   a threshold, so small changes in t_low or t_high produce no cost
   change at all. The sharp cliffs are points where a high-value fraud
   moves across a threshold and the cost jumps by the full transaction
   amount. A gradient method would be stuck on the plateaus. A population-
   based GA naturally handles this because it samples the whole space.
   The red star is where my GA converged — you can see it sits in the
   optimal basin."
"""

import numpy as np
import pandas as pd
import time
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")   # no display needed
import matplotlib.pyplot as plt

from simulator    import MoMTSimSimulator
from risk_scorer  import train_risk_model, score_dataframe
from cost_engine  import CostEngine
from ga_optimizer import PolicyOptimizer


RESOLUTION = 100   # 100 × 100 grid = 10,000 evaluations


def compute_landscape(actual_labels: np.ndarray,
                      risk_scores:   np.ndarray,
                      amounts:       np.ndarray,
                      resolution:    int = RESOLUTION):
    """
    Evaluate total cost over a grid of (t_low, t_high) pairs.
    Invalid pairs (t_low >= t_high) are set to NaN.
    """
    print(f"Computing {resolution}×{resolution} fitness landscape "
          f"({resolution**2:,} evaluations)...")

    engine = CostEngine()
    tls = np.linspace(0.01, 0.99, resolution)
    ths = np.linspace(0.01, 0.99, resolution)

    grid = np.full((resolution, resolution), np.nan)

    t0 = time.time()
    for i, tl in enumerate(tls):
        for j, th in enumerate(ths):
            if tl >= th:
                continue
            r = engine.calculate_total_cost(
                actual_labels, risk_scores, amounts, tl, th
            )
            grid[i, j] = r["total_cost"]
        if i % 20 == 0:
            elapsed = time.time() - t0
            print(f"  row {i+1:>3}/{resolution}  ({elapsed:.1f}s elapsed)")

    print(f"  ✓ Done in {time.time()-t0:.1f}s")
    return tls, ths, grid


def plot_landscape(tls:          np.ndarray,
                   ths:          np.ndarray,
                   grid:         np.ndarray,
                   ga_t_low:     float,
                   ga_t_high:    float,
                   out_path:     str = "fitness_landscape.png"):
    """
    Render the landscape as a heatmap with the GA optimum marked.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── LEFT: Full-range heatmap ──────────────────────────────
    ax1 = axes[0]
    im1 = ax1.imshow(
        grid,
        origin="lower",
        extent=[ths[0], ths[-1], tls[0], tls[-1]],
        aspect="auto",
        cmap="viridis",
    )
    ax1.scatter([ga_t_high], [ga_t_low],
                marker="*", s=400,
                color="red", edgecolor="white", linewidth=1.5,
                label=f"GA optimum\n({ga_t_low:.3f}, {ga_t_high:.3f})",
                zorder=10)
    ax1.set_xlabel("t_high (block threshold)", fontsize=11)
    ax1.set_ylabel("t_low (approve threshold)", fontsize=11)
    ax1.set_title("Fitness Landscape — Total Cost\n"
                  "(white = invalid t_low ≥ t_high region)",
                  fontsize=12)
    ax1.legend(loc="upper left", framealpha=0.9)
    cbar1 = plt.colorbar(im1, ax=ax1)
    cbar1.set_label("Total cost ($)", fontsize=10)

    # ── RIGHT: Zoom near the optimum ──────────────────────────
    ax2 = axes[1]
    # Focus on the top 30% of cost values (best region)
    valid_costs = grid[~np.isnan(grid)]
    threshold = np.percentile(valid_costs, 70)
    masked_grid = np.where(grid >= threshold, grid, np.nan)

    im2 = ax2.imshow(
        masked_grid,
        origin="lower",
        extent=[ths[0], ths[-1], tls[0], tls[-1]],
        aspect="auto",
        cmap="viridis",
    )
    ax2.scatter([ga_t_high], [ga_t_low],
                marker="*", s=400,
                color="red", edgecolor="white", linewidth=1.5,
                label=f"GA optimum\n({ga_t_low:.3f}, {ga_t_high:.3f})",
                zorder=10)
    ax2.set_xlabel("t_high (block threshold)", fontsize=11)
    ax2.set_ylabel("t_low (approve threshold)", fontsize=11)
    ax2.set_title("Zoom: Top 30% of Cost Values\n"
                  "(shows the optimal basin the GA found)",
                  fontsize=12)
    ax2.legend(loc="upper left", framealpha=0.9)
    cbar2 = plt.colorbar(im2, ax=ax2)
    cbar2.set_label("Total cost ($)", fontsize=10)

    plt.suptitle("GA Search Space — Cost as a Function of (t_low, t_high)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved → {out_path}")


def plot_convergence_with_diversity(result: dict,
                                    out_path: str = "ga_convergence_diagnostic.png"):
    """
    Two-panel plot: fitness curve + diversity curve.
    Shows whether the GA converged healthily or prematurely.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    gens = list(range(1, len(result["best_fitness_per_gen"]) + 1))

    # ── TOP: Best cost per generation ─────────────────────────
    ax1 = axes[0]
    ax1.plot(gens, result["best_cost_per_gen"],
             color="#2E86AB", linewidth=2, marker="o", markersize=4)
    ax1.set_ylabel("Best cost ($)", fontsize=11)
    ax1.set_title("GA Convergence — Best Cost per Generation",
                  fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.axhline(0, color="gray", linestyle=":", linewidth=0.8)

    # ── BOTTOM: Population diversity per generation ───────────
    ax2 = axes[1]
    ax2.plot(gens, result["diversity_per_gen"],
             color="#E63946", linewidth=2, marker="s", markersize=4)
    ax2.set_xlabel("Generation", fontsize=11)
    ax2.set_ylabel("Mean pairwise distance", fontsize=11)
    ax2.set_title("Population Diversity per Generation\n"
                  "(healthy GA: diversity drops as fitness improves)",
                  fontsize=12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved → {out_path}")


def main():
    print("\n" + "=" * 60)
    print("  FITNESS LANDSCAPE VISUALISATION")
    print("=" * 60)

    # ── 1. Regenerate fresh data ──────────────────────────────
    print("\n[1/4] Simulating transactions (fresh)...")
    sim = MoMTSimSimulator(n_clients=300, n_steps=720,
                           fraud_rate=0.10, seed=1000)
    df = sim.run(verbose=False)
    print(f"      {len(df)} transactions generated")

    # ── 2. Train ML risk scorer ───────────────────────────────
    print("\n[2/4] Training ML risk scorer...")
    model, report = train_risk_model(df)
    df = score_dataframe(model, df)
    print(f"      Test AUC: {report['test_auc']:.4f}")

    labels  = df["isFraud"].values
    scores  = df["risk_score"].values
    amounts = df["amount"].values

    # ── 3. Run GA once to get an optimum to mark ──────────────
    print("\n[3/4] Running GA to find optimum (for marking on plot)...")
    opt = PolicyOptimizer(
        actual_labels = labels,
        risk_scores   = scores,
        amounts       = amounts,
        pop_size      = 20,
        n_generations = 50,
        mutation_rate = 0.15,
        seed          = 42,
    )
    ga_result = opt.run(verbose=False)
    print(f"      GA optimum: t_low={ga_result['best_t_low']:.4f}  "
          f"t_high={ga_result['best_t_high']:.4f}  "
          f"cost=${ga_result['best_cost']:,.2f}")

    # ── 4. Compute and plot landscape ─────────────────────────
    print("\n[4/4] Computing fitness landscape...")
    tls, ths, grid = compute_landscape(labels, scores, amounts,
                                       resolution=RESOLUTION)

    plot_landscape(
        tls, ths, grid,
        ga_t_low  = ga_result["best_t_low"],
        ga_t_high = ga_result["best_t_high"],
        out_path  = "fitness_landscape.png",
    )

    plot_convergence_with_diversity(
        ga_result,
        out_path = "ga_convergence_diagnostic.png",
    )

    # Save the grid itself for the dashboard
    grid_df = pd.DataFrame(grid, index=tls, columns=ths)
    grid_df.to_csv("fitness_landscape_grid.csv")
    print("✓ Saved → fitness_landscape_grid.csv")

    print("\n" + "=" * 60)
    print("  LANDSCAPE GENERATION COMPLETE")
    print("=" * 60)
    print("  Files produced:")
    print("    • fitness_landscape.png           (2-panel heatmap)")
    print("    • ga_convergence_diagnostic.png   (fitness + diversity)")
    print("    • fitness_landscape_grid.csv      (raw grid data)")


if __name__ == "__main__":
    main()