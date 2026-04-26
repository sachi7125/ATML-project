"""
cost_engine.py  —  Step 2b: The Cost Engine
============================================
Project: Mobile Money Fraud Detection
Reference: Azamuke et al. MoMTSim (2025)

What this file does
-------------------
Defines the "price of mistakes" for a three-way decision system:

    BLOCK   — we refuse the transaction entirely
    REVIEW  — we flag it for a human analyst to check
    APPROVE — we let it through automatically

Every decision can be RIGHT or WRONG.  The Cost Engine calculates
the total financial damage for any given pair of thresholds (t_low, t_high)
and a set of risk scores.  This total cost is what the Genetic Algorithm
(Step 3) will try to minimise.

Decision rule (visualised):
  ┌─────────────────────────────────────────────┐
  │ risk_score │  0.0 ──── t_low ──── t_high ── 1.0 │
  │ action     │  APPROVE │  REVIEW  │   BLOCK       │
  └─────────────────────────────────────────────┘

Usage
-----
    from cost_engine import CostEngine

    engine = CostEngine()
    result = engine.calculate_total_cost(
        actual_labels = df["isFraud"].values,
        risk_scores   = df["risk_score"].values,
        amounts       = df["amount"].values,
        t_low  = 0.30,
        t_high = 0.70,
    )
    print(result["total_cost"])
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Union


# ─────────────────────────────────────────────────────────────────
# Cost Constants
# ─────────────────────────────────────────────────────────────────

# We define these as module-level constants so you can easily change
# them in one place and every function picks up the new values.

COST_FRICTION = 10.0    # Fixed penalty for blocking a LEGITIMATE customer.
                         # Represents lost goodwill, customer service calls,
                         # and churn risk.  Small but real.

COST_REVIEW   = 2.0     # Fixed cost for sending any transaction to a human
                         # analyst for review.  Covers analyst time per case.

# COST_FRAUD_LOSS is NOT a fixed constant —
# it equals the AMOUNT of the transaction.
# If we miss a fraud (approve a fraudulent transaction), we lose the money.


# ─────────────────────────────────────────────────────────────────
# Decision labels (for readability)
# ─────────────────────────────────────────────────────────────────

APPROVE = "APPROVE"
REVIEW  = "REVIEW"
BLOCK   = "BLOCK"


# ─────────────────────────────────────────────────────────────────
# CostEngine class
# ─────────────────────────────────────────────────────────────────

class CostEngine:
    """
    Calculates the total financial cost of a three-way decision policy.

    Parameters
    ----------
    cost_friction : penalty for blocking a legitimate customer (default $10)
    cost_review   : cost per transaction sent to human review (default $2)

    The fraud loss is always the transaction amount — if we miss a fraud,
    we lose whatever money moved.
    """

    def __init__(self,
                 cost_friction: float = COST_FRICTION,
                 cost_review:   float = COST_REVIEW):
        self.cost_friction = cost_friction
        self.cost_review   = cost_review

    # ── Core decision logic ───────────────────────────────────────

    def assign_action(self,
                      risk_scores: np.ndarray,
                      t_low:  float,
                      t_high: float) -> np.ndarray:
        """
        Map each risk score to one of three actions using the thresholds.

        Rule:
          risk_score > t_high         →  BLOCK
          t_low < risk_score <= t_high →  REVIEW
          risk_score <= t_low          →  APPROVE

        Parameters
        ----------
        risk_scores : array of floats in [0, 1]
        t_low       : lower threshold  (approve vs review boundary)
        t_high      : upper threshold  (review vs block boundary)

        Returns
        -------
        numpy array of strings: "APPROVE", "REVIEW", or "BLOCK"
        """
        actions = np.where(
            risk_scores > t_high, BLOCK,
            np.where(risk_scores > t_low,  REVIEW, APPROVE)
        )
        return actions

    # ── Total cost calculation ────────────────────────────────────

    def calculate_total_cost(self,
                             actual_labels: np.ndarray,
                             risk_scores:   np.ndarray,
                             amounts:       np.ndarray,
                             t_low:  float,
                             t_high: float) -> dict:
        """
        Calculate the total financial cost for a given pair of thresholds.

        HOW IT WORKS  (for your presentation):
        -----------------------------------------------
        We loop through every transaction.  For each one we know:
          • The action we took  (BLOCK / REVIEW / APPROVE)
          • Whether it was actually fraud or not  (actual_labels)
          • The transaction amount

        Then we apply this cost table:

        ┌────────────┬──────────────┬──────────────────────────────────────┐
        │  Action    │  Reality     │  Cost                                │
        ├────────────┼──────────────┼──────────────────────────────────────┤
        │  APPROVE   │  Legitimate  │  $0          (correct, no cost)      │
        │  APPROVE   │  FRAUD       │  -amount     (missed fraud = big loss)│
        │  REVIEW    │  Either      │  -$2         (analyst time, always)  │
        │  BLOCK     │  FRAUD       │  $0          (correct block)         │
        │  BLOCK     │  Legitimate  │  -$10        (annoyed innocent user) │
        └────────────┴──────────────┴──────────────────────────────────────┘

        Note: costs are stored as negative numbers (losses).

        Parameters
        ----------
        actual_labels : array of 0/1 — ground truth (1 = fraud)
        risk_scores   : array of floats — model's fraud probability
        amounts       : array of floats — transaction amount (used for fraud loss)
        t_low         : lower threshold
        t_high        : upper threshold

        Returns
        -------
        dict with:
          total_cost        — scalar, sum of all losses (negative = bad)
          cost_breakdown    — dict of costs by category
          decisions_df      — DataFrame with every row's action and cost
          action_counts     — how many BLOCK/REVIEW/APPROVE decisions
        """
        # Step 1: assign an action to every transaction
        actions = self.assign_action(risk_scores, t_low, t_high)

        # Coerce inputs to NumPy arrays for vectorisation
        actual_labels = np.asarray(actual_labels)
        risk_scores   = np.asarray(risk_scores)
        amounts       = np.asarray(amounts, dtype=float)

        # Step 2: build masks ONCE and use them for both costs and breakdown
        is_fraud_arr = actual_labels.astype(bool)
        is_legit_arr = ~is_fraud_arr

        approve_mask = actions == APPROVE
        review_mask  = actions == REVIEW
        block_mask   = actions == BLOCK

        # Step 3: calculate individual costs — fully vectorised
        # APPROVE + fraud  → lose amount      (negative)
        # REVIEW  + any    → -cost_review     (fixed)
        # BLOCK   + legit  → -cost_friction   (fixed)
        # everything else  → 0
        costs = np.zeros(len(actual_labels), dtype=float)
        costs[approve_mask & is_fraud_arr] = -amounts[approve_mask & is_fraud_arr]
        costs[review_mask]                 = -self.cost_review
        costs[block_mask & is_legit_arr]   = -self.cost_friction

        cost_breakdown = {
            # Missed frauds  (worst outcome — big money lost)
            "missed_fraud_loss":    costs[approve_mask & is_fraud_arr].sum(),

            # Review costs   (small per-case analyst cost)
            "review_cost":          costs[review_mask].sum(),

            # Friction costs (blocking innocent people)
            "friction_cost":        costs[block_mask & is_legit_arr].sum(),
        }

        action_counts = {
            "APPROVE": int(approve_mask.sum()),
            "REVIEW":  int(review_mask.sum()),
            "BLOCK":   int(block_mask.sum()),
        }

        # Step 4: confusion-style counts for the breakdown table
        true_positives  = int((block_mask  & is_fraud_arr).sum())   # fraud blocked ✓
        false_positives = int((block_mask  & is_legit_arr).sum())   # legit blocked ✗
        true_negatives  = int((approve_mask& is_legit_arr).sum())   # legit approved ✓
        false_negatives = int((approve_mask& is_fraud_arr).sum())   # fraud approved ✗
        reviews_fraud   = int((review_mask & is_fraud_arr).sum())   # fraud reviewed
        reviews_legit   = int((review_mask & is_legit_arr).sum())   # legit reviewed

        # Build a row-level decisions DataFrame (useful for the Streamlit UI)
        decisions_df = pd.DataFrame({
            "actual":     actual_labels,
            "risk_score": risk_scores,
            "amount":     amounts,
            "action":     actions,
            "cost":       costs,
        })

        return {
            "total_cost":         float(costs.sum()),
            "cost_breakdown":     cost_breakdown,
            "action_counts":      action_counts,
            "confusion": {
                "true_positives":  true_positives,
                "false_positives": false_positives,
                "true_negatives":  true_negatives,
                "false_negatives": false_negatives,
                "reviews_fraud":   reviews_fraud,
                "reviews_legit":   reviews_legit,
            },
            "decisions_df":       decisions_df,
            "t_low":              t_low,
            "t_high":             t_high,
        }

    # ── Pretty print helper ───────────────────────────────────────

    def print_report(self, result: dict):
        """
        Print a human-readable cost report for a given result dict.
        """
        tc   = result["total_cost"]
        cb   = result["cost_breakdown"]
        ac   = result["action_counts"]
        conf = result["confusion"]

        print("\n" + "=" * 55)
        print("  COST ENGINE REPORT")
        print("=" * 55)
        print(f"  Thresholds:  t_low = {result['t_low']:.2f}  |  "
              f"t_high = {result['t_high']:.2f}")
        print()
        print("  Decision counts:")
        print(f"    APPROVE : {ac['APPROVE']:>6,}")
        print(f"    REVIEW  : {ac['REVIEW']:>6,}")
        print(f"    BLOCK   : {ac['BLOCK']:>6,}")
        print()
        print("  Outcome breakdown:")
        print(f"    Fraud blocked correctly (TP): {conf['true_positives']:>5,}")
        print(f"    Legit blocked by mistake (FP):{conf['false_positives']:>5,}  "
              f"→ friction cost")
        print(f"    Legit approved correctly (TN):{conf['true_negatives']:>5,}")
        print(f"    Fraud approved by mistake (FN):{conf['false_negatives']:>4,}  "
              f"→ fraud loss!")
        print(f"    Fraud sent to review:         {conf['reviews_fraud']:>5,}")
        print(f"    Legit sent to review:         {conf['reviews_legit']:>5,}")
        print()
        print("  Cost breakdown:")
        print(f"    Missed fraud loss  : ${cb['missed_fraud_loss']:>15,.2f}")
        print(f"    Review cost        : ${cb['review_cost']:>15,.2f}")
        print(f"    Friction cost      : ${cb['friction_cost']:>15,.2f}")
        print(f"    ─────────────────────────────────────")
        print(f"    TOTAL COST         : ${tc:>15,.2f}")
        print("=" * 55)


# ─────────────────────────────────────────────────────────────────
# Convenience function (for students who prefer functions)
# ─────────────────────────────────────────────────────────────────

def calculate_total_cost(actual_labels, risk_scores, amounts,
                         t_low, t_high,
                         cost_friction=COST_FRICTION,
                         cost_review=COST_REVIEW) -> dict:
    """
    Standalone function wrapper around CostEngine.calculate_total_cost().
    Use this if you prefer calling a function rather than a class method.

    Example
    -------
        result = calculate_total_cost(
            actual_labels = df["isFraud"].values,
            risk_scores   = df["risk_score"].values,
            amounts       = df["amount"].values,
            t_low  = 0.30,
            t_high = 0.70,
        )
        print("Total cost:", result["total_cost"])
    """
    engine = CostEngine(cost_friction=cost_friction, cost_review=cost_review)
    return engine.calculate_total_cost(
        actual_labels, risk_scores, amounts, t_low, t_high
    )


# ── Quick test ────────────────────────────────────────────────────
if __name__ == "__main__":
    from simulator    import MoMTSimSimulator
    from risk_scorer  import train_risk_model, score_dataframe

    # Generate data
    sim = MoMTSimSimulator(n_clients=300, n_steps=720,
                           fraud_rate=0.10, seed=1000)
    df  = sim.run(verbose=False)

    # Train risk model and score every transaction
    model, _ = train_risk_model(df)
    df = score_dataframe(model, df)

    # Run cost engine with default thresholds
    engine = CostEngine()
    result = engine.calculate_total_cost(
        actual_labels = df["isFraud"].values,
        risk_scores   = df["risk_score"].values,
        amounts       = df["amount"].values,
        t_low  = 0.30,
        t_high = 0.70,
    )
    engine.print_report(result)

    # Try a stricter policy (catch more fraud, more friction)
    print("\n  === Strict policy (t_low=0.10, t_high=0.40) ===")
    result2 = engine.calculate_total_cost(
        df["isFraud"].values, df["risk_score"].values,
        df["amount"].values, t_low=0.10, t_high=0.40
    )
    engine.print_report(result2)

    df.to_csv("transactions_scored.csv", index=False)
    print("\n✓ Saved → transactions_scored.csv")