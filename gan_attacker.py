"""
gan_attacker.py  —  Step 4: Adversarial GAN (The Smart Hacker)  — FIXED
========================================================================
Project: Mobile Money Fraud Detection
Reference: Azamuke et al. MoMTSim (2025)

WHAT WAS WRONG IN THE PREVIOUS VERSION
--------------------------------------
The old training loop computed `loss = risk_scores.mean()` but then
threw it away and back-propagated a hand-written `proxy_loss` of
`amount + (1 - newBalInit)`.  That proxy had nothing to do with the
Guard's gradients, so the Generator just drove `amount → 0` and
`newBalInitiator → max`, which is a degenerate corner — not stealth
fraud.  It also generated physically impossible rows (newBal > oldBal
on a Transfer, etc.) that the Guard had never seen, so scores were
meaningless.

WHAT THIS FIX DOES (the standard "black-box attack" trick)
----------------------------------------------------------
The Guard is a scikit-learn model → no PyTorch gradients.  So we
train a small differentiable **surrogate** PyTorch MLP to mimic the
Guard's `predict_proba` on real transactions.  The Generator then
back-propagates through the surrogate.  Because the surrogate is
trained to match the Guard, lowering the surrogate's score also
lowers the real Guard's score — giving us genuine adversarial
gradients.

We also enforce realistic transaction physics on the Generator's
output (newBalInitiator = oldBalInitiator − amount, clipped at 0;
newBalRecipient = oldBalRecipient + amount) so that the rows the
Guard sees are the same shape as its training data.

Pipeline:
    1.  Fit a MinMax scaler on the real data.
    2.  Score every real row with the sklearn Guard → soft labels.
    3.  Train a PyTorch surrogate MLP on (features → Guard score).
    4.  Train the Generator against the surrogate.
    5.  Evaluate with the REAL Guard (honest test).

Reference alignment
-------------------
MoMTSim (Azamuke et al., 2025) defines the five transaction types
and balance-update rules used by the simulator.  This file treats
those rules as invariants the Generator must respect so that every
synthetic row is a valid MoMTSim-style Transfer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


# ─────────────────────────────────────────────────────────────
# STEP A: DATA STATISTICS  (filled in by fit_scaler)
# ─────────────────────────────────────────────────────────────

_FEATURE_STATS = {
    "amount":          (100.0,     2_000_000.0),
    "oldBalInitiator": (0.0,       5_000_000.0),
    "oldBalRecipient": (0.0,       5_000_000.0),
}


def fit_scaler(df: pd.DataFrame) -> None:
    """
    Learn min/max ranges from the simulated dataset.  Only the three
    variables the Generator directly controls are scaled; the two
    'new balance' columns are *derived* from them.
    """
    global _FEATURE_STATS
    for col in ("amount", "oldBalInitiator", "oldBalRecipient"):
        lo = float(df[col].min())
        hi = float(df[col].max())
        if hi <= lo:
            hi = lo + 1.0
        _FEATURE_STATS[col] = (lo, hi)
    print("  ✓ Scaler fitted to dataset statistics.")


def _scale_to_real(tensor: torch.Tensor) -> torch.Tensor:
    """
    Map a (N, 3) tensor in [0,1] to real dollar ranges for
    [amount, oldBalInitiator, oldBalRecipient].
    """
    out = torch.zeros_like(tensor)
    for i, col in enumerate(("amount", "oldBalInitiator", "oldBalRecipient")):
        lo, hi = _FEATURE_STATS[col]
        out[:, i] = tensor[:, i] * (hi - lo) + lo
    return out


# ─────────────────────────────────────────────────────────────
# STEP B: THE GENERATOR (The Hacker)
# ─────────────────────────────────────────────────────────────

NOISE_DIM  = 8
HIDDEN_DIM = 64
OUTPUT_DIM = 3   # amount, oldBalInitiator, oldBalRecipient (rest derived)


class FraudGenerator(nn.Module):
    """
    noise → Linear(8→32) → ReLU
          → Linear(32→64) → ReLU
          → Linear(64→3)  → Sigmoid

    The Generator only outputs the three *independent* quantities of
    a transaction.  The two derived balances are computed downstream
    so that every row obeys the paper's balance-update rules.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(NOISE_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIM, OUTPUT_DIM),
            nn.Sigmoid(),
        )

    def forward(self, noise: torch.Tensor) -> torch.Tensor:
        return self.network(noise)


# ─────────────────────────────────────────────────────────────
# STEP C: PHYSICS-AWARE FEATURE BUILDER (differentiable)
# ─────────────────────────────────────────────────────────────

# Column order the risk_scorer's engineer_features() produces.
# Keep this list in sync with risk_scorer.engineer_features.
_FEATURE_COLS = [
    "amount",
    "oldBalInitiator",
    "newBalInitiator",
    "oldBalRecipient",
    "newBalRecipient",
    "step",
    "balDropInitiator",
    "balRiseRecipient",
    "amountToBalance",
    "zeroAfter",
    "typeCode",
]


def _build_features_torch(real_scale: torch.Tensor) -> torch.Tensor:
    """
    Given a (N, 3) tensor [amount, oldBalInit, oldBalRecip] in real
    dollar values, compute the full (N, 11) feature vector expected
    by the Guard — entirely in PyTorch, so gradients flow through.

    Physics (Transfer):
        newBalInitiator = relu(oldBalInitiator - amount)
        newBalRecipient = oldBalRecipient + amount
    """
    amount   = real_scale[:, 0]
    oldInit  = real_scale[:, 1]
    oldRecip = real_scale[:, 2]

    newInit  = torch.relu(oldInit - amount)
    newRecip = oldRecip + amount

    step        = torch.full_like(amount, 360.0)           # middle of 720
    balDrop     = oldInit - newInit
    balRise     = newRecip - oldRecip
    amt_to_bal  = amount / (oldInit + 1.0)
    # Differentiable soft proxy for "zero after" — sharp sigmoid.
    zero_after  = torch.sigmoid(-newInit * 0.01)
    type_code   = torch.full_like(amount, 2.0)              # Transfer = 2

    return torch.stack(
        [amount, oldInit, newInit, oldRecip, newRecip, step,
         balDrop, balRise, amt_to_bal, zero_after, type_code],
        dim=1,
    )


def _tensor_to_dataframe(real_scale: torch.Tensor,
                         seed: int = 12345) -> pd.DataFrame:
    """
    Materialise a (N, 3) tensor into the exact row schema the real
    Guard (sklearn) expects, with balances obeying the paper's rules.

    REPRODUCIBILITY FIX: uses a local RNG with a fixed seed instead of
    np.random.randint() from the global state. The V2 version polluted
    np.random's global state, which cascaded into different results
    across consecutive script runs.
    """
    arr      = real_scale.detach().numpy()
    amount   = arr[:, 0]
    oldInit  = arr[:, 1]
    oldRecip = arr[:, 2]
    newInit  = np.maximum(oldInit - amount, 0.0)
    newRecip = oldRecip + amount

    local_rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "step":             local_rng.integers(1, 720, size=len(arr)),
        "transactionType":  "Transfer",
        "amount":           amount,
        "initiator":        "GHOST",
        "oldBalInitiator":  oldInit,
        "newBalInitiator":  newInit,
        "recipient":        "GHOST",
        "oldBalRecipient":  oldRecip,
        "newBalRecipient":  newRecip,
        "isFraud":          1,
    })


# ─────────────────────────────────────────────────────────────
# STEP D: THE SURROGATE DISCRIMINATOR (differentiable Guard)
# ─────────────────────────────────────────────────────────────

class SurrogateGuard(nn.Module):
    """
    Small MLP that mimics the sklearn Guard's predict_proba.  It is
    trained once on real data using the Guard's own scores as soft
    targets (knowledge distillation).  We then attack the surrogate,
    which transfers to the real Guard.
    """

    def __init__(self, in_dim: int = 11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_surrogate(guard_model,
                     df: pd.DataFrame,
                     epochs: int = 60,
                     lr: float = 1e-3) -> tuple[SurrogateGuard, torch.Tensor, torch.Tensor]:
    """
    Distil the sklearn Guard into a PyTorch surrogate.  Returns the
    trained surrogate plus the (mean, std) used to standardise
    inputs — the Generator must reuse these at attack time.
    """
    from risk_scorer import engineer_features

    X = engineer_features(df)[_FEATURE_COLS].values.astype("float32")
    y = guard_model.predict_proba(engineer_features(df))[:, 1].astype("float32")

    X_t = torch.tensor(X)
    y_t = torch.tensor(y)

    mu  = X_t.mean(dim=0)
    sd  = X_t.std(dim=0).clamp_min(1e-6)
    X_n = (X_t - mu) / sd

    surrogate = SurrogateGuard(in_dim=X.shape[1])
    opt  = optim.Adam(surrogate.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    print("  Distilling sklearn Guard into PyTorch surrogate...")
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        pred = surrogate(X_n)
        loss = loss_fn(pred, y_t)
        loss.backward()
        opt.step()
        if ep % 20 == 0 or ep == 1:
            print(f"    Surrogate epoch {ep:>3d}/{epochs}  "
                  f"BCE loss: {loss.item():.4f}")

    # Quick agreement check
    with torch.no_grad():
        agree = ((surrogate(X_n) > 0.5) == (y_t > 0.5)).float().mean().item()
    print(f"  ✓ Surrogate agrees with Guard on {agree*100:.1f}% of rows.")
    return surrogate, mu, sd


# ─────────────────────────────────────────────────────────────
# STEP E: BRIDGE — real Guard scoring (for honest evaluation)
# ─────────────────────────────────────────────────────────────

def _get_real_risk_scores(guard_model, fake_df: pd.DataFrame) -> np.ndarray:
    from risk_scorer import engineer_features
    X = engineer_features(fake_df)
    return guard_model.predict_proba(X)[:, 1]


# ─────────────────────────────────────────────────────────────
# STEP F: ADVERSARIAL TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def train_generator(guard_model,
                    df: pd.DataFrame,
                    n_epochs: int = 200,
                    batch_size: int = 64,
                    lr: float = 1e-3,
                    target_risk: float = 0.30) -> FraudGenerator:
    """
    Train the Generator to fool the Guard via a distilled surrogate.

    Each epoch:
      1. Sample noise → Generator → (amount, oldBalInit, oldBalRecip)
      2. Rescale to real dollars and enforce balance physics.
      3. Build the 11-feature vector in PyTorch (differentiable).
      4. Standardise with the surrogate's (mu, sd).
      5. Surrogate gives a score — **that** is the Generator's loss.
      6. Periodically sanity-check against the REAL sklearn Guard.
    """
    surrogate, mu, sd = _train_surrogate(guard_model, df)

    generator = FraudGenerator()
    optimizer = optim.Adam(generator.parameters(), lr=lr)

    print("\n" + "=" * 55)
    print("  STEP 4 — Adversarial GAN Training")
    print("=" * 55)
    print(f"  Epochs: {n_epochs} | Batch: {batch_size} | LR: {lr}")
    print(f"  Early-stop when real-Guard mean risk < {target_risk}")
    print("-" * 55)

    history: list[float] = []

    for epoch in range(1, n_epochs + 1):
        noise       = torch.randn(batch_size, NOISE_DIM)
        fake_norm   = generator(noise)
        fake_real   = _scale_to_real(fake_norm)
        feats       = _build_features_torch(fake_real)
        feats_n     = (feats - mu) / sd

        surrogate_scores = surrogate(feats_n)
        loss = surrogate_scores.mean()     # the Generator wants this low

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Honest check against the real sklearn Guard every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            with torch.no_grad():
                fake_df  = _tensor_to_dataframe(fake_real)
                real_mean = float(_get_real_risk_scores(guard_model, fake_df).mean())
            history.append(real_mean)
            print(f"  Epoch {epoch:>4d}/{n_epochs}  |  "
                  f"surrogate: {loss.item():.4f}  |  "
                  f"real Guard: {real_mean:.4f}")
            if real_mean < target_risk:
                print(f"\n  ✓ Early stop at epoch {epoch} "
                      f"— real-Guard mean {real_mean:.4f} < {target_risk}")
                break

    print("\n  Training complete.")
    if history:
        print(f"  Real-Guard mean risk: {history[0]:.4f} → {history[-1]:.4f}")

    return generator


# ─────────────────────────────────────────────────────────────
# STEP G: INJECT STEALTH FRAUD INTO A DATASET
# ─────────────────────────────────────────────────────────────

def inject_stealth_fraud(generator: FraudGenerator,
                         df: pd.DataFrame,
                         num_samples: int = 100) -> pd.DataFrame:
    print(f"\n  Injecting {num_samples} stealth fraud transactions...")

    with torch.no_grad():
        noise     = torch.randn(num_samples, NOISE_DIM)
        fake_norm = generator(noise)
        fake_real = _scale_to_real(fake_norm)

    stealth_df = _tensor_to_dataframe(fake_real)
    stealth_df["initiator"] = [f"STEALTH_{i:04d}" for i in range(num_samples)]
    stealth_df["recipient"] = [f"VICTIM_{i:04d}"  for i in range(num_samples)]

    combined = pd.concat([df, stealth_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"  ✓ Dataset expanded: {len(df):,} → {len(combined):,} rows "
          f"({num_samples} stealth rows)")
    return combined


# ─────────────────────────────────────────────────────────────
# STEP H: HONEST EVALUATION (against the REAL Guard)
# ─────────────────────────────────────────────────────────────

def evaluate_stealth(guard_model, generator: FraudGenerator,
                     n_samples: int = 500) -> np.ndarray:
    with torch.no_grad():
        noise     = torch.randn(n_samples, NOISE_DIM)
        fake_norm = generator(noise)
        fake_real = _scale_to_real(fake_norm)

    fake_df = _tensor_to_dataframe(fake_real)
    scores  = _get_real_risk_scores(guard_model, fake_df)

    low  = (scores < 0.30).mean() * 100
    mid  = ((scores >= 0.30) & (scores < 0.50)).mean() * 100
    high = (scores >= 0.50).mean() * 100

    print("\n" + "=" * 55)
    print("  STEALTH FRAUD EVALUATION (real sklearn Guard)")
    print("=" * 55)
    print(f"  Samples          : {n_samples}")
    print(f"  Mean risk score  : {scores.mean():.4f}")
    print(f"  Min / Max        : {scores.min():.4f} / {scores.max():.4f}")
    print()
    print(f"  LOW  (< 0.30)    : {low:5.1f}%  ← EVADED detection")
    print(f"  MID  (0.30-0.50) : {mid:5.1f}%  ← grey zone")
    print(f"  HIGH (>= 0.50)   : {high:5.1f}%  ← Guard would catch")
    print("=" * 55)
    return scores


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  GAN Attacker — Step 4 (fixed)")
    print("=" * 55)

    from simulator import MoMTSimSimulator
    from risk_scorer import train_risk_model, score_dataframe

    print("\n[1/4] Running simulator...")
    sim = MoMTSimSimulator(n_clients=300, n_steps=720,
                           fraud_rate=0.10, seed=1000)
    df = sim.run(verbose=False)

    print("\n[2/4] Training ML Guard...")
    guard_model, report = train_risk_model(df)
    print(f"  Guard test AUC: {report['test_auc']:.4f}")

    print("\n[3/4] Training the GAN Attacker...")
    fit_scaler(df)
    generator = train_generator(
        guard_model,
        df,
        n_epochs    = 200,
        batch_size  = 64,
        lr          = 1e-3,
        target_risk = 0.30,
    )

    print("\n[4/4] Evaluating stealth fraud...")
    evaluate_stealth(guard_model, generator, n_samples=500)

    df_with_stealth = inject_stealth_fraud(generator, df, num_samples=200)
    df_scored = score_dataframe(guard_model, df_with_stealth)

    regular_fraud  = df_scored[(df_scored["isFraud"] == 1) &
                               (~df_scored["initiator"].str.startswith("STEALTH"))]["risk_score"]
    stealth_scores = df_scored[df_scored["initiator"].str.startswith("STEALTH")]["risk_score"]

    print("\n  Risk Score Comparison:")
    print(f"  Regular fraud — mean: {regular_fraud.mean():.4f}")
    print(f"  Stealth fraud — mean: {stealth_scores.mean():.4f}")
    print("  (Lower = better at evading the Guard)")

    df_scored.to_csv("transactions_with_stealth.csv", index=False)
    print("\n✓ Saved → transactions_with_stealth.csv")