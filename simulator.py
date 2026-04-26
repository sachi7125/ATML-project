"""
 Transaction Simulator

What this file does
-------------------
It creates a MoMTSimSimulator class that generates a realistic
table of mobile money transactions.  Every row in the output
matches the exact column structure of the real MoMTSim dataset:

    step | transactionType | amount | initiator | oldBalInitiator |
    newBalInitiator | recipient | oldBalRecipient | newBalRecipient |
    isFraud

The balance update logic mirrors the paper (Section 4):
  • Deposit    → money flows INTO the initiator's account
  • Withdrawal → money flows OUT of the initiator's account
  • Transfer   → money moves from initiator TO recipient
  • Payment    → same flow as Transfer (initiator pays merchant)
  • Debit      → money moves from initiator TO a bank (recipient)

Three fraud typologies from the paper are injected:
  1. Account Takeover / SIM Swap
  2. Refund Fraud
  3. Fake Credentials

"""

import numpy as np
import pandas as pd



# CONSTANTS 

# The five transaction types the paper describes 
TRANSACTION_TYPES = ["Deposit", "Withdrawal", "Transfer", "Payment", "Debit"]

# How often each type occurs
TYPE_WEIGHTS = [0.589, 0.135, 0.263, 0.012, 0.001]

# Typical transaction amounts (mean, std) in virtual currency units.
AMOUNT_PARAMS = {
    "Deposit":    (350_000, 200_000),
    "Withdrawal": (280_000, 160_000),
    "Transfer":   (420_000, 300_000),
    "Payment":    (120_000,  80_000),
    "Debit":      ( 70_000,  40_000),
}

# Minimum sensible amount for any transaction
MIN_AMOUNT = 100.0


# HELPER – draw a realistic positive amount


def _sample_amount(tx_type: str, rng: np.random.Generator) -> float:
    """
    Draw a random transaction amount for the given type.
    We use a normal distribution clipped at MIN_AMOUNT so
    we never get zero or negative amounts.
    """
    mu, sigma = AMOUNT_PARAMS[tx_type]
    amount = rng.normal(mu, sigma)
    return max(MIN_AMOUNT, float(amount))



# BALANCE UPDATE LOGIC

def _update_balances(tx_type: str,
                     amount: float,
                     init_bal: float,
                     recip_bal: float):
   
    if tx_type == "Deposit":
        # Money coming IN to the initiator
        new_init  = init_bal  + amount
        new_recip = recip_bal               

    elif tx_type == "Withdrawal":
        # Money going OUT of the initiator
        actual    = min(amount, init_bal)   
        new_init  = init_bal  - actual
        new_recip = recip_bal              

    elif tx_type in ("Transfer", "Payment"):
        # Initiator sends money to recipient
        actual    = min(amount, init_bal)
        new_init  = init_bal  - actual
        new_recip = recip_bal + actual

    elif tx_type == "Debit":
        # Initiator moves money to their linked bank account (recipient = bank)
        actual    = min(amount, init_bal)
        new_init  = init_bal  - actual
        new_recip = recip_bal + actual

    else:
        # Fallback – no change (should never happen with our type list)
        new_init  = init_bal
        new_recip = recip_bal

    return round(new_init, 2), round(new_recip, 2)



# FRAUD INJECTION HELPERS


def _inject_account_takeover(init_bal: float, rng: np.random.Generator) -> dict:
    """
    Fraud Type 1 – Account Takeover (SIM Swap / Lost Credentials).

    Paper description (Section 4):
    A criminal replaces the victim's SIM card and gains control of
    the mobile money account, then drains it via multiple withdrawals
    or a large transfer.

    Signature:
      • Transaction type: Withdrawal or Transfer
      • Amount: large — drains 70 %–100 % of the balance in one go
    """
    drain = rng.uniform(0.70, 1.00)        # drain 70–100 % of balance
    amount = max(MIN_AMOUNT, init_bal * drain)
    tx_type = rng.choice(["Withdrawal", "Transfer"],
                         p=[0.55, 0.45])   # slightly more withdrawals
    return {"transactionType": tx_type, "amount": amount}


def _inject_refund_fraud(rng: np.random.Generator) -> dict:
    """
    Fraud Type 2 – Refund Fraud.

    Paper description (Section 4):
    Fraudster makes a Payment then repeatedly requests refunds from
    vulnerable merchants.  The amount is inflated well above normal.

    Signature:
      • Transaction type: Payment
      • Amount: ~2–3× the normal payment range
    """
    mu, sigma = AMOUNT_PARAMS["Payment"]
    amount = max(MIN_AMOUNT, rng.normal(mu * 2.5, sigma))
    return {"transactionType": "Payment", "amount": amount}


def _inject_fake_credentials(rng: np.random.Generator) -> dict:
    """
    Fraud Type 3 – Fake Credentials (stolen NIN / phone / email).

    Paper description (Section 4):
    Fraudster opens a mobile money account using someone else's
    identity details, then uses it to move money.

    Signature:
      • Transaction type: Transfer
      • Amount: structured just below detection thresholds
        (a technique called 'structuring')
    """
    # Structuring: keep amounts between 40 %–90 % of a 500k threshold
    threshold = 500_000
    amount = rng.uniform(threshold * 0.40, threshold * 0.90)
    return {"transactionType": "Transfer", "amount": amount}


# ──────────────────────────────────────────────
# MAIN CLASS
# ──────────────────────────────────────────────

class MoMTSimSimulator:
    """
    
    Parameters
    ----------
    n_clients    : number of simulated users (clients)
    n_steps      : simulation horizon in hours (paper uses 720 = 30 days)
    fraud_rate   : probability that any given transaction is fraudulent
    seed         : random seed for reproducibility (paper uses seed=1000)

    Usage
    -----
        sim = MoMTSimSimulator(n_clients=200, n_steps=720, seed=42)
        df  = sim.run()
        df.to_csv("transactions.csv", index=False)
    """

    def __init__(self,
                 n_clients: int  = 200,
                 n_steps:   int  = 720,
                 fraud_rate: float = 0.10,   # paper V1 = ~10 %
                 seed:       int  = 42):

        self.n_clients  = n_clients
        self.n_steps    = n_steps
        self.fraud_rate = fraud_rate
        self.seed       = seed

        # Create a reproducible random number generator
        # NOTE: we deliberately do NOT call random.seed() because the
        # simulator never uses Python's stdlib random module — only self.rng.
        # Calling random.seed() here would pollute the global RNG state and
        # cause downstream scripts to see slightly different data depending
        # on what ran before them.
        self.rng = np.random.default_rng(seed)

        # Build the client pool
        # Each client is just a dict with an ID and a starting balance.
        # Balances are log-normally distributed (right-skewed, like real wallets).
        self.clients = self._create_clients()

        # This list will hold every transaction row before we make a DataFrame
        self._records = []

    # ── private: create clients ────────────────────────────────────────────

    def _create_clients(self) -> list:
        """
        Create n_clients with a realistic initial balance distribution.
        Log-normal distribution gives a few rich users and many with
        modest balances — common in mobile money ecosystems.
        """
        clients = []
        for i in range(self.n_clients):
            balance = float(self.rng.lognormal(mean=13.0, sigma=1.2))
            clients.append({
                "id":      f"C{i:05d}",   # e.g. C00001, C00042
                "balance": round(balance, 2),
            })
        return clients

    # ── private: pick a fraud pattern ─────────────────────────────────────

    def _pick_fraud_override(self, initiator: dict) -> dict:
        """
        Randomly choose one of the three fraud typologies and return
        a dict with the overridden 'transactionType' and 'amount'.
        """
        fraud_type = self.rng.choice(
            ["account_takeover", "refund_fraud", "fake_credentials"],
            p=[0.40, 0.35, 0.25],   # weights from paper discussion
        )

        if fraud_type == "account_takeover":
            return _inject_account_takeover(initiator["balance"], self.rng)
        elif fraud_type == "refund_fraud":
            return _inject_refund_fraud(self.rng)
        else:
            return _inject_fake_credentials(self.rng)

    # ── private: simulate one transaction ─────────────────────────────────

    def _make_transaction(self, step: int) -> dict:
        """
        Create a single transaction record for the given time step.

        Steps:
          1. Pick two different clients (initiator and recipient).
          2. Decide if this is a fraud transaction.
          3. Choose transaction type and amount (fraud overrides type/amount).
          4. Apply balance update logic.
          5. Return a row dict with all required columns.
        """
        # 1. Pick two different clients at random
        idx_a, idx_b = self.rng.choice(self.n_clients, size=2, replace=False)
        initiator = self.clients[idx_a]
        recipient = self.clients[idx_b]

        # 2. Decide fraud or legitimate
        is_fraud = int(self.rng.random() < self.fraud_rate)

        if is_fraud:
            # 3a. Let the fraud injector choose the type and amount
            override = self._pick_fraud_override(initiator)
            tx_type  = override["transactionType"]
            amount   = round(override["amount"], 2)
        else:
            # 3b. Normal transaction: pick type by realistic weights
            tx_type = self.rng.choice(TRANSACTION_TYPES, p=TYPE_WEIGHTS)
            amount  = round(_sample_amount(tx_type, self.rng), 2)

        # 4. Record old balances BEFORE the update
        old_bal_init  = initiator["balance"]
        old_bal_recip = recipient["balance"]

        # 4b. Apply the balance change (modifies the dicts in-place via return)
        new_bal_init, new_bal_recip = _update_balances(
            tx_type, amount, old_bal_init, old_bal_recip
        )

        # Persist updated balances back to the client pool
        self.clients[idx_a]["balance"] = new_bal_init
        self.clients[idx_b]["balance"] = new_bal_recip

        # 5. Build the row (column names match MoMTSim paper, Table 3)
        return {
            "step":             step,
            "transactionType":  tx_type,
            "amount":           amount,
            "initiator":        initiator["id"],
            "oldBalInitiator":  old_bal_init,
            "newBalInitiator":  new_bal_init,
            "recipient":        recipient["id"],
            "oldBalRecipient":  old_bal_recip,
            "newBalRecipient":  new_bal_recip,
            "isFraud":          is_fraud,
        }

    # ── public: run the simulation ─────────────────────────────────────────

    def run(self, avg_tx_per_step: int = 5, verbose: bool = True) -> pd.DataFrame:
        """
        Run the full simulation and return a pandas DataFrame.

        Parameters
        ----------
        avg_tx_per_step : average number of transactions per time step.
                          Actual count is Poisson-distributed around this.
        verbose         : if True, print a progress update every 100 steps.

        Returns
        -------
        pd.DataFrame with columns:
            step, transactionType, amount, initiator,
            oldBalInitiator, newBalInitiator, recipient,
            oldBalRecipient, newBalRecipient, isFraud
        """
        self._records = []   # reset in case run() is called more than once

        for step in range(self.n_steps):

            # Number of transactions this step follows a Poisson distribution
            # (random bursts, not a fixed count — more realistic)
            n_tx = int(self.rng.poisson(lam=avg_tx_per_step))

            for _ in range(n_tx):
                row = self._make_transaction(step)
                self._records.append(row)

            # Optional progress print
            if verbose and step % 100 == 0:
                total_so_far = len(self._records)
                print(f"  Step {step:4d}/{self.n_steps} — "
                      f"{total_so_far:,} transactions generated so far")

        # Convert list of dicts to a DataFrame
        df = pd.DataFrame(self._records)

        if verbose:
            n_fraud = df["isFraud"].sum()
            pct     = 100 * n_fraud / len(df)
            print(f"\n✓ Done!  {len(df):,} total transactions | "
                  f"{n_fraud:,} fraudulent ({pct:.2f} %)")

        return df

    # ── public: quick summary ──────────────────────────────────────────────

    def summary(self, df: pd.DataFrame):
        """Print a readable summary of the generated dataset."""
        print("\n" + "=" * 50)
        print("  DATASET SUMMARY")
        print("=" * 50)
        print(f"  Total transactions : {len(df):,}")
        print(f"  Fraud transactions : {df['isFraud'].sum():,} "
              f"({100*df['isFraud'].mean():.2f} %)")
        print(f"  Simulation steps   : {df['step'].nunique()}")
        print()
        print("  Transaction type breakdown:")
        counts = df["transactionType"].value_counts()
        for ttype, cnt in counts.items():
            print(f"    {ttype:<12} {cnt:>7,}  ({100*cnt/len(df):.1f} %)")
        print()
        print("  Amount statistics (all transactions):")
        print(df["amount"].describe().to_string())
        print("=" * 50)


# ──────────────────────────────────────────────
# QUICK TEST  (run this file directly)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("Running MoMTSim Simulator — Step 1\n")

    sim = MoMTSimSimulator(
        n_clients  = 300,      # 300 simulated users
        n_steps    = 720,      # 720 hours = 30 days (same as paper)
        fraud_rate = 0.10,     # 10 % fraud (matches Dataset V1 ~10.20 %)
        seed       = 1000,     # same seed as paper (Table 4)
    )

    df = sim.run(avg_tx_per_step=5, verbose=True)
    sim.summary(df)

    # Save to CSV
    out = "momtsim_transactions.csv"
    df.to_csv(out, index=False)
    print(f"\n  Saved → {out}")

    # Show first few rows
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))