import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n_base = 475

is_fraud = (rng.random(n_base) < 0.06).astype(int)
amount = rng.lognormal(mean=4.0, sigma=0.8, size=n_base).round(2)
account_age_days = rng.integers(1, 1000, size=n_base)
num_prev_txns = rng.integers(0, 100, size=n_base)

# LEAKAGE COLUMN: refund issued AFTER fraud is already confirmed
post_audit_refund = is_fraud * 100.0 + rng.normal(0, 0.5, size=n_base)

df = pd.DataFrame(
    {
        "amount": amount,
        "account_age_days": account_age_days,
        "num_prev_txns": num_prev_txns,
        "post_audit_refund": post_audit_refund.round(2),
        "is_fraud": is_fraud,
    }
)

# Inject 25 exact duplicate rows
duplicates = df.sample(n=25, random_state=42)
df_full = pd.concat([df, duplicates], ignore_index=True)

df_full.to_csv("examples/fraud_sample.csv", index=False)
print(f"Saved examples/fraud_sample.csv with {len(df_full)} rows.")