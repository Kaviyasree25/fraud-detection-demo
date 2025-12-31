import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
import os

# ----------------------------
# App config
# ----------------------------
st.set_page_config(page_title="Fraud Detection Demo", page_icon="💳", layout="wide")

# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.title("Controls")
seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)
n_transactions = st.sidebar.slider("Number of transactions", 100, 3000, 500, step=100)
contamination = st.sidebar.slider("Expected fraud rate (contamination)", 0.01, 0.30, 0.10, step=0.01)
train_size = st.sidebar.slider("Train split (%)", 50, 95, 80, step=1)
score_threshold = st.sidebar.slider(
    "Anomaly score threshold (lower = more anomalous)", 
    -0.5, 0.5, 0.0, step=0.01
)
show_details = st.sidebar.checkbox("Show model details", value=False)

# ----------------------------
# Data generation
# ----------------------------
def generate_transactions(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    locations = ["NY", "London", "Tokyo", "Mumbai"]
    merchants = ["Groceries", "Electronics", "Travel", "Dining", "Utilities", "Online"]
    device = ["Mobile", "Web", "POS"]

    amount = rng.normal(450, 180, n).clip(5, 3000)
    hour = rng.integers(0, 24, n)
    location = rng.choice(locations, n, p=[0.35, 0.25, 0.20, 0.20])
    merchant = rng.choice(merchants, n)
    device_type = rng.choice(device, n, p=[0.6, 0.3, 0.1])

    df = pd.DataFrame({
        "amount": amount.astype(float),
        "hour": hour.astype(int),
        "location": location,
        "merchant": merchant,
        "device": device_type,
    })

    # Inject anomalies
    n_anom = max(1, int(n * 0.08))
    idx = rng.choice(np.arange(n), size=n_anom, replace=False)

    df.loc[idx[: n_anom // 3], "amount"] = rng.normal(3000, 500, n_anom // 3).clip(1500, 10000)
    df.loc[idx[: n_anom // 3], "hour"] = rng.choice([2, 3, 4], n_anom // 3)
    df.loc[idx[n_anom // 3: 2 * n_anom // 3], "location"] = "Tokyo"
    df.loc[idx[2 * n_anom // 3:], "merchant"] = "Electronics"
    df.loc[idx[2 * n_anom // 3:], "device"] = "Web"

    df["transaction_id"] = np.arange(1, n + 1)
    df["timestamp"] = pd.to_datetime("2025-01-01") + pd.to_timedelta(df["hour"], unit="h")

    return df[["transaction_id", "timestamp", "amount", "hour", "location", "merchant", "device"]]

# ----------------------------
# Feature engineering
# ----------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.get_dummies(df[["location", "merchant", "device"]], drop_first=True)
    features = pd.concat([df[["amount", "hour"]], encoded], axis=1)
    return features

# ----------------------------
# Model training and scoring
# ----------------------------
def train_and_score(df: pd.DataFrame, contamination: float, train_pct: int, seed: int):
    X = build_features(df)
    split = int(len(X) * (train_pct / 100.0))
    X_train, X_test = X.iloc[:split], X.iloc[split:]

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=seed,
        bootstrap=True,
        n_jobs=-1,
    )
    model.fit(X_train)

    scores = model.decision_function(X)
    labels = model.predict(X)

    out = df.copy()
    out["anomaly_score"] = scores
    out["fraud_flag"] = np.where(labels == -1, "Suspicious", "Normal")
    return model, out

# ----------------------------
# Explainability (z-scores)
# ----------------------------
def compute_zscores(df: pd.DataFrame, features: list) -> pd.DataFrame:
    zdf = df.copy()
    for f in features:
        mean, std = df[f].mean(), df[f].std()
        zdf[f+"_z"] = (df[f] - mean) / std
    return zdf

# ----------------------------
# Main app
# ----------------------------
st.title("💳 Fraud Detection Mini‑Model")
st.caption("Synthetic transactions + Isolation Forest anomaly detection. Adjust sliders to see risk shift in real time.")

df = generate_transactions(n_transactions, seed)
model, scored = train_and_score(df, contamination, train_size, seed)

# KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total transactions", f"{len(scored):,}")
with col2:
    st.metric("Suspicious flagged", f"{(scored['fraud_flag']=='Suspicious').sum():,}")
with col3:
    st.metric("Expected fraud rate", f"{int(contamination*100)}%")
with col4:
    avg_amt = scored["amount"].mean()
    st.metric("Avg amount", f"{avg_amt:,.0f}")

# Charts
st.subheader("Transaction distribution")
c1, c2 = st.columns(2)
with c1:
    st.bar_chart(scored["hour"].value_counts().sort_index(), use_container_width=True)
with c2:
    st.bar_chart(scored.groupby("location")["amount"].mean(), use_container_width=True)

# Suspicious transactions with threshold filter
st.subheader("🚨 Suspicious transactions (filtered by threshold)")
suspicious = scored[
    (scored["fraud_flag"] == "Suspicious") & 
    (scored["anomaly_score"] < score_threshold)
].sort_values("anomaly_score")
st.dataframe(suspicious, use_container_width=True, height=300)

# Explainability
scored_z = compute_zscores(scored, ["amount", "hour"])
suspicious_z = scored_z[scored_z["fraud_flag"] == "Suspicious"]
st.subheader("🔍 Explainability (z-scores)")
st.write("Higher absolute z-scores indicate unusual values compared to dataset average.")
st.dataframe(
    suspicious_z[["transaction_id","amount","hour","amount_z","hour_z","fraud_flag"]],
    use_container_width=True, height=300
)

# Full dataset expandable
with st.expander("Show full dataset"):
    st.dataframe(scored.sort_values("timestamp"), use_container_width=True, height=350)

# Download buttons
st.download_button(
    label="Download suspicious transactions (CSV)",
    data=suspicious.to_csv(index=False).encode("utf-8"),
    file_name="suspicious_transactions.csv",
    mime="text/csv",
)
st.download_button(
    label="Download full scored dataset (CSV)",
    data=scored.to_csv(index=False).encode("utf-8"),
    file_name="transactions_scored.csv",
    mime="text/csv",
)

# Logging
os.makedirs("logs", exist_ok=True)
log_file = f"logs/suspicious_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
suspicious.to_csv(log_file, index=False)
st.success(f"Suspicious transactions automatically logged to {log_file}")

# Optional: show model details
if show_details:
    st.subheader("Model details")
    st.write("Isolation Forest detects anomalies by isolating points in random trees; fewer splits imply higher anomaly.")
    st.code(repr(model), language="python")

st.caption("Demo note: This is synthetic data. In real systems, features include velocity checks, merchant history, device fingerprints, and geolocation consistency.")
