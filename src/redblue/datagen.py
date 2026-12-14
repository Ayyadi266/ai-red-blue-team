"""Lab trace generator — Red-Team scenario simulators (Module A / B1 foundation).

Owner: Red Team (Mohammed Ayyadi, Soufian Lahfia).

Each function below *simulates* one authorized lab scenario and emits network-flow
records with the same tabular schema as public IDS datasets (UNSW-NB15 style).
Nothing here touches a real network: flows are sampled from per-scenario
statistical profiles. This is the "dataset built by the team" option of B1 and
keeps the whole project inside the isolated lab (section 3).

Schema (one row == one flow)
----------------------------
flow_id      str   unique id            -> identifier, must be dropped (leakage, B5)
ts           str   ISO timestamp        -> metadata, dropped before modelling
proto        cat   tcp/udp/icmp
service      cat   http/ssh/dns/ftp/-
duration     float seconds
src_bytes    int
dst_bytes    int
src_pkts     int
dst_pkts     int
dst_port     int
conn_count   int   connections to same host in time window
srv_count    int   connections to same service in time window
failed_logins int  failed auth attempts observed in the flow
syn_ratio    float fraction of SYN packets (0..1)
scenario     cat   benign/recon/bruteforce/dos/web_attack  (narrative tag)
attack_cat   cat   == scenario (kept for reporting / per-category metrics)
label        int   0 = benign, 1 = attack  (target)
"""
from __future__ import annotations

import datetime as dt
import uuid

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "proto", "service", "duration", "src_bytes", "dst_bytes", "src_pkts",
    "dst_pkts", "dst_port", "conn_count", "srv_count", "failed_logins", "syn_ratio",
]
NUMERIC_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "dst_port",
    "conn_count", "srv_count", "failed_logins", "syn_ratio",
]
CATEGORICAL_FEATURES = ["proto", "service"]
ID_COLUMNS = ["flow_id", "ts"]        # dropped before modelling (B5 leakage control)
LABEL_COLUMN = "label"
CATEGORY_COLUMN = "attack_cat"

_START_TS = dt.datetime(2026, 1, 1, 9, 0, 0)


def _choice(rng, options, p):
    return rng.choice(options, p=p)


def _benign(rng, n):
    """Normal office/web traffic: short HTTP/DNS flows, no failed logins."""
    proto = rng.choice(["tcp", "udp"], size=n, p=[0.7, 0.3])
    service = rng.choice(["http", "dns", "ssh", "ftp", "-"], size=n, p=[0.5, 0.25, 0.1, 0.05, 0.1])
    return pd.DataFrame({
        "proto": proto,
        "service": service,
        "duration": np.abs(rng.normal(2.0, 1.5, n)),
        "src_bytes": rng.gamma(2.0, 400, n).astype(int),
        "dst_bytes": rng.gamma(2.5, 900, n).astype(int),
        "src_pkts": rng.poisson(12, n) + 1,
        "dst_pkts": rng.poisson(14, n) + 1,
        "dst_port": rng.choice([80, 443, 53, 22, 21, 8080], size=n, p=[.35, .35, .15, .07, .03, .05]),
        "conn_count": rng.poisson(3, n) + 1,
        "srv_count": rng.poisson(3, n) + 1,
        "failed_logins": np.zeros(n, dtype=int),
        "syn_ratio": np.clip(rng.normal(0.12, 0.05, n), 0, 1),
        "scenario": "benign",
    })


def _recon(rng, n):
    """Authorized reconnaissance (nmap-like): many short flows, many ports/hosts."""
    return pd.DataFrame({
        "proto": rng.choice(["tcp", "icmp"], size=n, p=[0.85, 0.15]),
        "service": rng.choice(["-", "http", "ssh"], size=n, p=[0.7, 0.2, 0.1]),
        "duration": np.abs(rng.normal(0.08, 0.05, n)),
        "src_bytes": rng.poisson(60, n) + 10,
        "dst_bytes": rng.poisson(40, n),
        "src_pkts": rng.poisson(2, n) + 1,
        "dst_pkts": rng.poisson(1, n),
        "dst_port": rng.integers(1, 10000, n),            # scanning a wide port range
        "conn_count": rng.poisson(60, n) + 20,            # hallmark of scanning
        "srv_count": rng.poisson(40, n) + 10,
        "failed_logins": np.zeros(n, dtype=int),
        "syn_ratio": np.clip(rng.normal(0.85, 0.1, n), 0, 1),   # mostly SYN probes
        "scenario": "recon",
    })


def _bruteforce(rng, n):
    """Simulated failed SSH logins: repeated short auth flows, many failures."""
    return pd.DataFrame({
        "proto": np.full(n, "tcp"),
        "service": np.full(n, "ssh"),
        "duration": np.abs(rng.normal(0.9, 0.4, n)),
        "src_bytes": rng.poisson(220, n) + 50,
        "dst_bytes": rng.poisson(180, n) + 40,
        "src_pkts": rng.poisson(10, n) + 3,
        "dst_pkts": rng.poisson(9, n) + 3,
        "dst_port": np.full(n, 22),
        "conn_count": rng.poisson(30, n) + 10,
        "srv_count": rng.poisson(28, n) + 10,
        "failed_logins": rng.poisson(8, n) + 2,            # hallmark of brute force
        "syn_ratio": np.clip(rng.normal(0.4, 0.1, n), 0, 1),
        "scenario": "bruteforce",
    })


def _dos(rng, n):
    """Anomalous pre-recorded traffic burst (high packet/byte volume)."""
    return pd.DataFrame({
        "proto": rng.choice(["tcp", "udp"], size=n, p=[0.6, 0.4]),
        "service": rng.choice(["http", "-"], size=n, p=[0.6, 0.4]),
        "duration": np.abs(rng.normal(3.5, 1.5, n)),
        "src_bytes": rng.gamma(3.0, 6000, n).astype(int),
        "dst_bytes": rng.gamma(1.2, 500, n).astype(int),
        "src_pkts": rng.poisson(400, n) + 100,             # flood
        "dst_pkts": rng.poisson(20, n) + 1,
        "dst_port": rng.choice([80, 443], size=n, p=[0.7, 0.3]),
        "conn_count": rng.poisson(200, n) + 80,
        "srv_count": rng.poisson(180, n) + 80,
        "failed_logins": np.zeros(n, dtype=int),
        "syn_ratio": np.clip(rng.normal(0.95, 0.05, n), 0, 1),
        "scenario": "dos",
    })


def _web_attack(rng, n):
    """HTTP tests against the local vulnerable app: larger payloads on 80/8080."""
    return pd.DataFrame({
        "proto": np.full(n, "tcp"),
        "service": np.full(n, "http"),
        "duration": np.abs(rng.normal(1.2, 0.6, n)),
        "src_bytes": rng.gamma(4.0, 1500, n).astype(int),  # long injection payloads
        "dst_bytes": rng.gamma(2.0, 1200, n).astype(int),
        "src_pkts": rng.poisson(25, n) + 5,
        "dst_pkts": rng.poisson(22, n) + 5,
        "dst_port": rng.choice([80, 8080, 443], size=n, p=[0.6, 0.3, 0.1]),
        "conn_count": rng.poisson(12, n) + 3,
        "srv_count": rng.poisson(10, n) + 3,
        "failed_logins": rng.binomial(1, 0.2, n),
        "syn_ratio": np.clip(rng.normal(0.3, 0.1, n), 0, 1),
        "scenario": "web_attack",
    })


_SCENARIOS = {
    "recon": _recon,
    "bruteforce": _bruteforce,
    "dos": _dos,
    "web_attack": _web_attack,
}


def generate_dataset(config: dict, inject_quality_issues: bool = True) -> pd.DataFrame:
    """Build the full labelled lab dataset from the scenario profiles.

    inject_quality_issues adds realistic defects (duplicates, missing values) so
    Module B has something genuine to clean (B3). Set False for a pristine set.
    """
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    dcfg = config["data"]

    parts = [_benign(rng, dcfg["n_benign"])]
    for name, n in dcfg["attack_mix"].items():
        parts.append(_SCENARIOS[name](rng, n))

    df = pd.concat(parts, ignore_index=True)
    df["attack_cat"] = df["scenario"]
    df["label"] = (df["scenario"] != "benign").astype(int)

    # Realism: blend a fraction of attack flows toward the benign profile so the
    # classes overlap ("stealthy" attacks). Without this, synthetic scenarios are
    # trivially separable (every model ~1.0), which is unrealistic and leaves the
    # adversarial module nothing to exploit. This makes recall < 1 and meaningful.
    stealth = float(dcfg.get("stealth_fraction", 0.0))
    if stealth > 0:
        df = _blend_stealth(df, rng, stealth)

    # Integer features that must stay non-negative integers
    for col in ["src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "conn_count",
                "srv_count", "failed_logins"]:
        df[col] = df[col].clip(lower=0).astype(int)
    df["duration"] = df["duration"].round(4)
    df["syn_ratio"] = df["syn_ratio"].round(4)

    # Shuffle, then attach metadata (id + monotonically increasing timestamps)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "flow_id", [uuid.UUID(bytes=rng.bytes(16)).hex for _ in range(len(df))])
    df.insert(1, "ts", [(_START_TS + dt.timedelta(seconds=2 * i)).isoformat() for i in range(len(df))])

    if inject_quality_issues:
        df = _inject_quality_issues(df, rng)
    return df


def _blend_stealth(df: pd.DataFrame, rng, fraction: float) -> pd.DataFrame:
    """Move a fraction of attack rows toward the benign centroid (harder cases).

    These rows keep label=1 (they *are* attacks) but their numeric features are
    pulled a random way toward benign means, producing genuine class overlap.
    """
    # Cast numerics to float so blended values fit (integers re-cast afterwards).
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    benign_mean = df.loc[df["label"] == 0, NUMERIC_FEATURES].mean()
    attack_idx = df.index[df["label"] == 1].to_numpy()
    n_stealth = int(fraction * len(attack_idx))
    chosen = rng.choice(attack_idx, size=n_stealth, replace=False)
    alpha = rng.uniform(0.55, 0.85, size=(n_stealth, 1))  # blend strength per row
    blended = (1 - alpha) * df.loc[chosen, NUMERIC_FEATURES].to_numpy() \
        + alpha * benign_mean.to_numpy()
    df.loc[chosen, NUMERIC_FEATURES] = blended
    return df


def _inject_quality_issues(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Add duplicates and missing values so Module B cleaning is meaningful (B3)."""
    # ~1.5% exact duplicate rows (new flow_id, identical features)
    n_dup = int(0.015 * len(df))
    dup = df.sample(n=n_dup, random_state=int(rng.integers(0, 1e6))).copy()
    dup["flow_id"] = [uuid.UUID(bytes=rng.bytes(16)).hex for _ in range(n_dup)]
    df = pd.concat([df, dup], ignore_index=True)

    # ~1% missing values scattered in two numeric columns
    for col in ["dst_bytes", "syn_ratio"]:
        idx = df.sample(frac=0.01, random_state=int(rng.integers(0, 1e6))).index
        df.loc[idx, col] = np.nan

    return df.sample(frac=1.0, random_state=int(rng.integers(0, 1e6))).reset_index(drop=True)


def main():
    """CLI: regenerate data/raw/lab_flows.csv from config.yaml."""
    from .common import DATA_RAW, ensure_dirs, get_logger, load_config

    ensure_dirs()
    log = get_logger("datagen")
    cfg = load_config()
    df = generate_dataset(cfg)
    out = DATA_RAW / "lab_flows.csv"
    df.to_csv(out, index=False)
    log.info("Generated %d flows -> %s", len(df), out)
    log.info("Class balance:\n%s", df["attack_cat"].value_counts().to_string())


if __name__ == "__main__":
    main()
