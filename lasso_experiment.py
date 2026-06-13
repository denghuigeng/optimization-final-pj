#!/usr/bin/env python3
"""LASSO sparse regression algorithm comparison.

The script is self contained: it generates synthetic sparse regression
benchmarks, downloads and caches two UCI regression datasets, runs multiple
LASSO solvers, and writes tables/figures.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import linalg
from scipy.optimize import minimize


Array = np.ndarray


@dataclass
class Dataset:
    name: str
    kind: str
    seed: int
    x_train: Array
    y_train: Array
    x_val: Array
    y_val: Array
    x_test: Array
    y_test: Array
    true_beta: Array | None
    feature_names: list[str]
    description: str
    source: str = ""


@dataclass
class SolverResult:
    algorithm: str
    x: Array
    history: pd.DataFrame
    runtime_sec: float


def soft_threshold(x: Array, tau: float) -> Array:
    return np.sign(x) * np.maximum(np.abs(x) - tau, 0.0)


def objective(a: Array, b: Array, x: Array, lam: float) -> float:
    m = a.shape[0]
    r = a @ x - b
    return 0.5 * float(r @ r) / m + lam * float(np.sum(np.abs(x)))


def smooth_grad(a: Array, b: Array, x: Array) -> Array:
    return a.T @ (a @ x - b) / a.shape[0]


def lipschitz_constant(a: Array) -> float:
    gram = a.T @ a / a.shape[0]
    return float(np.linalg.eigvalsh(gram).max()) + 1e-12


def prox_residual(a: Array, b: Array, x: Array, lam: float, l_const: float) -> float:
    grad = smooth_grad(a, b, x)
    prox = soft_threshold(x - grad / l_const, lam / l_const)
    return float(np.linalg.norm(l_const * (x - prox), ord=np.inf))


def standardize_splits(
    x_train: Array,
    y_train: Array,
    x_val: Array,
    y_val: Array,
    x_test: Array,
    y_test: Array,
    true_beta: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array | None]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-12] = 1.0
    y_mean = float(y_train.mean())

    x_train_s = (x_train - mean) / std
    x_val_s = (x_val - mean) / std
    x_test_s = (x_test - mean) / std
    y_train_c = y_train - y_mean
    y_val_c = y_val - y_mean
    y_test_c = y_test - y_mean
    beta_s = true_beta * std if true_beta is not None else None
    return x_train_s, y_train_c, x_val_s, y_val_c, x_test_s, y_test_c, beta_s


def generate_ar_design(rng: np.random.Generator, rows: int, cols: int, rho: float) -> Array:
    z = rng.normal(size=(rows, cols))
    if rho <= 0:
        return z
    x = np.empty_like(z)
    x[:, 0] = z[:, 0]
    scale = math.sqrt(max(1.0 - rho**2, 1e-12))
    for j in range(1, cols):
        x[:, j] = rho * x[:, j - 1] + scale * z[:, j]
    return x


def make_synthetic_dataset(
    name: str,
    seed: int,
    m_train: int,
    m_val: int,
    m_test: int,
    n_features: int,
    sparsity: int,
    rho: float,
    snr_db: float,
) -> Dataset:
    rng = np.random.default_rng(seed)
    total = m_train + m_val + m_test
    x = generate_ar_design(rng, total, n_features, rho)
    beta = np.zeros(n_features)
    support = rng.choice(n_features, size=sparsity, replace=False)
    beta[support] = rng.choice([-1.0, 1.0], size=sparsity) * rng.uniform(1.0, 2.5, size=sparsity)
    signal = x @ beta
    noise_std = np.std(signal) / math.sqrt(10.0 ** (snr_db / 10.0))
    y = signal + rng.normal(scale=noise_std, size=total)

    x_train = x[:m_train]
    y_train = y[:m_train]
    x_val = x[m_train : m_train + m_val]
    y_val = y[m_train : m_train + m_val]
    x_test = x[m_train + m_val :]
    y_test = y[m_train + m_val :]
    x_train, y_train, x_val, y_val, x_test, y_test, beta_s = standardize_splits(
        x_train, y_train, x_val, y_val, x_test, y_test, beta
    )
    return Dataset(
        name=name,
        kind="synthetic",
        seed=seed,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        true_beta=beta_s,
        feature_names=[f"x{j:03d}" for j in range(n_features)],
        description=f"AR({rho:.1f}) design, n={n_features}, s={sparsity}, SNR={snr_db:g}dB",
        source="Generated sparse linear model",
    )


def download_cached(url: str, cache_path: Path, timeout: int = 60) -> bytes:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return cache_path.read_bytes()
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    cache_path.write_bytes(response.content)
    return response.content


def read_zip_member(zip_bytes: bytes, suffix: str, **kwargs: object) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        matches = [name for name in zf.namelist() if name.endswith(suffix)]
        if not matches:
            raise FileNotFoundError(f"Cannot find {suffix} in archive")
        with zf.open(matches[0]) as fh:
            return pd.read_csv(fh, **kwargs)


def add_pairwise_products(frame: pd.DataFrame, columns: list[str], prefix: str) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    for i, left in enumerate(columns):
        out[f"{prefix}_{left}_sq"] = frame[left] * frame[left]
        for right in columns[i + 1 :]:
            out[f"{prefix}_{left}_x_{right}"] = frame[left] * frame[right]
    return pd.DataFrame(out, index=frame.index)


def temporal_split_dataset(
    name: str,
    x: pd.DataFrame,
    y: pd.Series,
    description: str,
    source: str,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> Dataset:
    x = x.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    joined = pd.concat([x, y.rename("target")], axis=1).dropna().reset_index(drop=True)
    y_arr = joined["target"].to_numpy(dtype=float)
    x_frame = joined.drop(columns=["target"])
    x_arr = x_frame.to_numpy(dtype=float)
    n = x_arr.shape[0]
    n_train = int(train_frac * n)
    n_val = int(val_frac * n)
    x_train = x_arr[:n_train]
    y_train = y_arr[:n_train]
    x_val = x_arr[n_train : n_train + n_val]
    y_val = y_arr[n_train : n_train + n_val]
    x_test = x_arr[n_train + n_val :]
    y_test = y_arr[n_train + n_val :]
    x_train, y_train, x_val, y_val, x_test, y_test, _ = standardize_splits(
        x_train, y_train, x_val, y_val, x_test, y_test, None
    )
    return Dataset(
        name=name,
        kind="real",
        seed=0,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        true_beta=None,
        feature_names=list(x_frame.columns),
        description=description + f"; samples={n}, features={x_frame.shape[1]}",
        source=source,
    )


def make_bike_sharing_dataset(data_dir: Path) -> Dataset:
    url = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
    archive = download_cached(url, data_dir / "bike_sharing_dataset.zip")
    raw = read_zip_member(archive, "hour.csv")

    target = np.log1p(raw["cnt"].astype(float))
    continuous = ["temp", "atemp", "hum", "windspeed"]
    categorical = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
    base = raw[continuous].astype(float).copy()
    dummies = pd.get_dummies(raw[categorical].astype("category"), prefix=categorical, drop_first=False, dtype=float)
    poly = add_pairwise_products(base, continuous, "cont")

    selected_dummy_cols = [
        col
        for col in dummies.columns
        if col.startswith(("hr_", "season_", "weathersit_", "workingday_"))
    ]
    interactions: dict[str, pd.Series] = {}
    for cont in continuous:
        for col in selected_dummy_cols:
            interactions[f"{cont}_x_{col}"] = base[cont] * dummies[col]
    x = pd.concat([base, dummies, poly, pd.DataFrame(interactions)], axis=1)
    return temporal_split_dataset(
        "real_bike_sharing",
        x,
        target,
        "UCI Bike Sharing hourly demand; target is log(1 + rental count), features include weather, calendar dummies, polynomial terms, and interactions",
        url,
    )


def make_wine_quality_dataset(data_dir: Path) -> Dataset:
    url = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
    archive = download_cached(url, data_dir / "wine_quality.zip")
    red = read_zip_member(archive, "winequality-red.csv", sep=";")
    white = read_zip_member(archive, "winequality-white.csv", sep=";")
    red["wine_type_red"] = 1.0
    white["wine_type_red"] = 0.0
    raw = pd.concat([red, white], ignore_index=True)

    target = raw["quality"].astype(float)
    base = raw.drop(columns=["quality"]).astype(float)
    numeric = [col for col in base.columns if col != "wine_type_red"]
    poly = add_pairwise_products(base, numeric, "chem")
    interactions = pd.DataFrame(
        {f"wine_type_red_x_{col}": base["wine_type_red"] * base[col] for col in numeric},
        index=base.index,
    )
    x = pd.concat([base, poly, interactions], axis=1)
    rng = np.random.default_rng(20260610)
    perm = rng.permutation(len(x))
    x = x.iloc[perm].reset_index(drop=True)
    target = target.iloc[perm].reset_index(drop=True)
    return temporal_split_dataset(
        "real_wine_quality",
        x,
        target,
        "UCI Wine Quality red/white physicochemical data; target is sensory quality score, features include chemistry variables, quadratic terms, and interactions",
        url,
    )


def append_history(
    rows: list[dict[str, float | int | str]],
    algorithm: str,
    iteration: int,
    started_at: float,
    a: Array,
    b: Array,
    x: Array,
    lam: float,
    l_const: float,
) -> None:
    rows.append(
        {
            "algorithm": algorithm,
            "iteration": iteration,
            "time_sec": time.perf_counter() - started_at,
            "objective": objective(a, b, x, lam),
            "prox_residual": prox_residual(a, b, x, lam, l_const),
        }
    )


def solve_subgradient(a: Array, b: Array, lam: float, max_iter: int, tol: float) -> SolverResult:
    algorithm = "Subgradient"
    l_const = lipschitz_constant(a)
    x = np.zeros(a.shape[1])
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    alpha0 = 0.7 / l_const
    append_history(rows, algorithm, 0, started, a, b, x, lam, l_const)
    for k in range(1, max_iter + 1):
        g = smooth_grad(a, b, x) + lam * np.sign(x)
        alpha = alpha0 / math.sqrt(k)
        x = x - alpha * g
        if k % 5 == 0 or k == max_iter:
            append_history(rows, algorithm, k, started, a, b, x, lam, l_const)
            if rows[-1]["prox_residual"] < tol:
                break
    return SolverResult(algorithm, x, pd.DataFrame(rows), time.perf_counter() - started)


def solve_ista(a: Array, b: Array, lam: float, max_iter: int, tol: float) -> SolverResult:
    algorithm = "ISTA"
    l_const = lipschitz_constant(a)
    x = np.zeros(a.shape[1])
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    append_history(rows, algorithm, 0, started, a, b, x, lam, l_const)
    for k in range(1, max_iter + 1):
        x = soft_threshold(x - smooth_grad(a, b, x) / l_const, lam / l_const)
        if k % 5 == 0 or k == max_iter:
            append_history(rows, algorithm, k, started, a, b, x, lam, l_const)
            if rows[-1]["prox_residual"] < tol:
                break
    return SolverResult(algorithm, x, pd.DataFrame(rows), time.perf_counter() - started)


def solve_fista(a: Array, b: Array, lam: float, max_iter: int, tol: float) -> SolverResult:
    algorithm = "FISTA"
    l_const = lipschitz_constant(a)
    x = np.zeros(a.shape[1])
    y = x.copy()
    t = 1.0
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    append_history(rows, algorithm, 0, started, a, b, x, lam, l_const)
    for k in range(1, max_iter + 1):
        x_old = x
        x = soft_threshold(y - smooth_grad(a, b, y) / l_const, lam / l_const)
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = x + ((t - 1.0) / t_new) * (x - x_old)
        t = t_new
        if k % 5 == 0 or k == max_iter:
            append_history(rows, algorithm, k, started, a, b, x, lam, l_const)
            if rows[-1]["prox_residual"] < tol:
                break
    return SolverResult(algorithm, x, pd.DataFrame(rows), time.perf_counter() - started)


def solve_coordinate_descent(a: Array, b: Array, lam: float, max_iter: int, tol: float) -> SolverResult:
    algorithm = "CoordinateDescent"
    m, n = a.shape
    l_const = lipschitz_constant(a)
    q = np.sum(a * a, axis=0) / m
    q[q < 1e-14] = 1.0
    x = np.zeros(n)
    residual = b.copy()
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    append_history(rows, algorithm, 0, started, a, b, x, lam, l_const)
    max_epochs = max(20, max_iter // 10)
    for epoch in range(1, max_epochs + 1):
        for j in range(n):
            residual += a[:, j] * x[j]
            rho_j = float(a[:, j] @ residual) / m
            x_new = soft_threshold(np.array([rho_j]), lam)[0] / q[j]
            residual -= a[:, j] * x_new
            x[j] = x_new
        append_history(rows, algorithm, epoch, started, a, b, x, lam, l_const)
        if rows[-1]["prox_residual"] < tol:
            break
    return SolverResult(algorithm, x, pd.DataFrame(rows), time.perf_counter() - started)


def solve_admm(
    a: Array,
    b: Array,
    lam: float,
    max_iter: int,
    tol: float,
    rho: float | None = None,
    name: str = "ADMM",
) -> SolverResult:
    algorithm = name
    m, n = a.shape
    l_const = lipschitz_constant(a)
    rho = float(rho if rho is not None else max(0.1, min(10.0, l_const)))
    ata = a.T @ a / m
    aty = a.T @ b / m
    factor = linalg.cho_factor(ata + rho * np.eye(n), lower=True, check_finite=False)
    x = np.zeros(n)
    z = np.zeros(n)
    u = np.zeros(n)
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    append_history(rows, algorithm, 0, started, a, b, z, lam, l_const)
    for k in range(1, max_iter + 1):
        x = linalg.cho_solve(factor, aty + rho * (z - u), check_finite=False)
        z_old = z
        z = soft_threshold(x + u, lam / rho)
        u = u + x - z
        if k % 5 == 0 or k == max_iter:
            append_history(rows, algorithm, k, started, a, b, z, lam, l_const)
            primal = float(np.linalg.norm(x - z))
            dual = float(rho * np.linalg.norm(z - z_old))
            rows[-1]["admm_primal_residual"] = primal
            rows[-1]["admm_dual_residual"] = dual
            if max(rows[-1]["prox_residual"], primal, dual) < tol:
                break
    return SolverResult(algorithm, z, pd.DataFrame(rows), time.perf_counter() - started)


def solve_smoothed_lbfgs(a: Array, b: Array, lam: float, max_iter: int, tol: float) -> SolverResult:
    algorithm = "SmoothedLBFGS"
    eps = 1e-4
    l_const = lipschitz_constant(a)
    rows: list[dict[str, float | int | str]] = []
    started = time.perf_counter()
    x0 = np.zeros(a.shape[1])

    def fun_and_grad(x: Array) -> tuple[float, Array]:
        r = a @ x - b
        smooth_abs = np.sqrt(x * x + eps * eps)
        value = 0.5 * float(r @ r) / a.shape[0] + lam * float(np.sum(smooth_abs))
        grad = a.T @ r / a.shape[0] + lam * x / smooth_abs
        return value, grad

    append_history(rows, algorithm, 0, started, a, b, x0, lam, l_const)

    counter = {"k": 0}

    def callback(xk: Array) -> None:
        counter["k"] += 1
        if counter["k"] % 5 == 0:
            append_history(rows, algorithm, counter["k"], started, a, b, xk, lam, l_const)

    result = minimize(
        lambda x: fun_and_grad(x),
        x0,
        jac=True,
        method="L-BFGS-B",
        callback=callback,
        options={"maxiter": max(30, max_iter // 4), "ftol": 1e-12, "gtol": tol, "maxls": 30},
    )
    x = np.asarray(result.x)
    append_history(rows, algorithm, int(result.nit), started, a, b, x, lam, l_const)
    return SolverResult(algorithm, x, pd.DataFrame(rows), time.perf_counter() - started)


SOLVERS: dict[str, Callable[[Array, Array, float, int, float], SolverResult]] = {
    "Subgradient": solve_subgradient,
    "ISTA": solve_ista,
    "FISTA": solve_fista,
    "CoordinateDescent": solve_coordinate_descent,
    "ADMM": solve_admm,
    "SmoothedLBFGS": solve_smoothed_lbfgs,
}


def validation_mse(dataset: Dataset, x: Array) -> float:
    residual = dataset.x_val @ x - dataset.y_val
    return float(np.mean(residual * residual))


def select_lambda(dataset: Dataset, max_iter: int, tol: float) -> tuple[float, pd.DataFrame]:
    lam_max = float(np.max(np.abs(dataset.x_train.T @ dataset.y_train)) / dataset.x_train.shape[0])
    ratios = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    rows = []
    best_lam = None
    best_mse = math.inf
    for ratio in ratios:
        lam = max(lam_max * float(ratio), 1e-12)
        result = solve_fista(dataset.x_train, dataset.y_train, lam, max(200, max_iter // 2), tol * 10)
        val_mse = validation_mse(dataset, result.x)
        rows.append(
            {
                "dataset": dataset.name,
                "kind": dataset.kind,
                "seed": dataset.seed,
                "lambda_ratio": ratio,
                "lambda": lam,
                "validation_mse": val_mse,
                "nnz": int(np.sum(np.abs(result.x) > 1e-5)),
            }
        )
        if val_mse < best_mse:
            best_mse = val_mse
            best_lam = lam
    assert best_lam is not None
    return best_lam, pd.DataFrame(rows)


def support_metrics(x_hat: Array, true_beta: Array | None, threshold: float) -> dict[str, float]:
    if true_beta is None:
        return {
            "relative_recovery_error": math.nan,
            "support_precision": math.nan,
            "support_recall": math.nan,
            "support_f1": math.nan,
        }
    pred = np.abs(x_hat) > threshold
    true = np.abs(true_beta) > 1e-10
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    rel_err = float(np.linalg.norm(x_hat - true_beta) / max(np.linalg.norm(true_beta), 1e-12))
    return {
        "relative_recovery_error": rel_err,
        "support_precision": precision,
        "support_recall": recall,
        "support_f1": f1,
    }


def summarize_result(dataset: Dataset, result: SolverResult, lam: float) -> dict[str, float | int | str]:
    x = result.x
    train_obj = objective(dataset.x_train, dataset.y_train, x, lam)
    test_res = dataset.x_test @ x - dataset.y_test
    threshold = 1e-4
    support = support_metrics(x, dataset.true_beta, threshold)
    final_res = prox_residual(dataset.x_train, dataset.y_train, x, lam, lipschitz_constant(dataset.x_train))
    return {
        "dataset": dataset.name,
        "kind": dataset.kind,
        "seed": dataset.seed,
        "description": dataset.description,
        "algorithm": result.algorithm,
        "lambda": lam,
        "final_objective": train_obj,
        "runtime_sec": result.runtime_sec,
        "iterations_recorded": int(result.history["iteration"].iloc[-1]),
        "test_mse": float(np.mean(test_res * test_res)),
        "nnz": int(np.sum(np.abs(x) > threshold)),
        "final_prox_residual": final_res,
        **support,
    }


def plot_task_curves(dataset: Dataset, traces: pd.DataFrame, out_dir: Path) -> None:
    task = traces[(traces["dataset"] == dataset.name) & (traces["seed"] == dataset.seed)]
    if task.empty:
        return
    for x_col, y_col, fname, ylabel in [
        ("iteration", "objective", "objective", "Objective"),
        ("time_sec", "objective", "objective_time", "Objective"),
        ("iteration", "prox_residual", "residual", "Proximal residual"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for algo, grp in task.groupby("algorithm"):
            ax.plot(grp[x_col], grp[y_col], label=algo, linewidth=1.8)
        ax.set_xlabel("Wall-clock time (s)" if x_col == "time_sec" else "Iteration / epoch")
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(f"{dataset.name} seed={dataset.seed}: {ylabel}")
        fig.tight_layout()
        fig.savefig(out_dir / f"{fname}_{dataset.name}_seed{dataset.seed}.png", dpi=180)
        plt.close(fig)


def plot_synthetic_coefficients(dataset: Dataset, results: list[SolverResult], out_dir: Path) -> None:
    if dataset.true_beta is None:
        return
    preferred = ["FISTA", "CoordinateDescent", "ADMM"]
    chosen = None
    for name in preferred:
        for result in results:
            if result.algorithm == name:
                chosen = result
                break
        if chosen is not None:
            break
    if chosen is None:
        return
    true_support = np.flatnonzero(np.abs(dataset.true_beta) > 1e-10)
    pred_support = np.flatnonzero(np.abs(chosen.x) > 1e-4)
    indices = np.unique(np.concatenate([true_support, pred_support]))[:120]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stem(indices, dataset.true_beta[indices], linefmt="C0-", markerfmt="C0o", basefmt=" ", label="true")
    ax.stem(indices + 0.18, chosen.x[indices], linefmt="C1-", markerfmt="C1s", basefmt=" ", label=chosen.algorithm)
    ax.set_title(f"{dataset.name} seed={dataset.seed}: true vs estimated coefficients")
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Coefficient")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"coefficients_{dataset.name}_seed{dataset.seed}.png", dpi=180)
    plt.close(fig)


def plot_summary(results: pd.DataFrame, out_dir: Path) -> None:
    for metric, fname, title in [
        ("test_mse", "summary_test_mse.png", "Test MSE by dataset and algorithm"),
        ("runtime_sec", "summary_runtime.png", "Runtime by dataset and algorithm"),
        ("support_f1", "summary_support_f1.png", "Synthetic support F1 by dataset and algorithm"),
    ]:
        data = results.copy()
        if metric == "support_f1":
            data = data[data["kind"] == "synthetic"]
        grouped = data.groupby(["dataset", "algorithm"], as_index=False)[metric].mean()
        if grouped.empty:
            continue
        datasets = list(grouped["dataset"].unique())
        algos = list(grouped["algorithm"].unique())
        width = 0.8 / len(algos)
        x = np.arange(len(datasets))
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, algo in enumerate(algos):
            vals = []
            for ds in datasets:
                match = grouped[(grouped["dataset"] == ds) & (grouped["algorithm"] == algo)]
                vals.append(float(match[metric].iloc[0]) if not match.empty else np.nan)
            ax.bar(x + i * width - 0.4 + width / 2, vals, width=width, label=algo)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=20, ha="right")
        ax.set_ylabel(metric)
        if metric in {"test_mse", "runtime_sec"}:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=180)
        plt.close(fig)


def admm_rho_sensitivity(dataset: Dataset, lam: float, max_iter: int, tol: float, out_dir: Path) -> pd.DataFrame:
    rho_values = [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    rows = []
    fig, ax = plt.subplots(figsize=(8, 5))
    for rho in rho_values:
        result = solve_admm(dataset.x_train, dataset.y_train, lam, max_iter, tol, rho=rho, name=f"ADMM_rho={rho:g}")
        hist = result.history
        ax.plot(hist["iteration"], hist["objective"], label=f"rho={rho:g}")
        rows.append(
            {
                "dataset": dataset.name,
                "seed": dataset.seed,
                "rho": rho,
                "final_objective": objective(dataset.x_train, dataset.y_train, result.x, lam),
                "runtime_sec": result.runtime_sec,
                "final_prox_residual": prox_residual(
                    dataset.x_train, dataset.y_train, result.x, lam, lipschitz_constant(dataset.x_train)
                ),
                "test_mse": float(np.mean((dataset.x_test @ result.x - dataset.y_test) ** 2)),
            }
        )
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective")
    ax.set_title(f"ADMM rho sensitivity: {dataset.name} seed={dataset.seed}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"admm_rho_sensitivity_{dataset.name}_seed{dataset.seed}.png", dpi=180)
    plt.close(fig)
    return pd.DataFrame(rows)


def write_real_feature_table(dataset: Dataset, solver_results: list[SolverResult], out_path: Path) -> None:
    if dataset.kind != "real":
        return
    rows = []
    for result in solver_results:
        coef = result.x
        nz = np.flatnonzero(np.abs(coef) > 1e-4)
        if len(nz) == 0:
            top = np.argsort(-np.abs(coef))[:10]
        else:
            top = nz[np.argsort(-np.abs(coef[nz]))[:20]]
        for idx in top:
            rows.append(
                {
                    "dataset": dataset.name,
                    "algorithm": result.algorithm,
                    "feature": dataset.feature_names[int(idx)],
                    "coefficient": float(coef[int(idx)]),
                    "abs_coefficient": float(abs(coef[int(idx)])),
                }
            )
    pd.DataFrame(rows).sort_values(["algorithm", "abs_coefficient"], ascending=[True, False]).to_csv(
        out_path, index=False
    )


def write_report(results: pd.DataFrame, lambda_df: pd.DataFrame, out_path: Path) -> None:
    lines = [
        "# LASSO sparse regression multi-algorithm experiment report",
        "",
        "## Experiment design",
        "",
        "Model: minimize 0.5/m * ||Ax-b||_2^2 + lambda * ||x||_1.",
        "Synthetic data measure both prediction and true sparse support recovery; Bike Sharing and Wine Quality measure prediction, sparsity, and selected real-world features.",
        "",
        "## Lambda selection",
        "",
        "Lambda is selected by validation MSE over ratios {0.005, 0.01, 0.02, 0.05, 0.1, 0.2} times lambda_max.",
        "",
    ]
    best_rows = results.loc[results.groupby(["dataset", "seed"])["test_mse"].idxmin()]
    lines.append("## Best test MSE per dataset/seed")
    lines.append("")
    for _, row in best_rows.iterrows():
        lines.append(
            f"- {row['dataset']} seed={int(row['seed'])}: {row['algorithm']} "
            f"test_mse={row['test_mse']:.4e}, objective={row['final_objective']:.4e}, nnz={int(row['nnz'])}."
        )
    lines.append("")

    synth = results[results["kind"] == "synthetic"]
    if not synth.empty:
        lines.append("## Synthetic support recovery")
        lines.append("")
        f1 = synth.groupby("algorithm")["support_f1"].mean().sort_values(ascending=False)
        for algo, value in f1.items():
            lines.append(f"- {algo}: mean support F1 = {value:.3f}")
        lines.append("")

    runtime = results.groupby("algorithm")["runtime_sec"].mean().sort_values()
    lines.append("## Mean runtime")
    lines.append("")
    for algo, value in runtime.items():
        lines.append(f"- {algo}: {value:.3f}s")
    lines.append("")
    lines.extend(
        [
            "## Suggested presentation conclusion",
            "",
            "- Subgradient is a useful non-smooth baseline but is usually slow.",
            "- ISTA is stable and simple; FISTA improves early objective decrease through Nesterov acceleration.",
            "- Coordinate descent is strong for medium-size LASSO because each coordinate has a closed-form soft-threshold update.",
            "- ADMM connects directly to augmented Lagrangian theory and exposes primal/dual residuals; rho tuning matters.",
            "- Smoothed L-BFGS can reduce a smooth surrogate quickly, but exact sparsity is weaker because |x| is approximated.",
            "",
            "## Output files",
            "",
            "- results_summary.csv: final metrics.",
            "- lambda_selection.csv: validation grid.",
            "- traces.csv: convergence traces.",
            "- selected_features_*.csv: selected features on each real dataset.",
            "- figures/*.png: convergence and summary plots.",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_dataset_metadata(datasets: list[Dataset], out_path: Path) -> None:
    rows = []
    for ds in datasets:
        rows.append(
            {
                "dataset": ds.name,
                "kind": ds.kind,
                "seed": ds.seed,
                "train_samples": ds.x_train.shape[0],
                "val_samples": ds.x_val.shape[0],
                "test_samples": ds.x_test.shape[0],
                "features": ds.x_train.shape[1],
                "description": ds.description,
                "source": ds.source,
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)


def build_datasets(seeds: int, data_dir: Path) -> list[Dataset]:
    datasets: list[Dataset] = []
    configs = [
        ("synthetic_gaussian", 250, 100, 100, 500, 25, 0.0, 20.0),
        ("synthetic_correlated", 300, 120, 120, 600, 35, 0.7, 20.0),
        ("synthetic_noisy_correlated", 300, 120, 120, 600, 35, 0.7, 10.0),
    ]
    for seed in range(seeds):
        for cfg in configs:
            datasets.append(make_synthetic_dataset(cfg[0], seed, *cfg[1:]))
    datasets.append(make_bike_sharing_dataset(data_dir))
    datasets.append(make_wine_quality_dataset(data_dir))
    return datasets


def run_experiment(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    data_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    Path(".mplconfig").mkdir(exist_ok=True)

    datasets = build_datasets(args.seeds, data_dir)
    write_dataset_metadata(datasets, out_dir / "dataset_metadata.csv")
    summary_rows: list[dict[str, float | int | str]] = []
    lambda_frames: list[pd.DataFrame] = []
    trace_frames: list[pd.DataFrame] = []
    rho_frames: list[pd.DataFrame] = []
    feature_frames: list[pd.DataFrame] = []

    for idx, dataset in enumerate(datasets, start=1):
        print(f"[{idx}/{len(datasets)}] Dataset {dataset.name} seed={dataset.seed}: {dataset.description}", flush=True)
        lam, lam_df = select_lambda(dataset, args.max_iter, args.tol)
        lambda_frames.append(lam_df)
        print(f"  selected lambda={lam:.4e}", flush=True)
        solver_results: list[SolverResult] = []
        for algo_name, solver in SOLVERS.items():
            print(f"  running {algo_name}", flush=True)
            result = solver(dataset.x_train, dataset.y_train, lam, args.max_iter, args.tol)
            solver_results.append(result)
            summary_rows.append(summarize_result(dataset, result, lam))
            hist = result.history.copy()
            hist["dataset"] = dataset.name
            hist["kind"] = dataset.kind
            hist["seed"] = dataset.seed
            hist["lambda"] = lam
            trace_frames.append(hist)

        if dataset.seed == 0:
            task_traces = pd.concat(trace_frames, ignore_index=True)
            plot_task_curves(dataset, task_traces, fig_dir)
            plot_synthetic_coefficients(dataset, solver_results, fig_dir)
            if dataset.name == "synthetic_gaussian":
                rho_frames.append(admm_rho_sensitivity(dataset, lam, max(200, args.max_iter // 2), args.tol, fig_dir))
        if dataset.kind == "real":
            feature_path = out_dir / f"selected_features_{dataset.name}.csv"
            write_real_feature_table(dataset, solver_results, feature_path)
            feature_frames.append(pd.read_csv(feature_path))

    results = pd.DataFrame(summary_rows)
    results["best_objective_gap"] = results["final_objective"] - results.groupby(["dataset", "seed"])[
        "final_objective"
    ].transform("min")
    lambda_df = pd.concat(lambda_frames, ignore_index=True)
    traces = pd.concat(trace_frames, ignore_index=True)

    results.to_csv(out_dir / "results_summary.csv", index=False)
    lambda_df.to_csv(out_dir / "lambda_selection.csv", index=False)
    traces.to_csv(out_dir / "traces.csv", index=False)
    if rho_frames:
        pd.concat(rho_frames, ignore_index=True).to_csv(out_dir / "admm_rho_sensitivity.csv", index=False)
    if feature_frames:
        pd.concat(feature_frames, ignore_index=True).to_csv(out_dir / "selected_features_real.csv", index=False)
    plot_summary(results, fig_dir)
    write_report(results, lambda_df, out_dir / "experiment_report.md")
    print(f"Done. Results written to {out_dir.resolve()}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LASSO sparse regression algorithm comparison.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for tables and figures.")
    parser.add_argument("--data-dir", default="data/uci", help="Directory for cached UCI raw zip files.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of synthetic random seeds.")
    parser.add_argument("--max-iter", type=int, default=800, help="Maximum iteration budget for iterative solvers.")
    parser.add_argument("--tol", type=float, default=1e-6, help="Stopping tolerance.")
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
