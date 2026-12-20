"""
Deterministic larger synthetic benchmark datasets for controlled Phase 9C validation.

Explicitly tagged as synthetic experimental data (`phase9c_controlled_synthetic`)
with known linear vs. non-linear ground-truth relationships. Must never be treated
as real-world clinical, financial, or operational evidence.
"""

from __future__ import annotations

import math
import random


def generate_synthetic_linear_classification_csv(
    *, n_rows: int = 400, seed: int = 42
) -> str:
    """Linear additive log-odds boundary across numeric + categorical features."""
    rng = random.Random(seed)
    lines = ["x1,x2,x3,x4,segment,target_flag"]
    seg_bias = {"Tier_A": -0.7, "Tier_B": 0.1, "Tier_C": 0.9}
    for _ in range(n_rows):
        x1 = rng.gauss(0.0, 1.0)
        x2 = rng.gauss(0.0, 1.0)
        x3 = rng.gauss(0.0, 1.0)
        x4 = rng.gauss(0.0, 1.0)
        seg = rng.choice(["Tier_A", "Tier_B", "Tier_C"])
        logit = 1.9 * x1 - 1.4 * x2 + 0.85 * x3 + seg_bias[seg] + rng.gauss(0.0, 0.35)
        label = "high_risk" if logit > 0.15 else "low_risk"
        lines.append(f"{x1:.4f},{x2:.4f},{x3:.4f},{x4:.4f},{seg},{label}")
    return "\n".join(lines)


def generate_synthetic_nonlinear_classification_csv(
    *, n_rows: int = 400, seed: int = 42
) -> str:
    """XOR / radial quadratic + regime interaction boundary challenging for linear hyperplanes."""
    rng = random.Random(seed)
    lines = ["x1,x2,x3,x4,channel,target_flag"]
    for _ in range(n_rows):
        x1 = rng.uniform(-2.0, 2.0)
        x2 = rng.uniform(-2.0, 2.0)
        x3 = rng.gauss(0.0, 1.0)
        x4 = rng.gauss(0.0, 1.0)
        channel = rng.choice(["direct", "partner", "branch"])
        xor_signal = x1 * x2
        radial_signal = (x1 ** 2 + x2 ** 2) - 2.1
        regime_boost = 1.4 if (channel == "direct" and x3 > 0.25) else -0.35
        score = 1.5 * xor_signal + 0.9 * radial_signal + regime_boost + rng.gauss(0.0, 0.25)
        label = "high_risk" if score > 0.2 else "low_risk"
        lines.append(f"{x1:.4f},{x2:.4f},{x3:.4f},{x4:.4f},{channel},{label}")
    return "\n".join(lines)


def generate_synthetic_linear_regression_csv(
    *, n_rows: int = 400, seed: int = 42
) -> str:
    """Pure linear hyperplane target with Gaussian noise."""
    rng = random.Random(seed)
    lines = ["f1,f2,f3,f4,region,target_value"]
    region_offset = {"North": 1.2, "South": -0.8, "West": 0.4}
    for _ in range(n_rows):
        f1 = rng.uniform(-3.0, 3.0)
        f2 = rng.uniform(-3.0, 3.0)
        f3 = rng.gauss(0.0, 1.0)
        f4 = rng.gauss(0.0, 1.0)
        reg = rng.choice(["North", "South", "West"])
        y = 3.2 * f1 - 2.1 * f2 + 1.4 * f3 + region_offset[reg] + rng.gauss(0.0, 0.4)
        lines.append(f"{f1:.4f},{f2:.4f},{f3:.4f},{f4:.4f},{reg},{y:.4f}")
    return "\n".join(lines)


def generate_synthetic_nonlinear_regression_csv(
    *, n_rows: int = 400, seed: int = 42
) -> str:
    """Smooth trigonometric, quadratic, and piecewise regime interaction target."""
    rng = random.Random(seed)
    lines = ["f1,f2,f3,f4,sector_mode,target_value"]
    for _ in range(n_rows):
        f1 = rng.uniform(-3.0, 3.0)
        f2 = rng.uniform(-2.5, 2.5)
        f3 = rng.uniform(-2.0, 2.0)
        f4 = rng.gauss(0.0, 1.0)
        mode = rng.choice(["peak", "normal", "surge"])
        regime_term = (3.5 * abs(f3)) if mode in {"peak", "surge"} else (-2.0 * abs(f3))
        y = 4.5 * math.sin(1.4 * f1) + 1.8 * (f2 ** 2) + regime_term + rng.gauss(0.0, 0.35)
        lines.append(f"{f1:.4f},{f2:.4f},{f3:.4f},{f4:.4f},{mode},{y:.4f}")
    return "\n".join(lines)


def list_controlled_synthetic_benchmarks() -> list[dict[str, object]]:
    """Return metadata + CSV generators for all 4 Phase 9C larger synthetic datasets."""
    return [
        {
            "id": "synthetic_linear_classification_400",
            "name": "Controlled Synthetic Linear Classification (N=400)",
            "pattern": "linear",
            "task_type": "classification",
            "target_column": "target_flag",
            "origin": "phase9c_controlled_synthetic",
            "is_synthetic": True,
            "csv_text": generate_synthetic_linear_classification_csv(n_rows=400, seed=42),
        },
        {
            "id": "synthetic_nonlinear_classification_400",
            "name": "Controlled Synthetic Non-Linear Interaction Classification (N=400)",
            "pattern": "non_linear",
            "task_type": "classification",
            "target_column": "target_flag",
            "origin": "phase9c_controlled_synthetic",
            "is_synthetic": True,
            "csv_text": generate_synthetic_nonlinear_classification_csv(n_rows=400, seed=42),
        },
        {
            "id": "synthetic_linear_regression_400",
            "name": "Controlled Synthetic Linear Regression (N=400)",
            "pattern": "linear",
            "task_type": "regression",
            "target_column": "target_value",
            "origin": "phase9c_controlled_synthetic",
            "is_synthetic": True,
            "csv_text": generate_synthetic_linear_regression_csv(n_rows=400, seed=42),
        },
        {
            "id": "synthetic_nonlinear_regression_400",
            "name": "Controlled Synthetic Non-Linear Surface Regression (N=400)",
            "pattern": "non_linear",
            "task_type": "regression",
            "target_column": "target_value",
            "origin": "phase9c_controlled_synthetic",
            "is_synthetic": True,
            "csv_text": generate_synthetic_nonlinear_regression_csv(n_rows=400, seed=42),
        },
    ]
