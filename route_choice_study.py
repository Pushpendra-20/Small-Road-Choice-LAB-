"""Small-Road Choice Lab: standalone analysis of saved synthetic-run outputs.

This script is separate from the lecture notebooks. It reads the project's
exported CSV/JSON summaries and re-computes two diagnostics:

1. the fitted logit's prediction when route travel times are equal;
2. grouped five-fold prediction error for two route-distance features.

It also provides formula helpers for future braking-exposure and Zone 30
compliance scenarios. Those helpers do not change event counts or estimate
real-world compliance.

Expected folders when this file is in ``analysis/``:

    project_root/
      analysis/route_choice_study.py
      research_results/logit_alternatives.csv
      research_results/trip_observations.csv
      research_results/baseline_logit_results.json
      research_results/structural_alpha_results97.json

Run from the project root with: python analysis/route_choice_study.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def find_project_root() -> Path:
    """Find the folder containing the exported ``research_results`` files."""
    here = Path(__file__).resolve()
    candidates = [here.parent, *here.parents]
    for folder in candidates:
        if (folder / "research_results" / "logit_alternatives.csv").is_file():
            return folder
    raise FileNotFoundError(
        "Could not find research_results/logit_alternatives.csv. "
        "Put this script in the project's analysis folder and keep the saved "
        "research_results folder beside it."
    )


def fit_logistic_model(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Fit a binary logistic model by minimizing its negative log-likelihood."""
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=float)

    def negative_log_likelihood(weights: np.ndarray) -> float:
        scores = features @ weights
        # logaddexp is a numerically stable form of log(1 + exp(score)).
        return float(np.sum(np.logaddexp(0.0, scores) - labels * scores))

    solution = minimize(
        negative_log_likelihood,
        x0=np.zeros(features.shape[1], dtype=float),
        method="L-BFGS-B",
    )
    if not solution.success:
        raise RuntimeError(f"Logistic model did not converge: {solution.message}")
    return solution.x


def grouped_folds(
    alternatives: pd.DataFrame,
    trips: pd.DataFrame,
    fold_count: int = 5,
    seed: int = 2026,
) -> np.ndarray:
    """Assign all trips from a vehicle-day to the same validation fold."""
    row_number = alternatives["idx"].to_numpy(dtype=int)
    if row_number.min() < 0 or row_number.max() >= len(trips):
        raise ValueError("Alternative row IDs do not match the exported trip table.")

    selected_trips = trips.iloc[row_number]
    group_keys = list(
        zip(
            selected_trips["Operation_date"].astype(str),
            selected_trips["Operation_ID1"].astype(str),
        )
    )
    unique_groups = list(dict.fromkeys(group_keys))
    if len(unique_groups) < fold_count:
        raise ValueError("There are fewer vehicle-day groups than requested folds.")

    randomizer = np.random.default_rng(seed)
    randomizer.shuffle(unique_groups)
    fold_for_group = {
        group: position % fold_count
        for position, group in enumerate(unique_groups)
    }
    return np.array([fold_for_group[group] for group in group_keys], dtype=int)


def cross_validated_log_loss(
    features: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
) -> float:
    """Return average held-out log-loss across the supplied folds."""
    total_loss = 0.0
    total_rows = 0
    for fold in np.unique(folds):
        train = folds != fold
        test = ~train
        weights = fit_logistic_model(features[train], labels[train])
        probabilities = np.clip(expit(features[test] @ weights), 1e-9, 1 - 1e-9)
        y_test = labels[test]
        total_loss += float(
            -np.sum(y_test * np.log(probabilities)
                    + (1 - y_test) * np.log(1 - probabilities))
        )
        total_rows += int(test.sum())
    return total_loss / total_rows


def braking_rate(event_count: int, exposure: float) -> float:
    """Compute events per exposure unit; the event count itself stays fixed."""
    if event_count < 0 or exposure <= 0:
        raise ValueError("Event count must be nonnegative and exposure must be positive.")
    return event_count / exposure


def expected_zone30_speed(free_flow_kmh: float, compliance_probability: float) -> float:
    """Expected speed for a simple comply / do-not-comply scenario.

    This is a scenario calculator. The compliance probability must be supplied
    by the user; this function does not estimate it from the current dataset.
    """
    if free_flow_kmh < 0:
        raise ValueError("Free-flow speed cannot be negative.")
    if not 0 <= compliance_probability <= 1:
        raise ValueError("Compliance probability must be between 0 and 1.")

    compliant_speed = min(free_flow_kmh, 30.0)
    noncompliant_speed = free_flow_kmh
    return (
        compliance_probability * compliant_speed
        + (1 - compliance_probability) * noncompliant_speed
    )


def main() -> None:
    project_root = find_project_root()
    results = project_root / "research_results"

    alternatives = pd.read_csv(results / "logit_alternatives.csv")
    trips = pd.read_csv(results / "trip_observations.csv")
    baseline = json.loads((results / "baseline_logit_results.json").read_text(encoding="utf-8"))
    structural_path = results / "structural_alpha_results97.json"

    required_alternative_columns = {
        "idx", "y", "dt_min", "ln_rat_km", "ln_art_km"
    }
    missing = required_alternative_columns - set(alternatives.columns)
    if missing:
        raise ValueError(f"logit_alternatives.csv is missing columns: {sorted(missing)}")

    intercept, _beta_time, beta_shortcut_distance = baseline["beta"]
    shortcut_distance = alternatives["ln_rat_km"].to_numpy(dtype=float)
    probability_at_equal_time = expit(intercept + beta_shortcut_distance * shortcut_distance)

    labels = alternatives["y"].to_numpy(dtype=int)
    time_difference = alternatives["dt_min"].to_numpy(dtype=float)
    main_road_distance = alternatives["ln_art_km"].to_numpy(dtype=float)
    route_distance_difference = shortcut_distance - main_road_distance

    old_features = np.column_stack(
        [np.ones(len(alternatives)), time_difference, shortcut_distance]
    )
    new_features = np.column_stack(
        [np.ones(len(alternatives)), time_difference, route_distance_difference]
    )
    folds = grouped_folds(alternatives, trips)
    selected_trip_rows = trips.iloc[alternatives["idx"].to_numpy(dtype=int)]
    vehicle_day_count = selected_trip_rows[["Operation_date", "Operation_ID1"]].drop_duplicates().shape[0]
    old_loss = cross_validated_log_loss(old_features, labels, folds)
    new_loss = cross_validated_log_loss(new_features, labels, folds)

    print("SMALL-ROAD CHOICE LAB — EARLY SYNTHETIC-DATA CHECKS")
    print(f"Trips used: {len(alternatives)}")
    print(f"Vehicle-day groups: {vehicle_day_count}; validation folds: {len(np.unique(folds))}")
    print("\nEqual-time question")
    print(f"Observed time-difference range: {time_difference.min():.3f} to {time_difference.max():.3f} min")
    print(f"Trips with equal or slower shortcut: {(time_difference >= 0).mean():.1%}")
    print(f"Mean model-predicted shortcut chance at equal time: {probability_at_equal_time.mean():.3f}")
    print("This is a model prediction beyond the observed range, not an observed driver share.")

    print("\nGrouped five-fold route-feature comparison (lower log-loss is better)")
    print(f"Shortcut distance only: {old_loss:.4f}")
    print(f"Difference between shortcut and main-road distance: {new_loss:.4f}")
    print("Treat this as one validation run; repeat with several seeds before making a claim.")

    if structural_path.is_file():
        structural = json.loads(structural_path.read_text(encoding="utf-8"))
        print("\nSaved structural-estimator summary")
        print(f"Estimated lambda: {structural['lambda_hat']:.4f}")
        print(f"Known simulator lambda: {structural['true_lambda']:.4f}")
        print(f"Relative difference: {abs(structural['lambda_hat'] / structural['true_lambda'] - 1):.1%}")
    else:
        print("\nStructural summary not found; skipped that report.")

    # Example helper calculations, not fitted to driver observations:
    print("\nFuture-work helpers are available: braking_rate() and expected_zone30_speed().")
    print("They require an explicitly justified exposure or compliance scenario.")


if __name__ == "__main__":
    main()
