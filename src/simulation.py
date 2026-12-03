"""Monte Carlo validation: bias, RMSE, and 95% CI coverage against a known true ATT."""

import argparse
import sys
from pathlib import Path
from typing import Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.causal_engine import run_full_study
from src.data_generator import PROJECT_ROOT, TRUE_ATT_BENCHMARK, generate_lalonde_dataset
from src.guardrails import validate_safe_path
from src.schemas import EstimatorResult, SimulationMethodStats, SimulationSummary, StudyConfig

SIMULATION_PATH = PROJECT_ROOT / "reports" / "simulation.json"


def run_monte_carlo(
    n_reps: int = 30,
    n_samples: int = 2675,
    n_bootstrap: int = 100,
    base_seed: int = 1000,
    true_att: float = TRUE_ATT_BENCHMARK,
) -> SimulationSummary:
    """Re-run every estimator on fresh datasets and compare against the true effect."""
    records: Dict[str, List[EstimatorResult]] = {}
    completed = 0
    for i in range(n_reps):
        seed = base_seed + i
        try:
            df = generate_lalonde_dataset(n_samples=n_samples, seed=seed)
            cfg = StudyConfig(seed=seed, n_samples=n_samples, n_bootstrap=n_bootstrap)
            results, _, _ = run_full_study(df, config=cfg, true_att_benchmark=true_att)
        except ValueError:
            continue
        completed += 1
        for est in results.estimators:
            records.setdefault(est.method, []).append(est)

    if completed == 0:
        raise ValueError("All Monte Carlo replications failed.")

    stats = []
    for method, ests in records.items():
        arr = np.array([e.estimate for e in ests], dtype=float)
        covered = np.array([e.ci_low <= true_att <= e.ci_high for e in ests], dtype=float)
        stats.append(
            SimulationMethodStats(
                method=method,
                mean_estimate=float(arr.mean()),
                bias=float(arr.mean() - true_att),
                rmse=float(np.sqrt(np.mean((arr - true_att) ** 2))),
                coverage=float(covered.mean()),
                n_runs=len(ests),
            )
        )
    return SimulationSummary(
        n_reps_requested=n_reps,
        n_reps_completed=completed,
        n_samples=n_samples,
        n_bootstrap=n_bootstrap,
        true_att=true_att,
        methods=stats,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Monte Carlo validation of causal estimators.")
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--n-samples", type=int, default=2675)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=1000)
    args = parser.parse_args()

    summary = run_monte_carlo(
        n_reps=args.reps,
        n_samples=args.n_samples,
        n_bootstrap=args.bootstrap,
        base_seed=args.base_seed,
    )
    out_path = validate_safe_path(SIMULATION_PATH, PROJECT_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    print(f"Completed {summary.n_reps_completed}/{summary.n_reps_requested} replications (true ATT ${summary.true_att:,.0f})")
    for m in summary.methods:
        print(f"{m.method}: bias ${m.bias:,.0f} | RMSE ${m.rmse:,.0f} | coverage {m.coverage:.0%}")


if __name__ == "__main__":
    main()
