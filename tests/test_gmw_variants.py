import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import csv
from contextlib import contextmanager
from pathlib import Path

from QP_template.QP_base import BaseQP
from solvers.RiccatiQpSolver import QpSolver
import solvers.Regularization as Regularization
from utils.modified_Cholesky import (
    modified_cholesky_GMW,
    modified_cholesky_GMW_no_pivot,
    modified_cholesky_GMW_no_bound,
    modified_cholesky_GMW_no_bound_no_pivot,
)

from utils.plot_stuff import plot_charts_pos, plot_decomp_flop_worstcase

# GMW-based regularization to run each variant under ('PM_GMW', 'M_GMW' or 'H_GMW').
BASE_METHODS = ["PM_GMW"]

GMW_VARIANTS = {
    "": modified_cholesky_GMW,
    "_no_pivot": modified_cholesky_GMW_no_pivot,
    "_no_bound": modified_cholesky_GMW_no_bound,
    "_no_bound_no_pivot": modified_cholesky_GMW_no_bound_no_pivot,
}

CSV_COLUMNS = [
    "QP_name",
    "Regularization",
    "Iteration",
    "Cost",
    "Decomp_Flop",
    "Status",
]


@contextmanager
def use_gmw_variant(factorization):
    """Swap the GMW factorization that solvers.Regularization calls, restore it afterwards."""
    original = Regularization.modified_cholesky_GMW
    Regularization.modified_cholesky_GMW = factorization
    try:
        yield
    finally:
        Regularization.modified_cholesky_GMW = original


def iter_qp_json_paths(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"QP folder not found: {root}")
    return sorted(root.glob("*.json"))


def write_csv_row(output_path: Path, row: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output_path.exists()
    with output_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def run_benchmark(qp_json_paths: list[Path], output_path: Path) -> None:
    if not qp_json_paths:
        print("No QP json files found; nothing to benchmark.")
        return

    if output_path.exists():
        output_path.unlink()
        print(f"Deleted existing {output_path} to start fresh.")

    for qp_path in qp_json_paths:
        print(f"QP loaded from {qp_path}")
        for base in BASE_METHODS:
            for suffix, factorization in GMW_VARIANTS.items():
                label = base + suffix
                print("-" * 50)
                print(f"Method: {label}")

                qp = BaseQP()
                qp.populate_from_json(str(qp_path))
                qp_solver = QpSolver(qp, reg=base, type='Riccati', mehrotra=False, globalization=True)

                cost = None
                iter = None
                decomp_flop = 'N/A'
                with use_gmw_variant(factorization):
                    try:
                        qp_solver.solve(max_iter=120)
                        cost = qp_solver.get_cost()
                        iter = qp_solver.get_stats("iter")
                        decomp_flop = qp_solver.stat_dict.get('decomp_flop', 'N/A')
                    except Exception as exc:
                        print(f"Method {label} failed on {qp_path.name}: {exc}")
                if cost is not None:
                    print(f"Optimal cost: {cost}")
                write_csv_row(
                    output_path,
                    {
                        "QP_name": qp_path.stem,
                        "Regularization": label,
                        "Iteration": iter,
                        "Cost": cost,
                        "Decomp_Flop": decomp_flop,
                        "Status": qp_solver.status,
                    },
                )


def main() -> None:
    qp_root = Path(__file__).resolve().parent.parent / "cases" / "Tracking_inde_QP_json"
    qp_json_paths = iter_qp_json_paths(qp_root)
    output_path = Path(__file__).resolve().parent / "temp_results" / "qp_results_riccati.csv"
    run_benchmark(qp_json_paths, output_path)
    plot_charts_pos(str(output_path))
    plot_decomp_flop_worstcase(str(output_path))


if __name__ == "__main__":
    main()
