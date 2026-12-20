import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import numpy as np
from pathlib import Path

from QP_template.QP_base import BaseQP
from solvers.RiccatiQpSolver import QpSolver
from solvers.Regularization_config import no_reg

from acados_template import AcadosOcpQp, AcadosOcpQpSolver, AcadosOcpQpOptions

SUCC = 0
FAIL = 0
MISMATCH = 0

def iter_qp_json_paths(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"QP folder not found: {root}")
    return sorted(root.glob("*.json"))


def run_benchmark(qp_path: list[Path], max_iter=30) -> None:
    global SUCC, FAIL, MISMATCH

    opts = AcadosOcpQpOptions()
    opts.hpipm_mode = 'SPEED'
    opts.mu0 = 1e1
    opts.ric_alg = 0
    opts.tol_stat = 1e-6
    opts.tol_eq = 1e-8
    opts.tol_ineq = 1e-8
    opts.tol_comp = 1e-6
    opts.lam0_min = 1e-12
    opts.t0_min = 1e-12
    opts.lam_min = 1e-12
    opts.t_min = 1e-12
    opts.alpha_min = 0.0
    opts.iter_max = 120

    qp = BaseQP()
    qp.populate_from_json(str(qp_path))
    print("-" * 50)
    print(
        f"QP loaded from {qp_path}"
    )

    print(f"Prototye Riccati:")
    qp_solver = QpSolver(qp, type='Riccati', reg='NO_REGULARIZE', mehrotra=True, globalization=False)
    qp_solver.solve(max_iter=max_iter)
    iter_riccati = qp_solver.stat_dict['iter_count']

    qp_acados = AcadosOcpQp.from_json(json_file_path=str(qp_path))
    qp_solver_acados = AcadosOcpQpSolver(qp_acados, opts)
    stats = qp_solver_acados.solve()
    iter_hpipm = qp_solver_acados.get_stats("iter")
    print(f"HPIPM solved in {iter_hpipm} iterations with status {stats}")
    diff_iter_riccati = abs(iter_riccati - iter_hpipm)
    print(f"QP {qp_path.name} passed, diff: {diff_iter_riccati} for Riccati")
    if diff_iter_riccati > 0:
        print(f"\033[91mQP {qp_path.name} failed, diff: {diff_iter_riccati} for Riccati\033[0m")
        MISMATCH += 1
    if stats != 0:
        FAIL += 1
    else:
        SUCC += 1

def main() -> None:
    qp_root = Path('/home/jingtao/Mehrotra_IPM/tests/QP_json/Pos_QP_json')
    # qp_root = Path('/home/jingtao/Mehrotra_IPM/tests/QP_json/temp')
    # qp_root = Path('/home/jingtao/Mehrotra_IPM/cases/Tracking_inde_QP_json')
    qp_json_paths = iter_qp_json_paths(qp_root)
    max_iter = 120
    for qp_path in qp_json_paths:
        run_benchmark(qp_path, max_iter)
    print(f"Total QPs: {len(qp_json_paths)}, HPIPM Success: {SUCC}, HPIPM Fail: {FAIL}, Iter mismatch : {MISMATCH}")

if __name__ == "__main__":
    main()