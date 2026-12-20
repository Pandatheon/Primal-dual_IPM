import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from acados_template import AcadosOcpQp, AcadosOcpQpSolver, AcadosOcpQpOptions
from solvers.SqpQpSolver import SqpQpSolver
from pathlib import Path

def iter_qp_json_paths(root: Path) -> list[Path]:
    if not root.exists():
        raise FileNotFoundError(f"QP folder not found: {root}")
    return sorted(root.glob("*.json"))

def main():
    qp = AcadosOcpQp.from_json(json_file_path=json_path)
    Sqp_solver = SqpQpSolver(qp, nlp_max_iter=200, mode='convex')
    status = Sqp_solver.solve()
    if status != 0:
        print(f"ocp_solver returned status {status}.")
    Sqp_solver.print_statistics()
    cost = Sqp_solver.get_cost()
    print(f"Optimal cost: {cost}")

def make_qp_opts() -> AcadosOcpQpOptions:
    opts = AcadosOcpQpOptions()
    opts.mu0 = 1e1
    opts.hpipm_mode = 'CUSTOMIZED'
    opts.ric_alg = 0
    opts.cond_ric_alg = 0
    opts.tol_stat = 1e-6
    opts.tol_eq = 1e-8
    opts.tol_ineq = 1e-8
    opts.tol_comp = 1e-6
    opts.iter_max = 100
    return opts

def main_loop(qp_json_paths: list[Path]):
    for qp_path in qp_json_paths:
        qp_name = os.path.basename(qp_path)
        print(f"Runing QP {qp_name} with SqpQpSolver:")

        # fresh options per QP, AcadosOcpQpSolver sets opts.cond_N = N in place
        opts = make_qp_opts()

        # SQPQP solver
        qp = AcadosOcpQp.from_json(json_file_path=qp_path)
        Sqp_solver = SqpQpSolver(qp, nlp_max_iter=10, mode='convex', qp_opts=opts)
        status = Sqp_solver.solve()
        print(f"ocp_solver returned status {status}.")
        Sqp_solver.print_statistics()
        cost = Sqp_solver.get_cost()
        print(f"Optimal cost: {cost}")
        Sqp_solver = None

        # HPIPM solver
        qp_acados = AcadosOcpQp.from_json(json_file_path=str(qp_path))
        qp_solver_acados = AcadosOcpQpSolver(qp_acados, opts)
        stats = qp_solver_acados.solve()
        iter_hpipm = qp_solver_acados.get_stats("iter")

        print(f"HPIPM solved in {iter_hpipm} iterations with status {stats}")
        print(f"HPIPM optimal cost: {qp_solver_acados.get_cost()}")

if __name__ == "__main__":
    json_path = '/home/jingtao/inde_pipeline/INDE_QPs/dubins_car_parallel_parking/dubins_car_parallel_parking_FU_INDE_RE_INDE_status_0_iter_43.json'
    main()

    # qp_root = Path('/home/jingtao/Mehrotra_IPM/tests/QP_json/Pos_QP_json')
    # qp_json_paths = iter_qp_json_paths(qp_root)
    # main_loop(qp_json_paths)