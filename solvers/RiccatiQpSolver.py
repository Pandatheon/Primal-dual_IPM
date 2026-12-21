from QP_template.QP_base import BaseQP
from QP_template.iterate_base import iterate_sol, iterate_rhs
from solvers.Regularization_config import Regularizations_config, Iteration_based_reg, Block_Hessian_reg
from solvers.Riccati_IPM import Riccati_IPM
from solvers.Riccati_IPM_reg import Riccati_IPM as Riccati_IPM_reg
from solvers.Condensed_IPM import Condensed_IPM
import numpy as np
import copy

class QpSolver:
    """
    Prototype solver for QPs using primal-dual interior point method with Riccati recursion.
    """
    def __init__(self, qp:BaseQP, reg:str='NO_REGULARIZE', type:str='Riccati', 
                 mehrotra_mode:int=2, globalization:bool=False,
                 t0_init_mode:int=2, mu0_init:float=10.0):
        self.qp = qp
        self.status = -1
        self.centering_param = 1.0
        self.max_iter = 400
        self.delta_aff_dict = None
        self.delta_dict = None
        self.mehrotra_mode = mehrotra_mode
        self.globalization = globalization
        self.lam_min = 1e-12
        self.s_min = 1e-12
        self.alpha_min = 0.0
        self.tau_min = 1e-12
        self.t0_init_mode = t0_init_mode
        self.res_max = {
            'res_stat' : 1e-6,
            'res_eq' : 1e-8,
            'res_ineq' : 1e-8,
            'res_comp' : 1e-6,
        }
        # statistics for analysis
        self.stat_dict = {
            'res_stat_list' : [],
            'res_eq_list' : [],
            'res_ineq_list' : [],
            'res_comp_list' : [],
            'alpha_pri_list' : [],
            'alpha_dual_list' : [],
            'alpha_list' : [],
            'duality_measure_list' : [],
            'obj' : [],
            'ls' : ['--'],
            'iter_count' : 0,
            'decomp_flop' : 0,
        }
        # sol and rhs initialization
        self.solution = iterate_sol(
            x =[],
            u = [],
            pi = [],
            lam = [],
            s = [],
        )
        self.rhs = iterate_rhs(
            # lazy intialization, will be updated in the first call of _compute_rhs
            rg = [],
            rb = [],
            rd = [],
            rm = [],
            # tunable parameter, will be updated in each predictor step
            duality_measure = mu0_init,
        )
        self.backup_rm = None
        self.alpha_prim = 0.0
        self.alpha_dual = 0.0
        self.alpha = 0.0

        self.ineq_num = sum(d_k.size for d_k in self.qp.d)

        if type == 'Riccati':
            if reg in Iteration_based_reg + Block_Hessian_reg:
                self.solver = Riccati_IPM_reg(qp,
                                            Regularizations_config(method=reg, delta=1e-4),
                                            ineq_num=self.ineq_num,
                                            stat_dict=self.stat_dict)
            else:
                self.solver = Riccati_IPM(qp,
                                        Regularizations_config(method=reg, delta=1e-4),
                                        ineq_num=self.ineq_num,
                                        stat_dict=self.stat_dict)
        elif type == 'Condensed':
            self.solver = Condensed_IPM(qp,
                                    Regularizations_config(method=reg, delta=1e-4),
                                    ineq_num=self.ineq_num)
        else:
            raise ValueError(f"Invalid solver type {type}. Valid types are 'Riccati' and 'Condensed'.")


    def _initilize_solution(self, x0:np.ndarray):
        self.solution.x = [np.zeros(self.qp.nx[k]) for k in range(self.qp.N+1)]
        self.solution.u = [np.zeros(self.qp.nu) for _ in range(self.qp.N)]
        self.solution.pi = [np.zeros((self.qp.nx[k],)) for k in range(self.qp.N+1)]
        if self.t0_init_mode == 2:
            self._initialize_lam_and_s_heuristics()
        else:
            self._initialize_lam_and_s()

    def _initialize_lam_and_s(self):
        mu0 = self.rhs.duality_measure
        sqrt_mu0 = np.sqrt(mu0)
        sqrtsqrt_mu0 = np.sqrt(sqrt_mu0)

        if self.t0_init_mode == 3:  # ratio: sqrt(mu0)
            lam_init = sqrtsqrt_mu0**3
            s_init = sqrtsqrt_mu0
        elif self.t0_init_mode == 1:  # ratio: mu0
            lam_init = mu0
            s_init = 1.0
        elif self.t0_init_mode == 0:  # ratio: 1
            lam_init = sqrt_mu0
            s_init = sqrt_mu0

        # per-stage sizes: qp.d[k] holds stage k's (row-masked) inequalities
        self.solution.lam = [lam_init * np.ones(d_k.size) for d_k in self.qp.d]
        self.solution.s = [s_init * np.ones(d_k.size) for d_k in self.qp.d]


    def _initialize_lam_and_s_heuristics(self):
        self.solution.s = []
        self.solution.lam = []
        thr = 1e-1
        mu0 = self.rhs.duality_measure
        for k in range(self.qp.N + 1):
            if k == 0:
                nb, nh = self.qp.nb_0, self.qp.nh_0
            elif k == self.qp.N:
                nb, nh = self.qp.nb_e, self.qp.nh_e
            else:
                nb, nh = self.qp.nb, self.qp.nh
            end_lb = nb + nh

            # the full layout [lbu, lbx, lg, ubu, ubx, ug], the dropped rows are removed at the end
            Jbx_k, Jbu_k = self.qp.Jbx[k], self.qp.Jbu[k]
            d_k = self.qp.d_all[k]
            C_k = self.qp.C_all[k][end_lb + nb:]
            D_k = self.qp.D_all[k][end_lb + nb:]
            idxbu = np.nonzero(Jbu_k)[1] if Jbu_k.shape[0] > 0 else np.empty(0, dtype=int)
            idxbx = np.nonzero(Jbx_k)[1] if Jbx_k.shape[0] > 0 else np.empty(0, dtype=int)
            nbu = idxbu.size

            v = np.concatenate((
                self.solution.u[k][idxbu] if nbu > 0 else np.empty(0),
                self.solution.x[k][idxbx] if idxbx.size > 0 else np.empty(0),
            ))
            lb = -d_k[:nb]
            ub = d_k[end_lb:end_lb + nb]

            t_lb = v - lb
            t_ub = ub - v
            small_lb = t_lb < thr
            small_ub = t_ub < thr
            both    = small_lb &  small_ub
            only_lb = small_lb & ~small_ub
            only_ub = small_ub & ~small_lb

            v[both]    = 0.5 * (lb[both] + ub[both]); t_lb[both] = thr; t_ub[both] = thr
            v[only_lb] = lb[only_lb] + thr;           t_lb[only_lb] = thr
            v[only_ub] = ub[only_ub] - thr;           t_ub[only_ub] = thr

            s_lb_box, s_ub_box = t_lb, t_ub
            if nbu > 0:
                self.solution.u[k][idxbu] = v[:nbu]
            if idxbx.size > 0:
                self.solution.x[k][idxbx] = v[nbu:]

            if k < self.qp.N:
                y = C_k @ self.solution.x[k] + D_k @ self.solution.u[k]
            else:
                y = C_k @ self.solution.x[k]
            s_lb_gen = np.maximum(y + d_k[nb:end_lb], thr)
            s_ub_gen = np.maximum(d_k[end_lb + nb:end_lb + nb + nh] - y, thr)

            s_k = np.concatenate((s_lb_box, s_lb_gen, s_ub_box, s_ub_gen))[self.qp.row_mask[k]]
            self.solution.s.append(s_k)
            self.solution.lam.append(mu0 / s_k)


    def compute_rhs(self, prev_sol:iterate_sol)-> np.ndarray:
        nu = self.qp.nu

        res_stat = []
        res_eq = []
        res_ineq = []
        res_comp = []
        duality_measure = 0.0

        for k in range(self.qp.N+1):
            x, u, pi, lam, s = prev_sol
            nx = self.qp.nx[k]
            if k < self.qp.N:
                Q_k = self.qp.Q[k]
                R_k = self.qp.R[k]
                S_k = self.qp.S[k]
                A_k = self.qp.A[k]
                B_k = self.qp.B[k]
                b_k = self.qp.b[k]
                C_k = self.qp.C[k]
                D_k = self.qp.D[k]
                d_k = self.qp.d[k]
                q_k = self.qp.q[k]
                r_k = self.qp.r[k]

                # stationarity residual
                temp_res_stat = np.zeros(nx + nu)
                temp_res_stat[:nx] = Q_k @ x[k] + S_k.T @ u[k] + q_k + A_k.T @ pi[k+1] + C_k.T @ lam[k] - pi[k]
                temp_res_stat[nx:] = R_k @ u[k] + S_k @ x[k] + r_k + B_k.T @ pi[k+1] + D_k.T @ lam[k]
                res_stat.append(temp_res_stat)

                #equality residual
                res_eq.append(A_k @ x[k] + B_k @ u[k] - x[k+1] + b_k)

                #inequality residual
                res_ineq.append((C_k @ x[k] + D_k @ u[k] + s[k]) - d_k)

                #complementarity residual
                temp_res_comp = (np.diag(lam[k]) @ s[k]).flatten()
                duality_measure += (lam[k] @ s[k])
                res_comp.append(temp_res_comp)
            else:
                Q_e = self.qp.Q_e
                q_e = self.qp.q_e
                C_k = self.qp.C[k]
                d_k = self.qp.d[k]

                # stationarity residual
                temp_res_stat = np.zeros(nx)
                temp_res_stat = Q_e @ x[k] + q_e + C_k.T @ lam[k] - pi[k]
                res_stat.append(temp_res_stat)

                #inequality residual
                res_ineq.append((C_k @ x[k] + s[k]) - d_k)

                #complementarity residual
                temp_res_comp = (np.diag(lam[k]) @ s[k]).flatten()
                duality_measure += (lam[k] @ s[k])
                res_comp.append(temp_res_comp)

        self.rhs.rg = res_stat
        self.rhs.rb = res_eq
        self.rhs.rd = res_ineq
        self.rhs.rm = res_comp

        # print("rg:")
        # for k in range(self.qp.N+1):
        #     print(f"== Stage {k} ==")
        #     row_str = "  ".join(f"{x:>13.5e}" for x in self.rhs.rg[k])
        #     print(row_str)
        #     print()
        # exit()

        # print("b:")
        # for k in range(self.qp.N):
        #     print(f"== Stage {k} ==")
        #     row_str = "  ".join(f"{x:>13.5e}" for x in self.qp.b[k])
        #     print(row_str)
        #     print()

        # print("rq")
        # for k in range(self.qp.N+1):
        #     rq_k = np.concatenate((self.qp.r[k] if k < self.qp.N else np.empty(0), self.qp.q[k] if k < self.qp.N else self.qp.q_e))
        #     row_str = "  ".join(f"{x:>13.5e}" for x in rq_k)
        #     print(row_str)
        #     print()
        # exit()

        # print("rb:")
        # for k in range(self.qp.N):
        #     print(f"== Stage {k} ==")
        #     row_str = "  ".join(f"{x:>13.5e}" for x in self.rhs.rb[k])
        #     print(row_str)
        #     print()

        self.backup_rm = copy.deepcopy(self.rhs.rm)
        self.rhs.duality_measure = max(duality_measure / self.ineq_num, 1e-16)
        self.stat_dict['res_stat_list'].append(np.linalg.norm(np.concatenate(self.rhs.rg), ord=np.inf))
        self.stat_dict['res_eq_list'].append(np.linalg.norm(np.concatenate(self.rhs.rb), ord=np.inf))
        self.stat_dict['res_ineq_list'].append(np.linalg.norm(np.concatenate(self.rhs.rd), ord=np.inf))
        self.stat_dict['res_comp_list'].append(np.linalg.norm(np.concatenate(self.rhs.rm), ord=np.inf))
        self.stat_dict['duality_measure_list'].append(self.rhs.duality_measure)


    def update_rhs_comp(self, step_type:str='centering'):
        # as HPIPM, the barrier target never goes below tau_min
        sigma_mu = max(self.centering_param * self.rhs.duality_measure, self.tau_min)
        if step_type == 'centering':
            for k in range(self.qp.N+1):
                self.rhs.rm[k] = self.backup_rm[k] - sigma_mu * np.ones(len(self.rhs.rm[k]))
        elif step_type == 'predictor-corrector':
            for k in range(self.qp.N+1):
                self.rhs.rm[k] = self.backup_rm[k] + (self.delta_aff_dict['delta_lam'][k] * self.delta_aff_dict['delta_s'][k]) - sigma_mu * np.ones(len(self.backup_rm[k]))
        elif step_type == 'predictor':
            for k in range(self.qp.N+1):
                self.rhs.rm[k] = self.backup_rm[k] - self.tau_min * np.ones(len(self.backup_rm[k]))


    def _recover_solution(self):
        k = 0
        nx  = self.qp.nx[1]
        nbu = self.qp.nbu_0
        nbx = self.qp.nbx_0
        nh  = self.qp.nh_0
        elim = self.qp.idxe_0
        free = self.qp.free_idx_0

        # back to the full layout [lbu, lbx, lg, ubu, ubx, ug]: zero multipliers and the actual slacks for the dropped rows
        for i in range(self.qp.N + 1):
            mask = self.qp.row_mask[i]
            lam_full = np.zeros(mask.size)
            lam_full[mask] = self.solution.lam[i]
            s_full = self.qp.d_all[i] - self.qp.C_all[i] @ self.solution.x[i]
            if i < self.qp.N:
                s_full = s_full - self.qp.D_all[i] @ self.solution.u[i]
            s_full[mask] = self.solution.s[i]
            self.solution.lam[i] = lam_full
            self.solution.s[i] = s_full

        x, u, pi, lam, s = self.solution
        lam_0 = self.solution.lam[0]

        x0_full = np.zeros(nx)
        x0_full[free] = x[k]
        x0_full[elim] = self.qp.x0
        self.solution.x[0] = x0_full

        res_e = (self.qp.Q0e @ x0_full + self.qp.S0e.T @ u[k]
                + self.qp.q0e + self.qp.A0e.T @ pi[k+1])
        lam_lbx = np.zeros(nx); lam_ubx = np.zeros(nx)
        lam_lbx[elim] = np.maximum( res_e, 1e-16)
        lam_ubx[elim] = np.maximum(-res_e, 1e-16)

        end_lower = nbu + nbx + nh
        lam_lbx[free] = lam_0[nbu:nbu+nbx]
        lam_ubx[free] = lam_0[end_lower+nbu:end_lower+nbu+nbx]

        self.solution.lam[0] = np.concatenate((
            lam_0[:nbu],
            lam_lbx,
            lam_0[nbu+nbx:nbu+nbx+nh],
            lam_0[end_lower:end_lower+nbu],
            lam_ubx,
            lam_0[end_lower+nbu+nbx:],
        ))
        # recover matrix by block concatenation
        Q_0 = np.zeros((nx, nx))
        Q_0[np.ix_(free, free)] = self.qp.Q[k]
        Q_0[np.ix_(elim, free)] = self.qp.Q0e[:, free]
        Q_0[np.ix_(free, elim)] = self.qp.Q0e[:, free].T
        Q_0[np.ix_(elim, elim)] = self.qp.Q0e[:, elim]
        self.qp.Q[k] = Q_0

        A_0 = np.zeros((nx, nx))
        A_0[:, free] = self.qp.A[k]
        A_0[:, elim] = self.qp.A0e
        self.qp.A[k] = A_0

        S_0 = np.zeros((self.qp.nu, nx))
        S_0[:, free] = self.qp.S[k]
        S_0[:, elim] = self.qp.S0e
        self.qp.S[k] = S_0

        q_0 = np.zeros(nx)
        q_0[free] = self.qp.q[k] - self.qp.Q0e[:, free].T @ self.qp.x0
        q_0[elim] = self.qp.q0e
        self.qp.q[k] = q_0

        self.qp.r[k] = self.qp.r[k] - self.qp.S0e @ self.qp.x0
        self.qp.b[k] = self.qp.b[k] - self.qp.A0e @ self.qp.x0
        
        self.qp.nx[k] = nx


    def solve(self, x0:np.ndarray=None, max_iter:int=100)-> iterate_sol:
        '''
        Solve the QP using primal-dual interior point method with Riccati recursion.
        '''

        self._initilize_solution(x0)
        self.max_iter = max_iter
        reg_seen = False

        prev_sol = copy.deepcopy(self.solution)

        # # print ux
        # print("Initial primal variables (u concatenated with x):")
        # for k in range(self.qp.N+1):
        #     ux = np.concatenate((self.solution.u[k] if k < self.qp.N else np.empty(0), self.solution.x[k]))
        #     # Format each float to 5 decimal places with a fixed width of 9 characters
        #     row_str = "  ".join(f"{x:>9.5f}" for x in ux)
        #     print(row_str)
        #     print()
        # exit()
        # print lam
        # print("Initial Lagrange multipliers:")
        # for k in range(self.qp.N+1):
        #     print(f"Stage {k}: lam = {self.solution.lam[k]}")
        # # print slack
        # print("Initial slack variables:")
        # for k in range(self.qp.N+1):
        #     print(f"Stage {k}: s = {self.solution.s[k]}")


        while True:

            self.stat_dict['alpha_pri_list'].append(self.alpha_prim)
            self.stat_dict['alpha_dual_list'].append(self.alpha_dual)
            self.stat_dict['alpha_list'].append(self.alpha)
            self.stat_dict['ls'].append('--')

            self.compute_rhs(prev_sol=prev_sol)
            # exit()

            if self._inf_check():
                self.status = 3
                self._quit()
                break

            if self._convergence_check():
                self.status = 0
                self._quit()
                break

            if self.stat_dict['iter_count'] >= self.max_iter:
                self.status = 2
                self._quit()
                break

            if self.stat_dict['iter_count'] > 0 and self.alpha <= self.alpha_min:
                self.status = 4
                self._quit()
                break

            self.stat_dict['iter_count'] += 1
            self.stat_dict['obj'].append(self.get_cost())

            ### Mehrotra predictor-corrector step
            ## predictor step
            self.update_rhs_comp(step_type='predictor')
            if not self.solver.factorize(prev_sol):
                self.status = 1
                self._quit()
                break
            self.delta_aff_dict = self._compute_step(prev_sol)

            if self.delta_aff_dict is None:
                self.status = 1
                self._quit()
                break

            self.alpha_prim, self.alpha_dual, self.alpha = self.step_size_to_boundary(prev_sol, self.delta_aff_dict)
            mu_aff = self._compute_duality(prev_sol, self.delta_aff_dict)
            self.centering_param = (mu_aff/self.rhs.duality_measure)**3

            # for k in range(self.qp.N):
            #     dux = np.concatenate((self.delta_aff_dict['delta_u'][k], self.delta_aff_dict['delta_x'][k]))
            #     print(f"Stage {k}: {dux}")
            # dux = self.delta_aff_dict['delta_x'][k]
            # print(f"Stage {k+1}: {dux}")
            # exit()

            # print(f"Iter {self.stat_dict['iter_count']}: alpha_aff_pri = {self.alpha_prim:.6f}, alpha_aff_dual = {self.alpha_dual:.6f}, alpha_aff = {self.alpha:.6f}")
            # print(f"Iter {self.stat_dict['iter_count']}: mu_aff = {mu_aff:.6e}")
            # print(f"Iter {self.stat_dict['iter_count']}: centering_param = {self.centering_param:.6e}")

            # ### conditonal Mehrotra probing
            if self.solver.reg:
                reg_seen = True

            if self.mehrotra_mode == 2: # always
                use_probing = True
            elif self.mehrotra_mode == 1: # per iteration
                use_probing = not self.solver.reg
            elif self.mehrotra_mode == 3: # heuristic
                long_aff_step = self.alpha >= 0.75
                early = self.stat_dict['iter_count'] <= 6
                if self.solver.reg:
                    use_probing = True
                else:
                    use_probing = (early or reg_seen) and not long_aff_step
            elif self.mehrotra_mode == 4: # per QP solve
                use_probing = not reg_seen
            else:
                use_probing = False
  
            if not use_probing:
                ## predictor-corrector step
                self.update_rhs_comp(step_type='predictor-corrector')
                self.delta_dict = self._compute_step(prev_sol)

                if self.delta_dict is not None:
                    self.alpha_prim, self.alpha_dual, self.alpha = self.step_size_to_boundary(prev_sol, self.delta_dict)
                    mu_pred = self._compute_duality(prev_sol, self.delta_dict)

                    # print(f"Iter {self.stat_dict['iter_count']}: alpha_corr_pri = {self.alpha_prim:.6f}, alpha_corr_dual = {self.alpha_dual:.6f}, alpha_corr = {self.alpha:.6f}")
                    # print(f"Iter {self.stat_dict['iter_count']}: mu_pred = {mu_pred:.6e}")

                    ### Conditonal Mehrotra step
                    if mu_pred > 2*mu_aff:
                        self.update_rhs_comp(step_type='centering')
                        self.delta_dict = self._compute_step(prev_sol)
            else:
                self.update_rhs_comp(step_type='centering')
                self.delta_dict = self._compute_step(prev_sol)

            if self.delta_dict is None:
                self.status = 1
                self._quit()
                break

            self.alpha_prim, self.alpha_dual, self.alpha = self.step_size_to_boundary(prev_sol, self.delta_dict)

            self.update_solution(prev_sol)
            prev_sol = copy.deepcopy(self.solution)

            # print("primal variables (u concatenated with x):")
            # for k in range(self.qp.N+1):
            #     ux = np.concatenate((self.solution.u[k] if k < self.qp.N else np.empty(0), self.solution.x[k]))
            #     # Format each float to 5 decimal places with a fixed width of 9 characters
            #     row_str = "  ".join(f"{x:>9.5f}" for x in ux)
            #     print(row_str)
            #     print()

            # print("dynamic pi:")
            # for k in range(1, self.qp.N+1):
            #     pi_k = self.solution.pi[k]
            #     # Format each float to 5 decimal places with a fixed width of 9 characters
            #     row_str = "  ".join(f"{x:>9.5f}" for x in pi_k)
            #     print(row_str)
            #     print()

        self._recover_solution()
        return self.solution


    def _compute_step(self, prev_sol:iterate_sol)-> iterate_sol:
        '''Compute the search direction for the current rhs with the Riccati factorization of this iteration.'''
        feedback = self.solver.backward_sweep(self.rhs)
        delta_dict = self.solver.forward_sweep(prev_sol, feedback)
        return delta_dict


    def _compute_duality(self, prev_sol:iterate_sol, delta_dict:dict)-> float:
        s_aff = np.concatenate(prev_sol.s) + self.alpha_prim * np.concatenate(delta_dict['delta_s'])
        lam_aff = np.concatenate(prev_sol.lam) + self.alpha_dual * np.concatenate(delta_dict['delta_lam'])
        mu = (s_aff.flatten() @ lam_aff.flatten())/self.ineq_num
        return mu


    def update_solution(self, prev_sol:iterate_sol):
        self.alpha_prim, self.alpha_dual, _ = self._two_phase_line_search(prev_sol, self.delta_dict)
        x_sol = [prev_sol.x[i] + self.alpha_prim * self.delta_dict['delta_x'][i] for i in range(self.qp.N+1)]
        u_sol = [prev_sol.u[i] + self.alpha_prim * self.delta_dict['delta_u'][i] for i in range(self.qp.N)]
        pi_sol = [prev_sol.pi[i] + self.alpha_dual * self.delta_dict['delta_pi'][i] for i in range(self.qp.N+1)]
        lam_sol = [np.maximum(prev_sol.lam[i] + self.alpha_dual * self.delta_dict['delta_lam'][i], self.lam_min) for i in range(self.qp.N+1)]
        s_sol = [np.maximum(prev_sol.s[i] + self.alpha_prim * self.delta_dict['delta_s'][i], self.s_min) for i in range(self.qp.N+1)]
        self.solution = iterate_sol(x=x_sol, u=u_sol, pi=pi_sol, lam=lam_sol, s=s_sol)


    def step_size_to_boundary(self, prev_sol: iterate_sol, delta_dict) -> iterate_sol:
        s_i = np.concatenate(prev_sol.s)
        lam_i = np.concatenate(prev_sol.lam)
        delta_s = np.concatenate(delta_dict['delta_s'])
        delta_lam =  np.concatenate(delta_dict['delta_lam'])

        mask_lam = delta_lam < 0
        mask_s = delta_s < 0

        frac_pri = s_i[mask_s] / (-delta_s[mask_s])
        frac_dual = lam_i[mask_lam] / (-delta_lam[mask_lam])
        # take the minimum positive step size
        try:
            alpha_pri_max = np.min((np.min(frac_pri), 1e0))
        except ValueError:
            alpha_pri_max = 1.0
        try:
            alpha_dual_max = np.min((np.min(frac_dual), 1e0))
        except ValueError:
            alpha_dual_max = 1.0
        alpha = min(alpha_pri_max, alpha_dual_max)

        return alpha_pri_max, alpha_dual_max, alpha


    def _two_phase_line_search(self, prev_sol, delta_dict, beta=0.4, max_ls=10):
        # FTB, as HPIPM: both steps are shortened as soon as one of them is blocked
        tau_hi = 1.0 - 1e-7
        alpha_p, alpha_d = self.alpha_prim, self.alpha_dual
        if min(alpha_p, alpha_d) < 1.0:
            alpha_p = alpha_p * ((1.0 - alpha_p) * 0.99 + alpha_p * tau_hi)
            alpha_d = alpha_d * ((1.0 - alpha_d) * 0.99 + alpha_d * tau_hi)

        if not self.globalization:
            return alpha_p, alpha_d, min(alpha_p, alpha_d)

        objective, norm_c = self._compute_objective_and_constraints(prev_sol)
        obj_grad = self._compute_objective_grad(prev_sol)

        direction_prim = np.concatenate(
            delta_dict['delta_x'] +
            delta_dict['delta_u'] +
            delta_dict['delta_s']
        )
        grad_direc_prod = obj_grad.T @ direction_prim

        alpha_ftb = alpha_p
        for ls in range(1, max_ls + 1):

            # h-phase: still too infeasible to ask for objective descent
            if alpha_p * (-grad_direc_prod) <= 1e-1 * norm_c**2:
                self.stat_dict['ls'][-1] = str(ls) + 'h'
                break

            # f-phase: the merit reads only x, u, s -- pi/lam are passed through unchanged
            cand = iterate_sol(
                x   = [prev_sol.x[k] + alpha_p * delta_dict['delta_x'][k] for k in range(self.qp.N + 1)],
                u   = [prev_sol.u[k] + alpha_p * delta_dict['delta_u'][k] for k in range(self.qp.N)],
                pi  = prev_sol.pi,
                lam = prev_sol.lam,
                s   = [np.maximum(prev_sol.s[k] + alpha_p * delta_dict['delta_s'][k], self.s_min) for k in range(self.qp.N + 1)],
            )
            objective_cand, _= self._compute_objective_and_constraints(cand)

            # check Armijo condition
            if objective_cand <= objective + 1e-4 * alpha_p * grad_direc_prod:
                self.stat_dict['ls'][-1] = str(ls) + 'f'
                break

            if ls == max_ls:
                # every trial was rejected: fall back to the FTB step (Armijo not satisfied)
                self.stat_dict['ls'][-1] = str(ls) + 'x'
                alpha_p = alpha_ftb
            else:
                alpha_p *= beta

        return alpha_p, alpha_d, min(alpha_p, alpha_d)


    def _compute_objective_grad(self, sol):
        x, u, pi, lam, s = sol

        grad_x = []
        grad_u = []
        grad_s = []
        tau = self.centering_param*self.rhs.duality_measure

        for k in range(self.qp.N+1):
            if k < self.qp.N:
                Q_k = self.qp.Q[k]
                R_k = self.qp.R[k]
                S_k = self.qp.S[k]
                q_k = self.qp.q[k]
                r_k = self.qp.r[k]

                # Gradient of the actual objective function f(x, u)
                grad_x_k = Q_k @ x[k] + S_k.T @ u[k] + q_k
                grad_u_k = R_k @ u[k] + S_k @ x[k] + r_k

                # Gradient of the barrier term: -tau / s
                grad_s_k = -tau / s[k]

                grad_x.append(grad_x_k)
                grad_u.append(grad_u_k)
                grad_s.append(grad_s_k)
            else:
                # Terminal cost gradient
                Q_e = self.qp.Q_e
                q_e = self.qp.q_e

                grad_x_N = Q_e @ x[self.qp.N] + q_e
                grad_x.append(grad_x_N)

                grad_s_k = -tau / s[k]
                grad_s.append(grad_s_k)

        # Return a single concatenated 1D numpy array
        return np.concatenate(grad_x + grad_u + grad_s)


    def _compute_objective_and_constraints(self, sol: iterate_sol) -> float:
        x, u, pi, lam, s = sol

        obj = 0.0
        barrier = 0.0
        res_eq_sq = 0.0
        res_ineq_sq = 0.0
        tau = self.centering_param*self.rhs.duality_measure

        for k in range(self.qp.N+1):
            if k < self.qp.N:
                Q_k = self.qp.Q[k];  R_k = self.qp.R[k];  S_k = self.qp.S[k]
                A_k = self.qp.A[k];  B_k = self.qp.B[k];  b_k = self.qp.b[k]
                C_k = self.qp.C[k];  D_k = self.qp.D[k];  d_k = self.qp.d[k]
                q_k = self.qp.q[k];  r_k = self.qp.r[k]

                obj += 0.5 * x[k] @ Q_k @ x[k] + 0.5 * u[k] @ R_k @ u[k] + u[k] @ S_k @ x[k] + q_k @ x[k] + r_k @ u[k]

                barrier += np.sum(np.log(s[k]))

                r_eq = A_k @ x[k] + B_k @ u[k] - x[k+1] + b_k
                res_eq_sq += r_eq @ r_eq

                r_ineq = C_k @ x[k] + D_k @ u[k] + s[k] - d_k
                res_ineq_sq += r_ineq @ r_ineq
            else:
                obj += 0.5 * x[self.qp.N] @ self.qp.Q_e @ x[self.qp.N] + self.qp.q_e @ x[self.qp.N]
                barrier += np.sum(np.log(s[k]))

                C_k = self.qp.C[k];  d_k = self.qp.d[k]
                r_ineq = C_k @ x[k] + s[k] - d_k
                res_ineq_sq += r_ineq @ r_ineq

        norm_c = np.sqrt(res_eq_sq + res_ineq_sq)

        return obj - tau * barrier, norm_c


    def _convergence_check(self, relative_tol:float=0)-> bool:
        '''Check convergence based on KKT residuals.'''
        # s_max = 100.0
        # lam = np.concatenate(self.solution.pi)
        # z = np.concatenate(self.solution.lam)
        # m, n = lam.size, z.size

        # lam_l1, z_l1 = np.abs(lam).sum(), np.abs(z).sum()
        # s_d = max(s_max, (lam_l1 + z_l1) / (m + n)) / s_max
        # s_c = max(s_max, z_l1 / n) / s_max
        s_d = 1.0
        s_c = 1.0

        stat = self.stat_dict['res_stat_list'][-1] / s_d
        comp = self.stat_dict['res_comp_list'][-1] / s_c
        eq = self.stat_dict['res_eq_list'][-1]
        ineq = self.stat_dict['res_ineq_list'][-1]
        return (stat < self.res_max['res_stat'] * (1 + relative_tol) and
                eq   < self.res_max['res_eq']   * (1 + relative_tol) and
                ineq < self.res_max['res_ineq'] * (1 + relative_tol) and
                comp < self.res_max['res_comp'] * (1 + relative_tol))


    def _inf_check(self):
        res = max(self.stat_dict['res_stat_list'][-1],
                  self.stat_dict['res_eq_list'][-1],
                  self.stat_dict['res_ineq_list'][-1],
                  self.stat_dict['res_comp_list'][-1])
        return np.isinf(res) or np.isnan(res)


    def _quit(self):
        res_dict = {
            'stat': self.stat_dict['res_stat_list'][-1],
            'eq': self.stat_dict['res_eq_list'][-1],
            'ineq': self.stat_dict['res_ineq_list'][-1],
            'comp': self.stat_dict['res_comp_list'][-1]
        }
        max_name, res = max(res_dict.items(), key=lambda item: item[1])
        if self.status == 0:
            print(f"\033[32mConverged!\033[0m after {self.stat_dict['iter_count']} with KKT residual {res:.6e} (from {max_name}) and barrier parameter {self.stat_dict['duality_measure_list'][-1]:.6e}")
            return
        if self.status == 1:
            print(f"\033[31mUnregularized!\033[0m after {self.stat_dict['iter_count']} iterations.")
            return
        if self.status == 4:
            print(f"\033[31mMin step!\033[0m after {self.stat_dict['iter_count']} with KKT residual {res:.6e} (from {max_name}) and barrier parameter {self.stat_dict['duality_measure_list'][-1]:.6e}")
            return
        if self.stat_dict['iter_count'] >= self.max_iter:
            print(f"\033[31mMax iters!\033[0m after {self.stat_dict['iter_count']} with KKT residual {res:.6e} (from {max_name}) and barrier parameter {self.stat_dict['duality_measure_list'][-1]:.6e}")
            self.status = 2
            return
        if self.status == 3:
            print(f"\033[31mDiverged!\033[0m after {self.stat_dict['iter_count']} iterations.")
            return


    def get_cost(self):
        cost = 0.0
        for i in range(self.qp.N):
            x_i = self.solution.x[i]
            u_i = self.solution.u[i]
            cost += 0.5 * x_i.T @ self.qp.Q[i] @ x_i + 0.5 * u_i.T @ self.qp.R[i] @ u_i + x_i.T @ self.qp.S[i].T @ u_i + self.qp.q[i].T @ x_i + self.qp.r[i].T @ u_i
        # terminal cost
        x_N = self.solution.x[-1]
        cost += 0.5 * x_N.T @ self.qp.Q_e @ x_N + self.qp.q_e.T @ x_N
        return cost


    def get(self, stage:int, field:str):

        if field == 'x':
            return self.solution.x[stage]
        elif field == 'u':
            return self.solution.u[stage]
        elif field == 'pi':
            return self.solution.pi[stage]
        elif field == 'lam':
            return self.solution.lam[stage]
        elif field == 's':
            return self.solution.s[stage]
        else:
            raise ValueError(f"Invalid field {field}. Valid fields are 'x', 'u', 'pi', 'lam', 's'.")


    def get_stats(self, field:str):
        if field == 'iter':
            return self.stat_dict['iter_count']


    def print_statistics(self):
        print('\niter\tres_stat\tres_eq\t\tres_ineq\tres_comp\tduality_gap\talpha_prim\talpha_dual\tobj\t\tls')
        for i in range(self.stat_dict['iter_count']+1):
            res_stat_norm = self.stat_dict['res_stat_list'][i] if i < len(self.stat_dict['res_stat_list']) else 0.0
            res_eq_norm = self.stat_dict['res_eq_list'][i] if i < len(self.stat_dict['res_eq_list']) else 0.0
            res_ineq_norm = self.stat_dict['res_ineq_list'][i] if i < len(self.stat_dict['res_ineq_list']) else 0.0
            res_comp_norm = self.stat_dict['res_comp_list'][i] if i < len(self.stat_dict['res_comp_list']) else 0.0
            duality_measure = self.stat_dict['duality_measure_list'][i] if i < len(self.stat_dict['duality_measure_list']) else 0.0
            alpha_pri = self.stat_dict['alpha_pri_list'][i] if i < len(self.stat_dict['alpha_pri_list']) else 0.0
            alpha_dual = self.stat_dict['alpha_dual_list'][i] if i < len(self.stat_dict['alpha_dual_list']) else 0.0
            cost = self.stat_dict['obj'][i] if i < len(self.stat_dict['obj']) else 0.0
            ls = self.stat_dict['ls'][i] if i < len(self.stat_dict['ls']) else "--"
            print(f"{i}\t{res_stat_norm:.6e}\t{res_eq_norm:.6e}\t{res_ineq_norm:.6e}\t{res_comp_norm:.6e}\t{duality_measure:.6e}\t{alpha_pri:.6e}\t{alpha_dual:.6e}\t{cost:.6e}\t{ls}")