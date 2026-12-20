/*
 * Copyright (c) The acados authors.
 *
 * This file is part of acados.
 *
 * Licensed under the 2-Clause BSD License.
 */

#ifndef ACADOS_SOLVER_ocp_parametric_OCP_QP_83671bf11c_109be632_H_
#define ACADOS_SOLVER_ocp_parametric_OCP_QP_83671bf11c_109be632_H_

#include "acados/utils/types.h"

#include "acados_c/ocp_nlp_interface.h"
#include "acados_c/external_function_interface.h"

#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NX     1
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NZ     0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NU     1
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NP     8
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NP_GLOBAL     0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NBX    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NBX0   1
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NBU    1
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSBX   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSBU   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSH    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSH0   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSG    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSPHI  0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSHN   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSGN   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSPHIN 0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSPHI0 0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSBXN  0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NS     0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NS0    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NSN    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NG     0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NBXN   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NGN    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NY0    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NY     0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NYN    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_N      2
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NH     0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NHN    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NH0    0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NPHI0  0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NPHI   0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NPHIN  0
#define OCP_PARAMETRIC_OCP_QP_83671BF11C_109BE632_NR     0

#ifdef __cplusplus
extern "C" {
#endif


// ** capsule for solver data **
typedef struct ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule
{
    // acados objects
    ocp_nlp_in *nlp_in;
    ocp_nlp_out *nlp_out;
    ocp_nlp_out *sens_out;
    ocp_nlp_solver *nlp_solver;
    void *nlp_opts;
    ocp_nlp_plan_t *nlp_solver_plan;
    ocp_nlp_config *nlp_config;
    ocp_nlp_dims *nlp_dims;

    // number of expected runtime parameters
    unsigned int nlp_np;

    /* external functions */

    // dynamics

    external_function_external_param_casadi *discr_dyn_phi_fun;
    external_function_external_param_casadi *discr_dyn_phi_fun_jac_ut_xt;



    external_function_external_param_casadi *discr_dyn_phi_fun_jac_ut_xt_hess;


    // cost

    external_function_external_param_casadi *ext_cost_fun;
    external_function_external_param_casadi *ext_cost_fun_jac;
    external_function_external_param_casadi *ext_cost_fun_jac_hess;






    external_function_external_param_casadi ext_cost_0_fun;
    external_function_external_param_casadi ext_cost_0_fun_jac;
    external_function_external_param_casadi ext_cost_0_fun_jac_hess;





    external_function_external_param_casadi ext_cost_e_fun;
    external_function_external_param_casadi ext_cost_e_fun_jac;
    external_function_external_param_casadi ext_cost_e_fun_jac_hess;




    // constraints







} ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule;

ACADOS_SYMBOL_EXPORT ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * ocp_parametric_OCP_QP_83671bf11c_109be632_acados_create_capsule(void);
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_free_capsule(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule *capsule);

ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_create(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);

ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_reset(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule* capsule, int reset_qp_solver_mem, int reset_numerical_values, int reset_solver_options, int reset_x_to_x0_bar);

/**
 * Generic version of ocp_parametric_OCP_QP_83671bf11c_109be632_acados_create which allows to use a different number of shooting intervals than
 * the number used for code generation. If new_time_steps=NULL and n_time_steps matches the number used for code
 * generation, the time-steps from code generation is used.
 */
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_create_with_discretization(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule, int n_time_steps, double* new_time_steps);
/**
 * Update the time step vector. Number N must be identical to the currently set number of shooting nodes in the
 * nlp_solver_plan. Returns 0 if no error occurred and a otherwise a value other than 0.
 */
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_update_time_steps(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule, int N, double* new_time_steps);
/**
 * This function is used for updating an already initialized solver with a different number of qp_cond_N.
 */
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_update_qp_solver_cond_N(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule, int qp_solver_cond_N);
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_update_params(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule, int stage, double *value, int np);
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_update_params_sparse(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule, int stage, int *idx, double *p, int n_update);
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_set_p_global_and_precompute_dependencies(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule* capsule, double* data, int data_len);

ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_solve(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_setup_qp_matrices_and_factorize(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule* capsule);



ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_free(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT void ocp_parametric_OCP_QP_83671bf11c_109be632_acados_print_stats(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT int ocp_parametric_OCP_QP_83671bf11c_109be632_acados_custom_update(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule* capsule, double* data, int data_len);

ACADOS_SYMBOL_EXPORT ocp_nlp_in *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_in(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_out *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_out(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_out *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_sens_out(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_solver *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_solver(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_config *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_config(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT void *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_opts(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_dims *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_dims(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);
ACADOS_SYMBOL_EXPORT ocp_nlp_plan_t *ocp_parametric_OCP_QP_83671bf11c_109be632_acados_get_nlp_plan(ocp_parametric_OCP_QP_83671bf11c_109be632_solver_capsule * capsule);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // ACADOS_SOLVER_ocp_parametric_OCP_QP_83671bf11c_109be632_H_
