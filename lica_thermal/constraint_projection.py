"""Joint linear constraint projection with an explicit positive face mobility.

This is a linear algebra component, not a fan model. Callers supply the actual
native IBM equations and the conservative physical mass operator. The returned
dual variables are meaningful only with the caller's declared mobility/units.
No constraint is penalized, dropped, or accepted solely on a solver stop code.
"""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import lsmr, splu


def project_constraints(matrix, desired, predictor, mobility, *, maxiter=20000,
                        method='lsmr'):
    k = csr_matrix(matrix, dtype=float)
    b, u0, h = [np.asarray(q, dtype=float) for q in (desired, predictor, mobility)]
    if k.shape != (b.size, u0.size) or h.shape != u0.shape:
        raise ValueError('Constraint dimensions differ')
    if not all(np.all(np.isfinite(q)) for q in (k.data, b, u0, h)) or np.any(h <= 0):
        raise ValueError('Finite positive mobility is required')
    root = np.sqrt(h)
    a = k @ diags(root)
    norm = np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
    if np.any(norm == 0):
        raise ValueError('Zero constraint row must be audited by the caller')
    scale = 1/norm
    a = (diags(scale) @ a).tocsr()
    rhs = scale*(b-k@u0)
    if method == 'lsmr':
        primal = lsmr(a, rhs, atol=1e-14, btol=1e-14,
                      conlim=1e14, maxiter=maxiter)
        z = primal[0]
        dual = lsmr(a.T, z, atol=1e-14, btol=1e-14,
                    conlim=1e14, maxiter=maxiter)
        lam = dual[0]
        solver = dict(method=method, primal_stop=int(primal[1]),
                      primal_iterations=int(primal[2]), dual_stop=int(dual[1]),
                      dual_iterations=int(dual[2]))
    elif method == 'direct':
        normal = (a @ a.T).tocsc()
        factor = splu(normal)
        lam = factor.solve(rhs)
        # Recompute the residual against the ORIGINAL rectangular operator.
        # Refinement does not change the equations or relax their tolerance.
        for _ in range(4):
            residual = rhs-a@(a.T@lam)
            if np.max(abs(residual), initial=0.) < 1e-13:
                break
            lam += factor.solve(residual)
        z = a.T@lam
        solver = dict(method=method, normal_nnz=int(normal.nnz),
                      factor_nnz=int(factor.L.nnz+factor.U.nnz))
    else:
        raise ValueError('Unknown projection method')
    solution = u0+root*z
    multipliers = scale*lam
    # Independent stationarity check: delta_u = H K^T lambda.
    stationarity = solution-u0-h*(k.T@multipliers)
    if not all(np.all(np.isfinite(q)) for q in (solution, multipliers, stationarity)):
        raise FloatingPointError('Nonfinite coupled constraint solution')
    return solution, multipliers, dict(solver,
        max_scaled_constraint_residual=float(np.max(abs(scale*(k@solution-b)), initial=0.)),
        max_stationarity_residual=float(np.max(abs(stationarity), initial=0.)),
        max_velocity_correction=float(np.max(abs(solution-u0), initial=0.)))
