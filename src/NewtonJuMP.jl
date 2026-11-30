# Newton solver for square JuMP models (as many equations as free variables, no objective, no
# inequalities): a drop-in for Ipopt, Model(NewtonJuMP.Optimizer) or set_optimizer(model, NewtonJuMP.Optimizer).
#
# Residuals and the sparse Jacobian come from MOI's automatic differentiation; an iteration is
# one sparse LU of the Jacobian. Ipopt solves the same system through a KKT matrix that carries
# the Hessian of the Lagrangian (6.3M nonzeros on the sector model: 90 s per iteration).
#
# A step of length α is kept when the next Newton correction, computed with the same
# factorization, is shorter than this one (Deuflhard's natural monotonicity test; the residual
# norm is a poor guide when the equations span 1e-6 to 1e6 in scale).
# Fixed variables are parameters. Bounds are not part of the system: a variable keeps at least
# 10% of its distance to its lower bound in one step, and a solution outside the bounds is
# reported as LOCALLY_INFEASIBLE.
#
# A repeat solve has the variables, the equations and the fixed and bounded variables of the last
# one: only the values of the fixed variables and of the bounds, and the start values, are new. It
# keeps the evaluator, the pattern of the Jacobian and the symbolic analysis of its LU. JuMP writes
# those new values into the solver's model in place. After any other change it copies the model in
# again, and the copy is compared with the last one to tell a repeat solve.
#
# Continuation: the fixed values are the shock. The solution of the last solve that converged is
# remembered through the repeat solves. When the fixed values have moved since,
# "continuation_steps" k > 1 moves them from the old values to the new in k equal steps, one
# Newton solve per step, the first from the remembered solution and each next one from the
# solution before. A step that ends in SLOW_PROGRESS, NUMERICAL_ERROR or ITERATION_LIMIT (at
# k = 1 the whole shock, solved from the start values) is tried again from the last solution on
# the path at half its length, down to 1/64 of the shock; a halved step is not lengthened again.
# The log has a line per step and the iterations of all solves are counted.
#
# A solve that fails says why in raw_status, by the JuMP names: the five equations with the largest
# residuals, the variable whose lower bound held the last steps, the variables outside their bounds
# (twenty at most). For a singular Jacobian: the equations and variables that a maximum matching of
# its pattern leaves out (structural rank), then the linearly dependent equations and the variables
# they leave undetermined, from the null vectors of the LU factors (an equation written twice has
# full structural rank), five at most of each. The same when no step is found and a pivot is under
# 1e-10 of the largest.
#
# Options: "max_iter" (per Newton solve; capped at 60: Newton that has not converged by then will
# not), "max_wall_time" (s, for the whole call), "continuation_steps" (default 1). Other options
# are accepted and ignored.
#
# Test: julia --project -e "using Pkg; Pkg.test()"
#
# Files: MOI_wrapper.jl (the Optimizer, what JuMP calls, repeat-solve detection), solve.jl (the model
# read into a system, continuation), iteration.jl (one Newton solve), diagnostics.jl (why a solve failed).
module NewtonJuMP
using MathOptInterface, SparseArrays, LinearAlgebra, Printf
const MOI = MathOptInterface
const MOIU = MOI.Utilities

include("MOI_wrapper.jl")
include("solve.jl")
include("iteration.jl")
include("diagnostics.jl")

end
