# Newton solver for square JuMP models (as many equations as free variables, no objective, no
# inequalities): a drop-in for Ipopt, Model(Newton.Optimizer) or set_optimizer(model, Newton.Optimizer).
#
# Residuals and the sparse Jacobian come from MOI's automatic differentiation. The solver starts with
# sparse LU, then uses it as a GMRES preconditioner for up to two iterations. Ipopt solves the same system through a KKT matrix that carries
# the Hessian of the Lagrangian (6.3M nonzeros on the sector model: 90 s per iteration).
#
# A step of length α is kept when the next Newton correction, computed with the same
# factorization, is shorter than this one (Deuflhard's natural monotonicity test; the residual
# norm is a poor guide when the equations span 1e-6 to 1e6 in scale).
# Fixed variables are parameters. Bounds are not part of the system: a variable keeps at least
# 10% of its distance to its lower bound in one step, and a solution outside the bounds is
# reported as LOCALLY_INFEASIBLE.
# Options: "max_iter" (capped at 60: Newton that has not converged by then will not),
# "max_wall_time" (s). Other options are accepted and ignored.
#
# Test: julia --project -e "using Pkg; Pkg.test()"
module Newton
export Optimizer
using JuMP, SparseArrays, LinearAlgebra, Printf
using IterativeSolvers: gmres
const MOI = JuMP.MOI
const MOIU = MOI.Utilities

mutable struct Optimizer <: MOI.AbstractOptimizer
    model::MOIU.UniversalFallback{MOIU.Model{Float64}}
    options::Dict{String,Any}
    x::Dict{MOI.VariableIndex,Float64}      # the last iterate, converged or not (as Ipopt returns it)
    status::MOI.TerminationStatusCode
    raw::String
    iterations::Int
    seconds::Float64
    Optimizer() = new(MOIU.UniversalFallback(MOIU.Model{Float64}()), Dict{String,Any}(),
        Dict{MOI.VariableIndex,Float64}(), MOI.OPTIMIZE_NOT_CALLED, "", 0, 0.0)
end

# --- what JuMP needs from a solver: the model is copied in whole before every solve ---
const Bound = Union{MOI.EqualTo{Float64},MOI.GreaterThan{Float64},MOI.LessThan{Float64},MOI.Interval{Float64}}
const Equation = Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64},MOI.ScalarNonlinearFunction}
MOI.get(::Optimizer, ::MOI.SolverName) = "Newton"
MOI.is_empty(o::Optimizer) = MOI.is_empty(o.model)
MOI.empty!(o::Optimizer) = (MOI.empty!(o.model); empty!(o.x); o.status = MOI.OPTIMIZE_NOT_CALLED; nothing)
MOI.copy_to(o::Optimizer, src::MOI.ModelLike) = (MOI.empty!(o); MOI.copy_to(o.model, src))
MOI.supports_constraint(::Optimizer, ::Type{MOI.VariableIndex}, ::Type{<:Bound}) = true
MOI.supports_constraint(::Optimizer, ::Type{<:Equation}, ::Type{MOI.EqualTo{Float64}}) = true
MOI.supports(::Optimizer, ::Union{MOI.ObjectiveSense,MOI.Silent,MOI.RawOptimizerAttribute}) = true
MOI.supports(::Optimizer, ::MOI.VariablePrimalStart, ::Type{MOI.VariableIndex}) = true
MOI.set(o::Optimizer, a::MOI.RawOptimizerAttribute, v) = (o.options[a.name] = v; nothing)
MOI.get(o::Optimizer, a::MOI.RawOptimizerAttribute) = o.options[a.name]
MOI.set(o::Optimizer, ::MOI.Silent, v) = (o.options["silent"] = v; nothing)
MOI.get(o::Optimizer, ::MOI.Silent) = get(o.options, "silent", false)
MOI.get(o::Optimizer, ::MOI.TerminationStatus) = o.status
MOI.get(o::Optimizer, ::MOI.RawStatusString) = o.raw
MOI.get(o::Optimizer, ::MOI.ResultCount) = isempty(o.x) ? 0 : 1
MOI.get(o::Optimizer, a::MOI.PrimalStatus) = a.result_index != 1 || isempty(o.x) ? MOI.NO_SOLUTION :
                                             o.status == MOI.LOCALLY_SOLVED ? MOI.FEASIBLE_POINT : MOI.UNKNOWN_RESULT_STATUS
MOI.get(::Optimizer, ::MOI.DualStatus) = MOI.NO_SOLUTION
MOI.get(o::Optimizer, a::MOI.VariablePrimal, v::MOI.VariableIndex) = (MOI.check_result_index_bounds(o, a); o.x[v])
MOI.get(::Optimizer, ::MOI.ObjectiveValue) = 0.0
MOI.get(o::Optimizer, ::MOI.SolveTimeSec) = o.seconds
MOI.get(o::Optimizer, ::MOI.BarrierIterations) = Int64(o.iterations)

say(o, s) = get(o.options, "silent", false) || (println(s); flush(stdout))

function MOI.optimize!(o::Optimizer)
    t0 = time()
    o.status, o.raw, o.iterations = solve!(o, t0)
    o.seconds = time() - t0
    say(o, @sprintf("  Newton: %s; %d iterations, %.1f s", o.raw, o.iterations, o.seconds))
    return
end

function solve!(o::Optimizer, t0)
    m = o.model
    vars = MOI.get(m, MOI.ListOfVariableIndices())
    n, col = length(vars), Dict(v => i for (i, v) in enumerate(vars))
    x = [something(MOI.get(m, MOI.VariablePrimalStart(), v), 0.0) for v in vars]
    fixed, lo, hi = falses(n), fill(-Inf, n), fill(Inf, n)
    bounds(S) = [(col[MOI.get(m, MOI.ConstraintFunction(), c)], MOI.get(m, MOI.ConstraintSet(), c))
                 for c in MOI.get(m, MOI.ListOfConstraintIndices{MOI.VariableIndex,S}())]
    for (i, s) in bounds(MOI.EqualTo{Float64})
        fixed[i], x[i] = true, s.value
    end
    for (i, s) in bounds(MOI.GreaterThan{Float64})
        lo[i] = s.lower
    end
    for (i, s) in bounds(MOI.LessThan{Float64})
        hi[i] = s.upper
    end
    for (i, s) in bounds(MOI.Interval{Float64})
        lo[i], hi[i] = s.lower, s.upper
    end
    nl, rhs = MOI.Nonlinear.Model(), Float64[]
    for (F, S) in MOI.get(m, MOI.ListOfConstraintTypesPresent())
        F == MOI.VariableIndex && continue
        for c in MOI.get(m, MOI.ListOfConstraintIndices{F,S}())
            s = MOI.get(m, MOI.ConstraintSet(), c)
            MOI.Nonlinear.add_constraint(nl, MOI.get(m, MOI.ConstraintFunction(), c), s)
            push!(rhs, s.value)
        end
    end
    N, U = length(rhs), findall(.!fixed)
    length(U) == N || return MOI.INVALID_MODEL, "not square: $(length(U)) free variables, $N equations", 0

    ev = MOI.Nonlinear.Evaluator(nl, MOI.Nonlinear.SparseReverseMode(), vars)
    MOI.initialize(ev, [:Jac])
    js = MOI.jacobian_structure(ev)
    ji, jj, jv, g = first.(js), last.(js), zeros(length(js)), zeros(N)
    function resid(z)                     # NaN where an equation cannot be evaluated: the step is cut
        try
            MOI.eval_constraint(ev, g, z)
        catch
            fill!(g, NaN)
        end
        g .- rhs
    end
    jac(z) = (MOI.eval_constraint_jacobian(ev, jv, z); sparse(ji, jj, jv, N, n)[:, U])
    say(o, @sprintf("  Newton: %d equations, %d Jacobian nonzeros, set up in %.1f s (iter lim=%d)", N, length(js), time() - t0, get(o.options, "max_iter", 60)))

    y, ylo, yhi = x[U], lo[U], hi[U]
    name(j) = MOI.get(m, MOI.VariableName(), vars[U[j]])
    maxit, wall = get(o.options, "max_iter", 60), get(o.options, "max_wall_time", Inf)
    it, res = 0, NaN
    previous_lu = nothing
    gmres_steps = 0
    retry_with_lu = false
    iteration_start = time_ns()
    out(status, raw) = (x[U] .= y; merge!(o.x, Dict(zip(vars, x))); (status, raw, it))
    while true
        retry_with_lu || (iteration_start = time_ns())
        x[U] .= y
        r = resid(x)
        res = maximum(abs, r)
        isfinite(res) || return out(MOI.NUMERICAL_ERROR, "the equations cannot be evaluated at iteration $it")
        res < 1e-7 && break
        it == maxit && return out(MOI.ITERATION_LIMIT, @sprintf("no convergence in %d iterations, max|residual| %.1e", it, res))
        time() - t0 > wall && return out(MOI.TIME_LIMIT, @sprintf("wall time reached, max|residual| %.1e", res))
        J = jac(x)
        K = previous_lu
        attempted_gmres = K !== nothing && gmres_steps < 5
        used_gmres = false
        if attempted_gmres && !retry_with_lu
            z = gmres(J, r; Pl=K, reltol=1e-10, maxiter=250)
            used_gmres = all(isfinite, z)
        end
        if used_gmres
            dy = -z
        else
            K = lu(J; check=false)
            issuccess(K) || return out(MOI.NUMERICAL_ERROR, "singular Jacobian at iteration $it")
            dy = -(K \ r)
        end
        all(isfinite, dy) || return out(MOI.NUMERICAL_ERROR, "Newton step not finite at iteration $it")
        sc = max.(abs.(y), 1.0)
        nd = norm(dy ./ sc)
        nd < 1e-10 && res < 1e-5 && break         # the residual is at its floating-point floor
        # Compare both residuals using the same LU-based correction norm.
        reference = used_gmres ? norm((K \ r) ./ sc) : nd
        α, held = 1.0, 0
        for j in eachindex(y)
            isfinite(ylo[j]) && y[j] - ylo[j] > 1e-6 && y[j] + α * dy[j] < ylo[j] + 0.1 * (y[j] - ylo[j]) &&
                ((α, held) = (0.9 * (y[j] - ylo[j]) / -dy[j], j))
        end
        accepted = false
        while true
            x[U] .= y .+ α .* dy
            rt = resid(x)
            if all(isfinite, rt) && norm((K \ rt) ./ sc) <= (1 - α / 4) * reference
                accepted = true
                break
            end
            α /= 2
            α < 1e-8 && break
        end
        if !accepted && used_gmres
            retry_with_lu = true
            continue
        end
        accepted || return out(MOI.SLOW_PROGRESS, @sprintf("no acceptable step at iteration %d, max|residual| %.1e", it, res))
        retry_with_lu = false
        previous_lu = K
        gmres_steps = used_gmres ? gmres_steps + 1 : 0
        method = used_gmres ? "GMRES" : attempted_gmres ? "LU fallback" : "LU"
        y .+= α .* dy
        iteration_seconds = (time_ns() - iteration_start) / 1e9
        say(o, @sprintf("    iteration %2d  max|residual| %.2e  step %.2e  α %.3g%s  time %.3g s  %s",
            it, res, nd, α, held > 0 ? "  held by $(name(held))" : "", iteration_seconds, method))
        it += 1
    end
    bad = findall(j -> y[j] < ylo[j] - 1e-6 || y[j] > yhi[j] + 1e-6, eachindex(y))
    isempty(bad) || return out(MOI.LOCALLY_INFEASIBLE, "solution outside the bounds on $(length(bad)) variables, e.g. $(name(bad[1])) = $(y[bad[1]])")
    return out(MOI.LOCALLY_SOLVED, @sprintf("converged, max|residual| %.1e", res))
end

end
