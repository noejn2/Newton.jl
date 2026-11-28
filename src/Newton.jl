# Newton solver for square JuMP models (as many equations as free variables, no objective, no
# inequalities): a drop-in for Ipopt, Model(Newton.Optimizer) or set_optimizer(model, Newton.Optimizer).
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
# keeps the evaluator, the pattern of the Jacobian and the symbolic analysis of its LU. JuMP still
# copies the model in at every solve; the copy is compared with the last one to tell a repeat solve.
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
module Newton
export Optimizer
using JuMP, SparseArrays, LinearAlgebra, Printf
const MOI = JuMP.MOI
const MOIU = MOI.Utilities

mutable struct Kept                         # what a solve builds from the equations and the set of fixed variables
    ev::MOI.Nonlinear.Evaluator
    rhs::Vector{Float64}
    eqs::Vector{MOI.ConstraintIndex}        # equation i of the system, to name it when the solve fails
    J::SparseMatrixCSC{Float64,Int}         # J[:, U]: the pattern stays, the values are written in place
    at::Vector{Int}                         # entry e of the evaluator's Jacobian is added to J.nzval[at[e]] (0: fixed column)
    K::Union{Nothing,SparseArrays.UMFPACK.UmfpackLU{Float64,Int}}   # refactored by lu!, which reuses the symbolic analysis
end

mutable struct Optimizer <: MOI.AbstractOptimizer
    model::MOIU.UniversalFallback{MOIU.Model{Float64}}
    options::Dict{String,Any}
    x::Dict{MOI.VariableIndex,Float64}      # the last iterate, converged or not (as Ipopt returns it)
    status::MOI.TerminationStatusCode
    raw::String
    iterations::Int
    seconds::Float64
    # What a repeat solve reuses. It outlives MOI.empty!, which JuMP calls at every change to the model.
    last::Union{Nothing,MOIU.UniversalFallback{MOIU.Model{Float64}}}   # the model of the last solve (see copy_to)
    kept::Union{Nothing,Kept}
    solved::Vector{Float64}                 # the point of the last solve that converged (empty: none): where continuation starts
    Optimizer() = new(MOIU.UniversalFallback(MOIU.Model{Float64}()), Dict{String,Any}(),
        Dict{MOI.VariableIndex,Float64}(), MOI.OPTIMIZE_NOT_CALLED, "", 0, 0.0, nothing, nothing, Float64[])
end

# --- what JuMP needs from a solver: the model is copied in whole before every solve ---
const Bound = Union{MOI.EqualTo{Float64},MOI.GreaterThan{Float64},MOI.LessThan{Float64},MOI.Interval{Float64}}
const Equation = Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64},MOI.ScalarNonlinearFunction}
MOI.get(::Optimizer, ::MOI.SolverName) = "Newton"
MOI.is_empty(o::Optimizer) = MOI.is_empty(o.model)
MOI.empty!(o::Optimizer) = (o.model = MOIU.UniversalFallback(MOIU.Model{Float64}()); empty!(o.x); o.status = MOI.OPTIMIZE_NOT_CALLED; nothing)
function MOI.copy_to(o::Optimizer, src::MOI.ModelLike)
    MOI.empty!(o)                           # a new model: o.last still holds the model of the last solve, to compare with
    map = MOI.copy_to(o.model, src)
    rep = try
        o.last !== nothing && repeated(o.last, o.model)
    catch                                   # ponytail: stored() reads MOI internals; if an MOI update moves them, every solve sets up anew
        false
    end
    rep && (o.last = o.model)               # otherwise the last model stays until another one is set up (see solve!)
    return map
end

# A repeat solve: model b has the variables, the equations and the fixed and bounded variables of model a. Start values
# and the values of the fixed variables and of the bounds are not compared: they are read at every solve.
function repeated(a, b)
    MOI.get(a, MOI.ListOfVariableIndices()) == MOI.get(b, MOI.ListOfVariableIndices()) || return false
    FS = MOI.get(a, MOI.ListOfConstraintTypesPresent())
    FS == MOI.get(b, MOI.ListOfConstraintTypesPresent()) || return false
    return all(FS) do (F, S)
        c = MOI.get(a, MOI.ListOfConstraintIndices{F,S}())
        c == MOI.get(b, MOI.ListOfConstraintIndices{F,S}()) && (F == MOI.VariableIndex || all(c -> same(stored(a, c), stored(b, c)), c))
    end
end
# The (function, set) of a constraint as the model stores it: MOI.get copies the function, and copying every equation of
# both models takes as long as copy_to itself.
stored(m, c) = m isa MOIU.VectorOfConstraints ? m.constraints[c] : stored(MOIU.constraints(m, c), c)
# Exactly the same (MOI has isapprox only). Not recursive: a sum built in a loop is a tree as deep as it is long.
function same(f::MOI.ScalarNonlinearFunction, g::MOI.ScalarNonlinearFunction)
    todo = [(f, g)]
    while !isempty(todo)
        f, g = pop!(todo)
        f.head == g.head && length(f.args) == length(g.args) || return false
        for (a, b) in zip(f.args, g.args)
            if a isa MOI.ScalarNonlinearFunction && b isa MOI.ScalarNonlinearFunction
                push!(todo, (a, b))
            else
                same(a, b) || return false
            end
        end
    end
    return true
end
same(f::F, g::F) where {F<:Union{MOI.ScalarAffineFunction{Float64},MOI.ScalarQuadraticFunction{Float64}}} =
    all(i -> isequal(getfield(f, i), getfield(g, i)), 1:nfields(f))
same((f, s)::Tuple, (g, t)::Tuple) = s == t && same(f, g)
same(f, g) = isequal(f, g)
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

# Maximum matching of equations (rows) to unknowns (columns) on the nonzero pattern of J, by augmenting
# paths found breadth-first (no recursion: 20,000 rows). A 0 marks a row or a column left unmatched.
function matching(J)
    N, rows = size(J, 1), rowvals(J)
    rowof, colof, seen, from = zeros(Int, N), zeros(Int, N), zeros(Int, N), zeros(Int, N)
    for c in 1:N
        queue, h, free = [c], 0, 0
        while free == 0 && (h += 1) <= length(queue)
            for i in view(rows, nzrange(J, queue[h]))
                seen[i] == c && continue
                seen[i], from[i] = c, queue[h]
                colof[i] == 0 && (free = i; break)
                push!(queue, colof[i])
            end
        end
        while free > 0                    # the path back to c: each of its columns takes the row that reached it
            j = from[free]
            rowof[j], colof[free], free = free, j, rowof[j]
        end
    end
    rowof, colof
end

function solve!(o::Optimizer, t0)
    m = o.model
    steps = get(o.options, "continuation_steps", 1)
    steps isa Real && isinteger(steps) && steps >= 1 || throw(ArgumentError("continuation_steps must be a positive integer, not $(repr(steps))"))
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
    U = findall(.!fixed)
    if o.last !== m || o.kept === nothing         # not a repeat solve (see copy_to), or its evaluator failed: build what the next ones reuse
        nl, rhs, eqs = MOI.Nonlinear.Model(), Float64[], MOI.ConstraintIndex[]
        for (F, S) in MOI.get(m, MOI.ListOfConstraintTypesPresent())
            F == MOI.VariableIndex && continue
            for c in MOI.get(m, MOI.ListOfConstraintIndices{F,S}())
                s = MOI.get(m, MOI.ConstraintSet(), c)
                MOI.Nonlinear.add_constraint(nl, MOI.get(m, MOI.ConstraintFunction(), c), s)
                push!(rhs, s.value)
                push!(eqs, c)
            end
        end
        length(U) == length(rhs) || return MOI.INVALID_MODEL, "not square: $(length(U)) free variables, $(length(rhs)) equations", 0

        ev = MOI.Nonlinear.Evaluator(nl, MOI.Nonlinear.SparseReverseMode(), vars)
        MOI.initialize(ev, [:Jac])
        js = MOI.jacobian_structure(ev)
        J, cu = sparse(first.(js), last.(js), 1.0, length(rhs), n)[:, U], zeros(Int, n)
        cu[U] .= 1:length(U)                      # the column of J[:, U] for each variable, 0 if it is fixed
        at = [cu[j] == 0 ? 0 : (r = nzrange(J, cu[j]); r[searchsortedfirst(view(rowvals(J), r), i)]) for (i, j) in js]
        o.last === m || (o.solved = Float64[])    # another model: its solution is not remembered. A model that is not square replaces nothing
        o.last, o.kept = m, Kept(ev, rhs, eqs, J, at, nothing)
    end
    kept = o.kept::Kept
    jv, g = zeros(length(kept.at)), zeros(length(kept.rhs))
    function resid(z)                     # NaN where an equation cannot be evaluated: the step is cut
        try
            MOI.eval_constraint(kept.ev, g, z)
        catch
            fill!(g, NaN)
            o.kept = nothing              # the evaluator is left half-updated at a point it takes for evaluated
        end
        g .- kept.rhs
    end
    function jac(z)                       # J[:, U] in place; entries listed twice add up, as in sparse()
        MOI.eval_constraint_jacobian(kept.ev, jv, z)
        fill!(nonzeros(kept.J), 0.0)
        for (p, v) in zip(kept.at, jv)
            p > 0 && (nonzeros(kept.J)[p] += v)
        end
        kept.J
    end
    say(o, @sprintf("  Newton: %d equations, %d Jacobian nonzeros, set up in %.1f s", length(g), length(jv), time() - t0))

    P, x1 = findall(fixed), copy(x)               # x1: the start values, at the new fixed values
    x0 = isempty(o.solved) ? x1 : o.solved        # the remembered solution, at the old fixed values
    cont = x0[P] != x1[P]                         # the fixed values have moved since the last solution: a shock
    k = cont ? Int(steps) : 1
    t, h, xs = 0 // 1, 1 // k, x0                 # share of the shock solved, step, the solution there
    its, nstep, nfail = 0, 0, 0
    local status, raw
    while true
        s = min(t + h, 1)
        x .= t == 0 && s == 1 ? x1 : xs           # the whole shock in one step starts from the start values
        x[P] .= s == 1 ? x1[P] : x0[P] .+ Float64(s) .* (x1[P] .- x0[P])
        status, raw, it = newton(o, t0, kept, vars, x, U, lo, hi, resid, jac)
        its += it
        again = cont && status in (MOI.SLOW_PROGRESS, MOI.NUMERICAL_ERROR, MOI.ITERATION_LIMIT)
        (h < 1 || again) && say(o, @sprintf("  Newton: %.4g%% of the shock: %s; %d iterations", 100s, raw, it))
        if status == MOI.LOCALLY_SOLVED
            t, xs, nstep = s, copy(x), nstep + 1
            t == 1 && break
        else
            nfail += 1
            again && h >= 1 // 32 || break        # no step shorter than 1/64 of the shock
            h /= 2                                # and it stays halved: a failed solve costs more than a few short steps
        end
    end
    t == 1 ? (o.solved = xs) : merge!(o.x, Dict(zip(vars[P], x1[P])))   # the last iterate, at the fixed values asked for
    h < 1 && (raw *= (t == 1 ? "; continuation in $nstep steps" : @sprintf("; continuation stopped at %.4g%% of the shock in step %d", 100t, nstep + 1)) *
                     (nfail > 0 ? " (failed attempts: $nfail)" : ""))
    return status, raw, its
end

function newton(o, t0, kept, vars, x, U, lo, hi, resid, jac)   # one Newton solve from x, which is left at the last iterate
    m, N = o.model, length(U)
    y, ylo, yhi = x[U], lo[U], hi[U]
    name(j) = (s = MOI.get(m, MOI.VariableName(), vars[U[j]]); isempty(s) ? "variable $(U[j])" : s)
    maxit, wall = min(get(o.options, "max_iter", 60), 60), get(o.options, "max_wall_time", Inf)
    it, res = 0, NaN
    out(status, raw) = (x[U] .= y; merge!(o.x, Dict(zip(vars, x))); (status, raw, it))

    # --- a solve that fails says why in model terms: why and singular run on the failure exits only ---
    caps = Int[]                          # per iteration, the variable whose lower bound capped the step (0: none)
    eqname(i) = (s = MOI.get(m, MOI.ConstraintName(), kept.eqs[i]); isempty(s) ? "equation $i" : s)
    some(v, f, most=5) = join((f(i) for i in first(v, most)), ", ") * (length(v) > most ? " and $(length(v) - most) more" : "")
    function why(r)                       # the largest residuals, and the bound that held the last steps
        s = "; largest residuals: " * join((@sprintf("%s = %.1e", eqname(i), r[i]) for i in partialsortperm(abs.(r), 1:min(5, N); rev=true)), ", ")
        (isempty(caps) || caps[end] == 0) && return s
        k = length(caps) - something(findlast(!=(caps[end]), caps), 0)
        s * "; step held by the lower bound of $(name(caps[end])) for $k consecutive iteration" * (k > 1 ? "s" : "")
    end
    function singular(K)                  # what makes the Jacobian just factored singular, or nearly so ("" if it is neither)
        nf = sort!(unique(rowvals(kept.J)[findall(!isfinite, nonzeros(kept.J))]))
        isempty(nf) || return ": derivatives not finite in " * some(nf, eqname)
        Lf, Uf, p, q = K.L, K.U, K.p, K.q # Lf Uf = (R J)[p, q], R a row scaling: it holds also when UMFPACK reports failure
        d = abs.(diag(Uf))
        k = argmin(d)
        (all(isfinite, d) && d[k] <= 1e-10 * maximum(d)) || return ""
        s = issuccess(K) ? @sprintf("; nearly singular Jacobian (pivot ratio %.0e): ", d[k] / maximum(d)) : ": "
        rowof, colof = matching(kept.J)
        all(>(0), rowof) || (s *= "structural rank $(count(>(0), rowof)) of $N, unmatched equations " * some(findall(iszero, colof), eqname) *
                                  "; unmatched variables " * some(findall(iszero, rowof), name) * "; ")
        # A matching names nothing when the rank is lost in the numbers (an equation written twice), and which
        # equation it leaves out is arbitrary. The null vectors of Uf, its smallest pivot taken as zero, give the
        # dependent equations and the variables they leave free. The zero pivots alone would not: with more
        # than one, their rows and columns can lie outside the dependent set.
        l = findlast(==(d[k]), d)
        z = [UpperTriangular(Uf[1:k-1, 1:k-1]) \ -Vector(Uf[1:k-1, k]); 1.0]                 # J[:, q[1:k]] z = 0
        t = UnitLowerTriangular(Lf)' \ [zeros(l - 1); 1.0; UpperTriangular(Uf[l+1:N, l+1:N])' \ -Vector(Uf[l, l+1:N])]   # t' (R J)[p, :] = 0
        heavy(v) = sort!(findall(>(1e-8 * maximum(abs, v)), abs.(v)); by=i -> -abs(v[i]))   # what weighs in the null vector v, heaviest first
        s * "linearly dependent equations " * some(heavy(t), i -> eqname(p[i])) * "; undetermined variables " * some(heavy(z), i -> name(q[i]))
    end

    while true
        x[U] .= y
        r = resid(x)
        res = maximum(abs, r)
        isfinite(res) || return out(MOI.NUMERICAL_ERROR, "the equations cannot be evaluated at iteration $it" *
            (all(isnan, r) ? "" : ": not finite in " * some(findall(!isfinite, r), eqname)))
        res < 1e-7 && break
        it == maxit && return out(MOI.ITERATION_LIMIT, @sprintf("no convergence in %d iterations, max|residual| %.1e", it, res) * why(r))
        time() - t0 > wall && return out(MOI.TIME_LIMIT, @sprintf("wall time reached, max|residual| %.1e", res) * why(r))
        K = kept.K === nothing ? (kept.K = lu(jac(x); check=false)) : lu!(kept.K, jac(x); check=false)
        issuccess(K) || return out(MOI.NUMERICAL_ERROR, "singular Jacobian at iteration $it" * singular(K) * why(r))
        dy = -(K \ r)
        all(isfinite, dy) || return out(MOI.NUMERICAL_ERROR, "Newton step not finite at iteration $it" * singular(K) * why(r))
        sc = max.(abs.(y), 1.0)
        nd = norm(dy ./ sc)
        nd < 1e-10 && res < 1e-5 && break         # the residual is at its floating-point floor
        α, held = 1.0, 0
        for j in eachindex(y)
            isfinite(ylo[j]) && y[j] - ylo[j] > 1e-6 && y[j] + α * dy[j] < ylo[j] + 0.1 * (y[j] - ylo[j]) &&
                ((α, held) = (0.9 * (y[j] - ylo[j]) / -dy[j], j))
        end
        push!(caps, held)
        while true
            x[U] .= y .+ α .* dy
            rt = resid(x)
            all(isfinite, rt) && norm((K \ rt) ./ sc) <= (1 - α / 4) * nd && break
            α /= 2
            α < 1e-8 && return out(MOI.SLOW_PROGRESS, @sprintf("no acceptable step at iteration %d, max|residual| %.1e", it, res) * singular(K) * why(r))
        end
        say(o, @sprintf("    iteration %2d  max|residual| %.2e  step %.2e  α %.3g%s", it, res, nd, α, held > 0 ? "  held by $(name(held))" : ""))
        y .+= α .* dy
        it += 1
    end
    bad = findall(j -> y[j] < ylo[j] - 1e-6 || y[j] > yhi[j] + 1e-6, eachindex(y))
    isempty(bad) || return out(MOI.LOCALLY_INFEASIBLE, "solution outside the bounds on $(length(bad)) variables: " *
        some(bad, j -> y[j] < ylo[j] ? "$(name(j)) = $(y[j]) < lower bound $(ylo[j])" : "$(name(j)) = $(y[j]) > upper bound $(yhi[j])", 20))
    return out(MOI.LOCALLY_SOLVED, @sprintf("converged, max|residual| %.1e", res))
end

end
