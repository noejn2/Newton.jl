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
