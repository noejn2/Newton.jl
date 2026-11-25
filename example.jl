# Step-by-step use of Newton.Optimizer on a one-market model:
#   demand  q = A p^(-ε)      supply  q = B p^η      unknowns: price p, quantity q
# Run: julia --project example.jl
using JuMP, Newton

# Step 1: a JuMP model that uses Newton where you would use Ipopt.
model = Model(Newton.Optimizer)

# Step 2: parameters. Newton treats a fixed variable as a parameter, not an unknown,
# so you can change it later with fix() and solve again.
@variable(model, A); fix(A, 100.0)    # demand shifter
@variable(model, B); fix(B, 100.0)    # supply shifter
@variable(model, ε); fix(ε, 0.5)      # demand elasticity
@variable(model, η); fix(η, 1.5)      # supply elasticity

# Step 3: unknowns. Give start values (the default is 0) and bounds if you need them.
# A lower bound limits how far one Newton step can move the variable.
@variable(model, p >= 0, start = 3.0)
@variable(model, q >= 0, start = 50.0)

# Step 4: equations. Use only == constraints and no objective, with one equation per unknown.
@constraint(model, demand, q == A * p^(-ε))
@constraint(model, supply, q == B * p^η)

# Step 5: solve, then check the status before you trust the values.
println("\n== Step 5: base equilibrium")
optimize!(model)
println(termination_status(model), " / ", primal_status(model))
println("p = ", value(p), "   q = ", value(q))       # exact: p = 1, q = 100

# Step 6: simulation. Shock a parameter and warm start from the last solution.
# Read every value before you change the model: JuMP drops the results after any change.
println("\n== Step 6: demand shock, A = 120")
p0, q0 = value(p), value(q)
fix(A, 120.0)
set_start_value(p, p0)
set_start_value(q, q0)
optimize!(model)
println("p = ", value(p), "   (exact ", 1.2^(1 / 2), ")")   # p = (A/B)^(1/(ε+η))
println("q = ", value(q), "   (exact ", 100 * 1.2^(3 / 4), ")")
println(barrier_iterations(model), " iterations, ", solve_time(model), " s")

# Step 7: options and failure. When the solver stops early you still get the last iterate,
# but primal_status is no longer FEASIBLE_POINT.
println("\n== Step 7: max_iter = 2 from a bad start")
set_attribute(model, "max_iter", 2)
set_start_value(p, 10.0)
optimize!(model)
println(termination_status(model), " / ", primal_status(model))
println(raw_status(model))
println("last iterate p = ", value(p))
