using Newton, JuMP, Test

@testset "Newton" begin
    m = Model(Optimizer)
    @variable(m, x >= 0, start = 1)
    @variable(m, y, start = 2)
    @variable(m, p)
    fix(p, 3.0)
    @constraint(m, x^2 + y == p)
    @constraint(m, log(x) == log(y))
    optimize!(m)                                 # x = y, x² + x = 3
    @test termination_status(m) == MOI.LOCALLY_SOLVED && primal_status(m) == MOI.FEASIBLE_POINT
    v = value(x)
    @test isapprox(v, (sqrt(13) - 1) / 2; atol=1e-8) && isapprox(value(y), v; atol=1e-8)
    fix(p, 6.0)                                  # a new parameter, from the last solution: x = y = 2
    set_start_value.([x, y], v)
    optimize!(m)
    @test isapprox(value(x), 2; atol=1e-8) && barrier_iterations(m) > 0 && solve_time(m) >= 0
    @constraint(m, x + y == 1)                   # three equations, two unknowns
    optimize!(m)
    @test termination_status(m) == MOI.INVALID_MODEL
end
