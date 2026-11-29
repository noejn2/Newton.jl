# Newton.jl

Newton solver for square JuMP models (as many equations as free variables, no objective,
no inequalities): a drop-in for Ipopt on CGE calibration and simulation systems.

```julia
using JuMP, Newton
set_optimizer(model, Newton.Optimizer)
set_attribute(model, "max_iter", 25)     # capped at 60; also "max_wall_time" (s)
optimize!(model)
```

The solver uses each sparse LU factorization as a GMRES preconditioner for up to two
accepted steps before refactoring. It refactors with LU if GMRES returns a non-finite direction or its
step fails the line search. Steps are damped by Deuflhard's natural monotonicity test; bounds are kept by
step length, and a solution outside them is reported as `LOCALLY_INFEASIBLE`.

Test: `julia --project -e 'using Pkg; Pkg.test()'`
