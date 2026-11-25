# TODO

Three changes that set Newton.jl apart from PATH (and Ipopt) on CGE work. To review before any code.

## 1. Reuse work across solves

Today every `optimize!` starts from zero: `copy_to` copies the whole model, `solve!` rebuilds the
`MOI.Nonlinear.Model` and the `Evaluator` (`src/Newton.jl:92-105`), and every iteration builds a new
sparse matrix and a new LU, symbolic analysis included (`src/Newton.jl:116`, `:132`). A baseline path
or a set of scenarios solves the same model many times, changing only fixed parameters and start values.

- [ ] Detect a repeat solve: same variables, same equations, only `EqualTo` values or start values changed.
- [ ] Keep the `Evaluator`, the Jacobian structure (`ji`, `jj`) and the column map to `U` between solves.
- [ ] Build `J[:, U]` in place: fixed sparsity, write the values straight into `nzval`, no `sparse(...)[:, U]` per iteration.
- [ ] Keep the LU object and refactor with `lu!(K, J)`, so UMFPACK reuses the symbolic analysis.
- [ ] Benchmark: the 133-sector calibration followed by a second solve with one parameter changed; report set-up time and time per iteration, before and after.

## 2. Continuation on the shock

Newton converges from a nearby start; PATH's advantage is robustness from a poor one. GEMPACK gets that
robustness by applying the shock in steps. The fixed variables (`EqualTo`) are the shock: when they move
from the last solved values to the new ones, step them over in pieces, each solved from the previous solution.

- [ ] Remember the fixed values and the solution of the last successful solve.
- [ ] Option `continuation_steps` (k): move the fixed values from old to new in k equal steps, one Newton solve per step.
- [ ] Automatic fallback: if a full-shock solve ends in `SLOW_PROGRESS`, `NUMERICAL_ERROR` or `ITERATION_LIMIT`, retry from the last solution with the shock halved, down to a minimum step.
- [ ] Report the steps taken in the log, and count all their iterations in `BarrierIterations`.
- [ ] Test: a shock large enough that one full step fails, solved with continuation.

## 3. Diagnostics in model terms

Failures today give counts and indices: "singular Jacobian at iteration 3", "max|residual| 2.1e-02".
Only the bound violation names a variable (`src/Newton.jl:156`), and only the first one.

- [ ] Largest residuals: name the equations (`MOI.ConstraintName`) with the 5 largest `|residual|` on every non-converged exit.
- [ ] Singular Jacobian: find the structural rank of `J[:, U]` (Dulmage–Mendelsohn) and name the equations and variables that are not matched.
- [ ] Bounds: list every variable outside its bounds, with value and bound, not only the first.
- [ ] Held steps: name the variable that capped the step (already in the iteration log) also in the final message when it held the last iterations.
- [ ] Test: a model with a duplicated equation (singular J) and a model with a bound violation; check the names in `raw_status`.

## Open questions

- Repeat-solve detection (1): compare the copied model in `copy_to`, or implement MOI's incremental interface so JuMP sends only the changes?
- Continuation (2): the first solve has no previous solution. Start from the start values, or require a solved benchmark first?
- Continuation (2): step all fixed values together, or only the ones that changed?
