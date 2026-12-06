# CasADi-MOCP

Multi-phase optimal control solver build on CasADi and its bundled IPOPT/MUMPS solvers.

Describe a multi-phase optimal control problem with its various states, dynamics, contraints, and objectives through 
CasADI expressions. casadi_mocp.py transribes the problem through direct collocation to a nonlinear program. It then 
solves it with IPOPT and writes the solution back for interpolation.

Each phase is split into `n_intervals` equal intervals. Every trajectory is a degree-4 polynomial on the five
Legendre-Gauss-Lobatto (LGL) nodes of each interval. The dynamics are enforced as integral defects: for each interval,
`(duration / n_intervals) * A @ f(x_nodes) == x_nodes[1:] - x_nodes[0]`, where `A` is the LGL integration matrix.
Path constraints are applied at every node. Mean and integral objectives use LGL quadrature.

A constraint on a single variable, such as `slack > 0.0` or `throttle < 1.0`, is detected and passed to IPOPT as a
variable bound instead of a general constraint. The bound may be a parameter.

`solve()` runs IPOPT several times. Each run adds a penalty `w * sum((y - y_init)**2)` that keeps the variables near the
initial guess. `w` starts at 100 and drops by a factor of 10 over five runs, then a final run with `w = 0` solves the
actual problem. Each run is warm-started from the previous one's solution and duals. Variables whose names contain
`slack` are excluded from the penalty.

`change_time_resolution()` interpolates the current solution onto a new number of intervals. A common pattern is to 
solve on a coarse mesh, refine, and solve again.

## Requirements

* Python 3.10
* CasADi 3.6.7
* Matplotlib (Optional for Example)

## Examples

| Example                       |                                                                                                                                                                                                           |
|-------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `example_brachistochrone.py`  | One phase with a free duration and a dense output. It checks the result against the analytic cycloid (relative error about 2.6e-10).                                                                      |
| `example_saturn_1b_ascent.py` | A three phase planar ascent to a 185 km orbit through an atmosphere. It uses scaled units, a parameter continuation from vacuum to atmosphere, and a dynamic pressure limit softened by a slack variable. |
| `example_falcon9_ascent.py`   | A 3-D ascent on a rotating Earth to a 280 km, 51.6 deg orbit. It uses a static problem for the launch direction, pitch and yaw steering, throttleable engines, and pressure dependent thrust.             |

## Building Problems


| Method                                             | Returns              | Notes                                                                                                                                       |
|----------------------------------------------------|----------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `create_phase(name, init=1.0, n_intervals=2)`      | duration symbol      | `init` is the initial guess for the duration.                                                                                               |
| `add_trajectory(phase, name, init=0.0)`            | trajectory symbol    | A state if you give it a derivative, otherwise a control. Creates the phase if it doesn't exist yet.                                        |
| `set_derivative(trajectory, expr)`                 |                      | Sets the ODE d(trajectory)/dt = expr, in physical time. A float such as 0.0 is accepted.                                                    |
| `add_variable(name, init=0.0)`                     | variable symbol      | A free scalar that doesn't change with time, such as a payload mass.                                                                        |
| `add_parameter(name, init=0.0)`                    | parameter symbol     | A fixed scalar. Change it between solves with set_value.                                                                                    |
| `get_parameter(name)`, `get_phase_duration(phase)` | symbol               | Look up a symbol you created earlier.                                                                                                       |
| `start(expr)`, `end(expr)`                         | symbol or expression | The value of a trajectory, or of an expression of one phase's trajectories, at the start or end of its phase. Inital and final are aliases. |
| `add_path_output(name, expr)`                      |                      | An extra quantity to evaluate when the phase is interpolated, such as altitude in km.                                                       |


## Constraints and Objectives


| Method                                               | Notes                                                                                                                                         |
|------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| `add_constraint(a == b)`, `a < b`, `a <= b`, `a > b` | Holds once. Use it for boundary conditions and for constraints on durations and variables.                                                    |
| `add_path_constraint(expr)`                          | Holds at every collocation node of the phase whose trajectories expr uses.                                                                    |
| `add_objective(f)`                                   | Adds `f` to the cost being minimised. `f` must not contain a trajectory symbol, but it can use start()/end() values, durations and variables. |
| `add_mean_objective(f)`                              | Adds the time average of `f` over its phase.                                                                                                  |
| `add_integral_objective(f)`                          | Adds the time integral of `f` over its phase.                                                                                                 |
| `remove_objective(name)`                             | Removes an objective by the name its add_* call returned.                                                                                     |


## Solving and Reading Results


| Method                                          | Notes                                                                                                                                                                         |
|-------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `solve(**options)`                              | Transcribes and solves the problem, then stores the solution as the new values of every symbol, so the next `solve()` starts from it. Returns `(solver_steps, slack_values)`. |
| `get_value(symbol)`, `set_value(symbol, float)` | Read or set durations, variables, parameters and `start`/`end` values. Trajectories are read with `interpolate()`.                                                            |
| `phases[name].interpolate()`                    | Samples the phase at 201 points per interval.                                                                                                                                 |
| `phases[name].interpolate(casadi.DM(taus))`     | Samples the phase at the given ascending points, with `tau` from 0 to 1.                                                                                                      |
| `phases[name].change_time_resolution(n)`        | Moves the current solution onto a mesh of `n` intervals, so the next `solve()` starts from it on the new mesh.                                                                |

`interpolate()` returns a dictionary with the keys `duration`, `tau_grid`, `trajectories` (a list of values per 
trajectory) and `outputs` (a list of values per path output). The time at sample `i` is `tau_grid[i] * duration`.

`solve()` accepts these options for the homotopy described below: `initPenaltyWeight` (default 100), 
`beta` (default 0.1), `penaltyWeightReductionSteps` (default 5) and `solveOriginalProblem` (default `True`). It raises 
an `AssertionError` if IPOPT does not converge.

## Symbol Names


| Name                   | Meaning                                                |
|------------------------|--------------------------------------------------------|
| `D/<phase>/`           | phase duration                                         |
| `T/<phase>/<name>`     | trajectory placeholder, used when building the problem |
| `S/<phase>/<name>`     | trajectory value at the start of the phase             |
| `E/<phase>/<name>`     | trajectory value at the end of the phase               |
| `N/<phase>/<name>/<i>` | trajectory value at interior node `i`                  |
| `V//<name>`            | free variable                                          |
| `P//<name>`            | parameter                                              |