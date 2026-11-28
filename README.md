# CasADi-MOCP

Multi-phase optimal control solver build on CasADi and its bundled IPOPT/MUMPS solvers.

Describe a multi-phase optimal control problem with its various states, dynamics, contraints, and objectives through 
CasADI expressions. casadi_mocp.py transribes the problem through direct collocation to a nonlinear program. It then 
solves it with IPOPT and writes the solution back for interpolation. 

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
