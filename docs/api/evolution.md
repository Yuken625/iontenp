# Evolution API

`iontenp.evolution` prepares and integrates a one-zone stiff plasma-relaxation problem. `prepare_evolution_from_shock` and `prepare_evolution_from_temperatures` build the initial state and resolve the physics and atomic data; `evolve` integrates the prepared problem. All four functions are also available from the top-level `iontenp` namespace.

Use the [evolution guide](../user-guide/evolution.md) for the recommended workflow, the [configuration reference](../reference/configuration.md) for every argument, and [numerical integration](../physics-numerics/numerical-integration.md) for solver constraints.

```{eval-rst}
.. automodule:: iontenp.evolution
   :members: prepare_evolution_from_shock, prepare_evolution_from_temperatures, beta_min, evolve, EvolutionProblem, PhysicsOptions, SolverOptions
```
