---
name: jutuldarcy-sensitivities
description: Compute, verify, and interpret parameter sensitivities in JutulDarcy using adjoint gradients and finite-difference checks, including directional checks that cover well cells
---

# JutulDarcy sensitivity analysis

A completed adjoint call is not a verified gradient. A gradient can be finite
and plausible and still be wrong or incomplete. Make clear what is
differentiated, compute the gradient, and show with independent checks how far
it can be trusted. The installed Jutul and JutulDarcy source and examples are
the reference for function names and signatures, since these change between
versions.

## What is differentiated

The objective `J` must be a scalar, preferably a smooth one. Thresholds, `max`
or switching events can make the gradient misleading. State what an increase
in `J` means physically. JutulDarcy reports production rates as negative, so
check the sign of `J` against its physical meaning. A finite-difference check
does not catch a wrong sign, because the same sign enters both calculations.

State the parameter and the parameterization of the reported gradient. For
permeability, the log-permeability gradient `dJ/dlogK = K dJ/dK` (natural
logarithm) measures the effect of a relative change and is easier to compare
across cells than the raw gradient in SI units. Never compare gradients in
different parameterizations.

## Computing the gradient

The adjoint must use the states of the steps the simulator actually took. If
report steps can be cut, simulate with `output_substates = true`. Treat a
warning from the adjoint computation as an error until it is explained: a
gradient computed with mismatched states looks plausible and is still wrong.

Know which dependencies the gradient includes. Permeability enters the
equations through transmissibilities and well indices, and
`reservoir_sensitivities` holds the well indices fixed. Its values in
perforated cells are then partial derivatives, while a perturbed simulation
that rebuilds the case gives the total derivative. There are two ways to
include the well-index term:

- Add it afterwards. `Jutul.solve_adjoint_sensitivities(case, result.result,
  objective)`, with `result` from `simulate_reservoir`, returns one entry per
  model keyed by name. For a well, `dJ/dWI` per perforation is under
  `:WellIndices`, and the well indices are in
  `case.parameters[well][:WellIndices]`. A Peaceman well index is proportional
  to `K`, so the term in perforated cell `c` is `WI_c * dJ/dWI_c`. Map each
  perforation to its cell and check that the counts match.
- Differentiate through a setup function that builds the case from the
  permeability, using the optimization interface (`Jutul.DictParameters`,
  `free_optimization_parameter!`, `JutulDarcy.parameters_gradient_reservoir`).
  Well indices left at their defaults are then computed from the permeability,
  so the gradient includes the term directly.

The two routes should agree, so one can check the other. Include the term
unless neither route works. In that case, say clearly that the well indices
are held fixed, and do not call the gradient validated.

Check the length, finiteness and range of the gradient, and keep the mapping
from entries to cells.

## Checking the gradient

Build every perturbed simulation from a new case with the perturbed parameter,
so that transmissibilities and well indices are recomputed. A model or
parameter object from the base run, or a helper that reuses one, still holds
quantities derived from the unperturbed values. Use the same time stepping,
iteration limit and tolerances as the base run, so that all runs solve the
same discrete problem.

Use central differences in the reported parameterization. Component checks
should cover the largest entries, an entry close to zero and every perforated
cell. A directional check, with one random direction over all components,
tests the entries that were not checked one by one. Measure component errors
relative to the largest gradient component.

Repeat the checks for several perturbation sizes. The error should fall and
then level off, and the level reflects the solver tolerances. Estimate the
accuracy from how much the results change when the tolerances are tightened,
and judge the errors against that accuracy rather than a threshold chosen in
advance. Errors well above it mean that something is wrong, even when they look
small. Entries that differ by less than it cannot be ranked.

## Interpreting and reporting

Relate the important entries to the wells and flow paths, and look at the
whole field. A regional change acts through the sum of its cell sensitivities,
and regions of opposite sign cancel. The gradient is local, so a large change
needs a simulation to confirm it.

Report the objective and its sign, the parameterization, whether the well
indices are included, the checks with their perturbation sizes and errors, the
estimated accuracy, and the limitations. Treat a disagreement between the
adjoint and finite differences as something to investigate. Call the gradient
validated only when the component checks and the directional check agree
within the estimated accuracy. Otherwise report it as not validated and say
what was checked.
