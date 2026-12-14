# Dose-response example

Synthetic growth curves for a typical drug design: 0, 7, 10, and 13 nM; sensitive and
resistant monocultures; 75:25, 50:50, and 25:75 cocultures; 3 replicates; counts every
12 h for 7 days. The true parameters are known, so the fit can be checked against them.

| File | What it is |
| --- | --- |
| `example_dose_response_data.csv` | The data, in the long format the package expects (one row per well per time point). |
| `treated_models.jl` | Model definitions: Hill inhibition, Hill kill, inhibition + kill, and a coculture competition model with Hill inhibition on each line. |
| `fit_dose_response.jl` | Staged fit: growth at 0 nM, then all doses jointly, then cocultures, with a BIC comparison. About 45 s. |
| `make_example_data.jl` | Regenerates the CSV. |

Run it from an environment with GrowthParameterEstimation, CSV, DataFrames, and
OrdinaryDiffEq:

```
julia --project=<env> examples/dose_response/fit_dose_response.jl
```

The walk-through is the "Dose-response fitting" page of the documentation
(`docs/src/tutorial/dose_response.md`).
