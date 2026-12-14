# Dose-response fitting

This tutorial fits a Hill drug-response term to growth curves measured at several doses,
then fits sensitive-resistant cocultures, with each stage locking what the previous one
learned. The complete runnable version, with example data, is in
[`examples/dose_response/`](https://github.com/kadinelbak/GrowthParameterEstimation.jl/tree/main/examples/dose_response).

## Fit all doses together

One well at one constant dose only shows how much the drug slowed growth at that dose.
Many combinations of maximum effect, `ic50`, and Hill coefficient give that same slowdown,
so a fit to a single dose returns arbitrary `ic50` and Hill values, and at dose 0 the Hill
term is exactly zero. Estimate the dose response from all doses at once, with one shared
Hill curve, using [`fit`](@ref) and one [`FitCondition`](@ref) per well:

1. Untreated monoculture: fit growth (`r`, `K`) only.
2. All doses of that monoculture together, `r` and `K` locked: fit `emax`, `ic50`, and
   `hill`. Compare inhibition, kill, and combined models by BIC.
3. Repeat for the other cell line.
4. All cocultures (every ratio and dose) together, every monoculture value locked: fit
   only the interaction terms.

[`fit_model`](@ref) is for one curve at one exposure. It accepts the dose as a number,
an Exposure object such as `ConstantExposure(10.0)`, or a function of time.

## Data format

Long format: one row per well per time point.

| Column | Meaning |
| --- | --- |
| `time` | Time since seeding (days in the example; any unit, used consistently) |
| `count` | Measured cells (total for cocultures) |
| `error` | Measurement SD for that point; `fit` weights each point by `1/error^2`. Without this column every point gets `error = 1.0` (equal weights) and a warning |
| `dose` | Drug concentration, in the units you want IC50 reported in (nM here) |
| `culture_type` | `monoculture` or `coculture` |
| `population_type` | `sensitive`, `resistant`, or `mixed` |
| `ratio` | Seeding ratio sensitive:resistant, such as `75:25` |
| `initial_sensitive`, `initial_resistant` | Cells of each type seeded (coculture starting state) |
| `replicate` | Replicate number |

First rows of the example:

```csv
time,count,error,dose,culture_type,population_type,ratio,initial_sensitive,initial_resistant,replicate,cell_line,density
0.0,1959.0,148.0,0.0,monoculture,sensitive,100:0,2000.0,0.0,1,example,2000.0
0.5,2555.0,178.0,0.0,monoculture,sensitive,100:0,2000.0,0.0,1,example,2000.0
1.0,3627.0,231.0,0.0,monoculture,sensitive,100:0,2000.0,0.0,1,example,2000.0
```

If sensitive and resistant cells are counted separately in cocultures (for example with two fluorescent labels), fit both outputs with `run_joint_fit` (one dataset per `state_index`) instead: that data is far more informative than the total.

## Models

Each right-hand side takes a fifth argument, `exposure`; `exposure(t)` is the
concentration at time `t`. These are the models in `examples/dose_response/treated_models.jl`:

```julia
using GrowthParameterEstimation, OrdinaryDiffEq

hill_fraction(C, ic50, n) = C^n / (ic50^n + C^n + 1e-12)

# Hill inhibition of growth: dN/dt = r (1 - emax H(C)) N (1 - N/K)
function logistic_hill_inhibition!(du, u, p, t, exposure)
    r, K, emax, ic50, n = p
    N = max(u[1], 0.0)
    du[1] = r * (1 - emax * hill_fraction(max(exposure(t), 0.0), ic50, n)) * N * (1 - N / K)
end

INHIB = ModelSpec(
    name = "logistic_hill_inhibition", ode! = logistic_hill_inhibition!,
    param_names = [:r, :K, :emax, :ic50, :hill],
    bounds = [(0.01, 3.0), (1e3, 1e6), (0.0, 1.0), (0.1, 1000.0), (0.5, 10.0)],
    n_states = 1, observable = u -> u[1],
    base_growth_family = "logistic", default_solver = Tsit5(),
)
```

The example file also defines Hill kill (`dN/dt = r N (1 - N/K) - kmax H(C) N`), the two
combined, and a coculture competition model with Hill inhibition on each line whose
observable is the total `S + R`.

## Monoculture stages

```julia
using CSV, DataFrames
const GPE = GrowthParameterEstimation

df = CSV.read("example_dose_response_data.csv", DataFrame)
wells(sub) = build_conditions(DataFrame(sub);
                              condition_cols = [:culture_type, :ratio, :dose, :replicate])

sens = subset(df, :culture_type => ByRow(==("monoculture")),
                  :population_type => ByRow(==("sensitive")))

# Stage 1: growth from the 0 nM wells. The Hill parameters do nothing at dose 0, so fix
# them to any value.
g = GPE.Workflow.fit(INHIB, wells(subset(sens, :dose => ByRow(==(0.0))));
        shared_params = [:r, :K],
        fixed_params = Dict(:emax => 0.0, :ic50 => 1.0, :hill => 1.0),
        n_starts = 12, optimizer = :transformed)
r, K = g.best.params

# Stage 2: all doses together, r and K locked, one shared Hill curve.
h = GPE.Workflow.fit(INHIB, wells(sens);
        shared_params = [:emax, :ic50, :hill],
        fixed_params = Dict(:r => r, :K => K),
        n_starts = 12, maxiters = 2000, optimizer = :transformed)
emax, ic50, n_hill = h.best.params
h.best.bic   # compare with the same call on the kill and combined models
```

`build_conditions` gives each well `ConstantExposure(dose)` from its `dose` value, so
`fit` simulates every well at its own dose.

## Coculture stage

`build_conditions` starts each coculture well from `initial_sensitive` and
`initial_resistant`. Lock all monoculture values and fit only the interaction terms:

```julia
cc = wells(subset(df, :culture_type => ByRow(==("coculture"))))
fixed = Dict(:rS => rS, :KS => KS, :emaxS => emaxS, :ic50S => ic50S, :hillS => hillS,
             :rR => rR, :KR => KR, :emaxR => emaxR, :ic50R => ic50R, :hillR => hillR)
c = GPE.Workflow.fit(COCULT, cc; shared_params = [:alpha_SR, :alpha_RS],
                     fixed_params = fixed, n_starts = 12, optimizer = :transformed)
```

The registry's two-population drug models (`lotka_volterra_hill_competition`,
`lotka_volterra_hill_cooperation`, `sensitive_resistant`) use Hill kill and are usually
fitted with every parameter free; with total counts only, lock the monoculture values
first as above.

## What the example recovers

Truth: sensitive r 0.60/day, K 50,000, emax 0.90, IC50 9 nM, Hill 4; resistant the same but r 0.45/day and IC50 25 nM; coculture α_SR 1.2 and α_RS 0.8.

| Stage | Best model (BIC) | Fitted values |
| --- | --- | --- |
| Sensitive growth, 0 nM | logistic | r 0.603/day, K 49,000 |
| Sensitive, all doses | Hill inhibition (18.4); combined 23.6; emax = 1 23.6; kill 51.1 | emax 0.89, IC50 8.8 nM, Hill 3.7 |
| Resistant growth, 0 nM | logistic | r 0.456/day, K 46,000 |
| Resistant, all doses | Hill inhibition (13.4); emax = 1 15.7; kill 16.1; combined 18.6 | emax 0.06, IC50 9.3 nM, Hill 10 (at its bound) |
| Cocultures, all ratios and doses | competition (−114.2) vs no interaction (861.6) | α_SR 1.10, α_RS 0.78 |

Two lessons from this table:

- The combined model never wins when the data only show slower growth: its kill rate goes to 0 and it pays the BIC penalty for the extra parameter. Fit it, but expect it to win only if counts actually fall.
- The resistant line's true IC50 (25 nM) is above the top dose (13 nM). The fit then finds a different curve that looks the same between 0 and 13 nM, with Hill stuck at its upper bound. Any parameter sitting on a bound means the data cannot pin it. Report it as "IC50 above 13 nM", or fix emax = 1 (that gives IC50 34 nM here). With doses spanning only 7 to 13 nM, IC50 is identifiable only if it falls inside or near that range.

