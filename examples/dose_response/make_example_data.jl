# Writes example_dose_response_data.csv: synthetic data for a typical dose-response design
# (0, 7, 10, 13 nM; sensitive and resistant monocultures; 75:25, 50:50, 25:75 cocultures;
# 3 replicates; counts every 12 h for 7 days). The true parameters are known, so the
# fit script can show whether it recovers them.
using GrowthParameterEstimation, CSV, DataFrames, Random
include(joinpath(@__DIR__, "treated_models.jl"))
const GPE = GrowthParameterEstimation
Random.seed!(2026)

times = collect(0.0:0.5:7.0)              # days
doses = [0.0, 7.0, 10.0, 13.0]            # nM
N0 = 2000.0                               # cells seeded per well
truthS = [0.60, 5.0e4, 0.90, 9.0, 4.0]    # r, K, emax, ic50 (nM), hill
truthR = [0.45, 5.0e4, 0.90, 25.0, 4.0]
alpha_SR, alpha_RS = 1.2, 0.8
designs = [("monoculture", "sensitive", 1.0), ("monoculture", "resistant", 0.0),
           ("coculture", "mixed", 0.75), ("coculture", "mixed", 0.50), ("coculture", "mixed", 0.25)]

rows = NamedTuple[]
for (ctype, pop, fS) in designs, dose in doses, rep in 1:3
    expo = ConstantExposure(dose)
    sim = if ctype == "monoculture"
        GPE.simulate(INHIB, times, pop == "sensitive" ? truthS : truthR;
                     u0 = [N0], exposure = expo)
    else
        GPE.simulate(COCULT, times, vcat(truthS, truthR, alpha_SR, alpha_RS);
                     u0 = [fS * N0, (1 - fS) * N0], exposure = expo)
    end
    for (i, t) in enumerate(times)
        y = sim.observed[i] * (1 + 0.05randn())
        push!(rows, (time = t, count = round(y), error = round(0.05 * y + 50), dose = dose,
                     culture_type = ctype, population_type = pop,
                     ratio = ctype == "monoculture" ? (pop == "sensitive" ? "100:0" : "0:100") :
                             "$(round(Int, 100fS)):$(round(Int, 100(1 - fS)))",
                     initial_sensitive = fS * N0, initial_resistant = (1 - fS) * N0,
                     replicate = rep, cell_line = "example", density = N0))
    end
end
df = DataFrame(rows)
CSV.write(joinpath(@__DIR__, "example_dose_response_data.csv"), df)
println("wrote ", nrow(df), " rows")
