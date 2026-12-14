# Fit Hill-type drug models to dose-response growth curves with GrowthParameterEstimation.jl.
#
# Run from this folder after make_example_data.jl:
#     julia --project=<env with GrowthParameterEstimation, CSV, DataFrames, OrdinaryDiffEq> fit_dose_response.jl
#
# The plan, stage by stage (each stage locks what the previous one learned):
#   1. Untreated (0 nM) monoculture  -> r, K for that line.
#   2. ALL doses of that monoculture at once, r and K locked -> one shared emax, ic50, hill.
#      Compare inhibition vs kill vs combined by BIC.
#   3. Repeat 1-2 for the other line.
#   4. Cocultures (all ratios and doses at once), every monoculture value locked
#      -> only the interaction terms alpha_SR and alpha_RS are fitted.
using GrowthParameterEstimation, CSV, DataFrames, Printf
include(joinpath(@__DIR__, "treated_models.jl"))
const GPE = GrowthParameterEstimation

df = CSV.read(joinpath(@__DIR__, "example_dose_response_data.csv"), DataFrame)

# One FitCondition per well (dose x ratio x replicate). build_conditions puts each well's
# dose into its condition as ConstantExposure(dose), and starts coculture wells from
# initial_sensitive and initial_resistant.
make_conditions(sub) = build_conditions(DataFrame(sub);
    condition_cols = [:culture_type, :ratio, :dose, :replicate])

# Joint fit: every parameter not in `fixed` is shared by all wells.
function joint_fit(spec, conds; fixed = Dict{Symbol,Float64}(), n_starts = 12)
    free = [p for p in spec.param_names if !haskey(fixed, p)]
    res = GPE.Workflow.fit(spec, conds; shared_params = free, fixed_params = fixed,
                           n_starts = n_starts, maxiters = 2000, optimizer = :transformed)
    vals = Dict(zip(free, res.best.params))
    return (res = res, vals = merge(vals, fixed), bic = res.best.bic, k = length(free))
end

show_fit(label, f, keys) = println(rpad(label, 34), @sprintf("BIC %8.1f  k=%d  ", f.bic, f.k),
                                   join(["$(k)=$(@sprintf("%.3g", f.vals[k]))" for k in keys], "  "))

mono(pop) = subset(df, :culture_type => ByRow(==("monoculture")), :population_type => ByRow(==(pop)))

locked = Dict{String,Dict{Symbol,Float64}}()
for pop in ("sensitive", "resistant")
    println("\n=== $pop monoculture ===")
    d = mono(pop)

    # Stage 1: growth only, 0 nM wells. At C = 0 the Hill term is exactly 0, so emax,
    # ic50, and hill carry no information here; fix them to anything.
    ctrl = make_conditions(subset(d, :dose => ByRow(==(0.0))))
    g = joint_fit(INHIB, ctrl; fixed = Dict(:emax => 0.0, :ic50 => 1.0, :hill => 1.0))
    show_fit("stage 1 growth (0 nM)", g, [:r, :K])
    rK = Dict(:r => g.vals[:r], :K => g.vals[:K])

    # Stage 2: all four doses together, r and K locked.
    allw = make_conditions(d)
    fits = Dict(
        "Hill inhibition"       => joint_fit(INHIB, allw; fixed = rK),
        "Hill kill"             => joint_fit(KILL,  allw; fixed = rK),
        "inhibition + kill"     => joint_fit(BOTH,  allw; fixed = rK),
        "inhibition, emax = 1"  => joint_fit(INHIB, allw; fixed = merge(rK, Dict(:emax => 1.0))),
    )
    keysets = Dict("Hill inhibition" => [:emax, :ic50, :hill], "Hill kill" => [:kmax, :ic50, :hill],
                   "inhibition + kill" => [:emax, :kmax, :ic50, :hill], "inhibition, emax = 1" => [:ic50, :hill])
    best_bic = minimum(f.bic for f in values(fits))
    for (lab, f) in sort(collect(fits), by = x -> x[2].bic)
        show_fit("stage 2 " * lab * (f.bic - best_bic < 2 ? " *" : ""), f, keysets[lab])
    end
    println("(* = within 2 BIC of the best; pick the one with the fewest parameters among them)")
    locked[pop] = fits["Hill inhibition"].vals
end

println("\n=== cocultures (75:25, 50:50, 25:75), all monoculture values locked ===")
S, R = locked["sensitive"], locked["resistant"]
fixedC = Dict(:rS => S[:r], :KS => S[:K], :emaxS => S[:emax], :ic50S => S[:ic50], :hillS => S[:hill],
              :rR => R[:r], :KR => R[:K], :emaxR => R[:emax], :ic50R => R[:ic50], :hillR => R[:hill])
cc = make_conditions(subset(df, :culture_type => ByRow(==("coculture"))))
cfit = joint_fit(COCULT, cc; fixed = fixedC)
show_fit("coculture competition", cfit, [:alpha_SR, :alpha_RS])
# Null comparison: no interaction (alpha = 0), nothing fitted, so compute its BIC directly.
function locked_bic(spec, conds, fixed)
    p = [fixed[n] for n in spec.param_names]
    sse = sum(sum(((c.count .- GPE.simulate(spec, c.time, p; u0 = c.u0, exposure = c.exposure).observed) ./ c.error) .^ 2)
              for c in conds)
    n = sum(length(c.time) for c in conds)
    return n * log(sse / n)              # k = 0
end
println(rpad("no interaction (alpha = 0)", 34),
        @sprintf("BIC %8.1f  k=0", locked_bic(COCULT, cc, merge(fixedC, Dict(:alpha_SR => 0.0, :alpha_RS => 0.0)))))
println("\nTruth used to make the example data: sensitive r=0.60 K=5e4 emax=0.90 ic50=9 nM hill=4; ",
        "resistant r=0.45 K=5e4 emax=0.90 ic50=25 nM hill=4; alpha_SR=1.2 alpha_RS=0.8")
