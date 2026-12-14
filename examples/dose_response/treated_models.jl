# Shared model definitions for the treated-fit example.
# Every right-hand side takes a 5th argument, `exposure`, which GPE passes in;
# `exposure(t)` returns the drug concentration at time t (here: the well's dose in nM).
using GrowthParameterEstimation
using OrdinaryDiffEq

hill_fraction(C, ic50, n) = C^n / (ic50^n + C^n + 1e-12)   # 0 at C = 0, 0.5 at C = ic50, 1 at C >> ic50

# (1) Hill INHIBITION of growth: drug slows division, no extra death.
#     dN/dt = r (1 - emax*H(C)) N (1 - N/K)
function logistic_hill_inhibition!(du, u, p, t, exposure)
    r, K, emax, ic50, n = p
    N = max(u[1], 0.0); C = max(exposure(t), 0.0)
    du[1] = r * (1 - emax * hill_fraction(C, ic50, n)) * N * (1 - N / K)
end

# (2) Hill KILL: drug adds a death rate.
#     dN/dt = r N (1 - N/K) - kmax*H(C) N
function logistic_hill_kill!(du, u, p, t, exposure)
    r, K, kmax, ic50, n = p
    N = max(u[1], 0.0); C = max(exposure(t), 0.0)
    du[1] = r * N * (1 - N / K) - kmax * hill_fraction(C, ic50, n) * N
end

# (3) COMBINED: one Hill curve drives both slower growth and extra death.
#     dN/dt = r (1 - emax*H(C)) N (1 - N/K) - kmax*H(C) N
function logistic_hill_both!(du, u, p, t, exposure)
    r, K, emax, kmax, ic50, n = p
    N = max(u[1], 0.0); H = hill_fraction(max(exposure(t), 0.0), ic50, n)
    du[1] = r * (1 - emax * H) * N * (1 - N / K) - kmax * H * N
end

# (4) COCULTURE: Lotka-Volterra competition, each line keeps its own Hill inhibition.
#     The plate reader sees only the total, so the observable is S + R.
function coculture_hill_inhibition!(du, u, p, t, exposure)
    rS, KS, emaxS, ic50S, nS, rR, KR, emaxR, ic50R, nR, aSR, aRS = p
    S = max(u[1], 0.0); R = max(u[2], 0.0); C = max(exposure(t), 0.0)
    du[1] = rS * (1 - emaxS * hill_fraction(C, ic50S, nS)) * S * (1 - (S + aSR * R) / KS)
    du[2] = rR * (1 - emaxR * hill_fraction(C, ic50R, nR)) * R * (1 - (R + aRS * S) / KR)
end

const B_r    = (0.01, 3.0)      # per day
const B_K    = (1e3, 1e6)       # cells
const B_emax = (0.0, 1.0)       # fraction of growth removed at saturating dose
const B_kmax = (0.0, 3.0)       # per day
const B_ic50 = (0.1, 1000.0)    # nM, same units as the `dose` column
const B_n    = (0.5, 10.0)      # Hill coefficient

spec(name, f, pn, b; ns = 1, obs = u -> u[1]) = ModelSpec(
    name = name, ode! = f, param_names = pn, bounds = b, n_states = ns,
    observable = obs, base_growth_family = "logistic", default_solver = Tsit5())

const INHIB = spec("logistic_hill_inhibition", logistic_hill_inhibition!,
                   [:r, :K, :emax, :ic50, :hill], [B_r, B_K, B_emax, B_ic50, B_n])
const KILL  = spec("logistic_hill_kill", logistic_hill_kill!,
                   [:r, :K, :kmax, :ic50, :hill], [B_r, B_K, B_kmax, B_ic50, B_n])
const BOTH  = spec("logistic_hill_both", logistic_hill_both!,
                   [:r, :K, :emax, :kmax, :ic50, :hill], [B_r, B_K, B_emax, B_kmax, B_ic50, B_n])
const COCULT = spec("coculture_hill_inhibition", coculture_hill_inhibition!,
                   [:rS, :KS, :emaxS, :ic50S, :hillS, :rR, :KR, :emaxR, :ic50R, :hillR, :alpha_SR, :alpha_RS],
                   [B_r, B_K, B_emax, B_ic50, B_n, B_r, B_K, B_emax, B_ic50, B_n, (0.0, 5.0), (0.0, 5.0)];
                   ns = 2, obs = u -> u[1] + u[2])
