using IntegratedPopulationModels
using IntegratedPopulationModels: propagate, pullback, emission, nstates, nterritories
using Test, StableRNGs, ForwardDiff, Statistics, DataFrames
using Distributions: Categorical, Bernoulli
using LogExpFunctions: logistic, logit
using StaticArrays: SVector
import HiddenMarkovModels as HMMs

# --- helpers -----------------------------------------------------------------

# the transition matrix Ψ[k, j] = P(j at t+1 | k at t), from `propagate`
function transition_matrix(lc, θ, sb)
    N = nstates(lc)
    reduce(vcat, (permutedims(Vector(propagate(lc, θ, sb, SVector{N}(ntuple(j -> float(j == k), N))))) for k in 1:N))
end
emission_matrix(lc, θ) = reduce(hcat, (Vector(emission(lc, θ, c)) for c in 1:nstates(lc)))   # [state, code]

# P(codes[2:end] | state codes[1] at the first occasion), by enumerating every path
function brute_force(lc, θ, sbs, codes)
    N = nstates(lc)
    Ψs = [transition_matrix(lc, θ, sb) for sb in sbs]
    Ω = emission_matrix(lc, θ)
    total = 0.0
    for path in Iterators.product(ntuple(_ -> 1:N, length(codes) - 1)...)
        p, prev = 1.0, codes[1]
        for (j, x) in enumerate(path)
            p *= Ψs[j][prev, x] * Ω[x, codes[j+1]]
            prev = x
        end
        total += p
    end
    return total
end

# data simulated from the model itself: dynamic occupancy plus individuals
# ringed as nestlings at random territories (known only if seen breeding)
function simulate(rng; M=60, T=14, n=400, β=[1.2, 0.6], σ=0.3, γ0=0.25, ψ1=0.4, κ=1.0,
                  θ=(s=[0.35], p=[0.25, 0.7], r=0.15), lc=LifeCycle())
    x = randn(rng, M)
    ε = σ .* randn(rng, T - 1)
    SB = [logistic(β[1] + β[2] * x[s] + ε[t]) for s in 1:M, t in 1:T-1]
    γ = fill(γ0, T - 1)
    φ = territory_persistence(SB, γ, κ)
    z = zeros(Int, M, T)
    for s in 1:M
        z[s, 1] = rand(rng) < ψ1
        for t in 2:T
            z[s, t] = rand(rng) < (z[s, t-1] == 1 ? φ[s, t-1] : γ[t-1])
        end
    end
    N = nstates(lc)
    Ω = emission_matrix(lc, θ)
    y = fill(N, n, T)
    terr = Vector{Union{Missing,Int}}(missing, n)
    for i in 1:n
        f, s = rand(rng, 1:T-1), rand(rng, 1:M)
        y[i, f], state = 1, 1
        for t in f+1:T
            state = rand(rng, Categorical(transition_matrix(lc, θ, SB[s, t-1])[state, :]))
            y[i, t] = rand(rng, Categorical(Ω[state, :]))
            y[i, t] == lc.first_breeding_age + 1 && (terr[i] = s)
        end
    end
    sites = DataFrame(territory=1:M, x=x)
    return (; y, z, terr, sites, SB, ε)
end

const REF = Dict(split(l)[1] => parse(Float64, split(l)[2])
                 for l in eachline(joinpath(@__DIR__, "reference_loglik.txt")))

# --- tests -------------------------------------------------------------------

@testset "IntegratedPopulationModels" begin

@testset "life cycle" begin
    for lc in (LifeCycle(), LifeCycle(first_breeding_age=1), LifeCycle(first_breeding_age=3, juvenile_classes=2),
               LifeCycle(recoveries=false))
        np = lifecycle_parameters(lc)
        θ = (s=[0.3 + 0.1k for k in 1:np.s], p=[0.2 + 0.3k for k in 1:np.p], r=0.3)
        Ψ = transition_matrix(lc, θ, 0.8)
        @test all(≈(1), sum(Ψ; dims=2))
        @test all(≈(1), sum(emission_matrix(lc, θ); dims=2))
        v = SVector{nstates(lc)}(rand(StableRNG(1), nstates(lc)))
        @test Vector(pullback(lc, θ, 0.8, v)) ≈ Ψ * Vector(v)
    end
    @test_throws ArgumentError LifeCycle(first_breeding_age=0)
    @test_throws ArgumentError LifeCycle(first_breeding_age=2, juvenile_classes=3)
    @test nstates(LifeCycle()) == 5
end

@testset "multistate likelihood" begin
    lc = LifeCycle()
    θ = (s=[0.4], p=[0.3, 0.6], r=0.2)
    T = 7
    SB = [0.6 + 0.05s + 0.02t for s in 1:3, t in 1:T-1]
    hist = [5 1 5 3 3 5 5;
            1 5 5 3 5 4 5;
            1 2 5 5 5 5 5;
            5 5 5 5 1 5 5;
            1 5 5 5 5 5 5]
    # each history at a known territory: forward + χ against brute force
    for i in axes(hist, 1), s in 1:3
        h = CaptureHistories(hist[i:i, :]; territory=[s])
        f = findfirst(!=(5), hist[i, :])
        @test multistate_loglik(h, lc, θ, SB) ≈ log(brute_force(lc, θ, SB[s, f:end], hist[i, f:end]))
    end
    # unknown territory: the uniform average over territories
    h = CaptureHistories(hist)
    manual = sum(log(mean(exp(multistate_loglik(CaptureHistories(hist[i:i, :]; territory=[s]), lc, θ, SB)) for s in 1:3))
                 for i in axes(hist, 1))
    @test multistate_loglik(h, lc, θ, SB) ≈ manual
    # pooling: duplicated rows count twice
    h2 = CaptureHistories(vcat(hist, hist))
    @test IntegratedPopulationModels.npooled(h2) == size(hist, 1)
    @test multistate_loglik(h2, lc, θ, SB) ≈ 2manual
    # latent territories give the known-territory likelihood
    sites = [2, 3, 1, 1, 2]
    @test multistate_loglik(h, lc, θ, SB; territories=sites) ≈
          sum(multistate_loglik(CaptureHistories(hist[i:i, :]; territory=[sites[i]]), lc, θ, SB) for i in 1:5)
    # recruitment probabilities are the normalised per-territory likelihoods
    P = recruitment_probabilities(h, lc, θ, SB)
    @test all(≈(1), sum(P; dims=2))
    @test_throws ArgumentError CaptureHistories([5 5 5])
    @test_throws DimensionMismatch multistate_loglik(h, lc, θ, SB[:, 1:end-1])
end

@testset "agrees with HiddenMarkovModels.jl" begin
    lc = LifeCycle()
    θ = (s=[0.4], p=[0.3, 0.6], r=0.2)
    sb = 0.75
    Ψ, Ω = transition_matrix(lc, θ, sb), emission_matrix(lc, θ)
    T = 9
    for codes in ([1, 5, 3, 3, 5, 3, 4, 5, 5], [1, 2, 5, 5, 5, 5, 5, 5, 5], [1, 5, 5, 5, 5, 5, 5, 5, 5])
        # HiddenMarkovModels emits at its first step: start one transition after marking
        init = Ψ[codes[1], :]
        hmm = HMMs.HMM(init, Ψ, [Categorical(Ω[k, :]) for k in 1:nstates(lc)])
        h = CaptureHistories(permutedims(codes); territory=[1])
        @test multistate_loglik(h, lc, θ, fill(sb, 1, T - 1)) ≈ HMMs.logdensityof(hmm, codes[2:end])
    end
end

@testset "dynamic occupancy" begin
    ψ1, γ = 0.3, [0.2, 0.25, 0.1, 0.3]
    SB = [0.7 0.75 0.8 0.7; 0.6 0.65 0.6 0.7]
    φ = territory_persistence(SB, γ, 1.5)
    @test territory_persistence(0.7, 0.2) ≈ 0.7 + 0.3 * 0.2
    @test territory_persistence(SB, γ)[2, 3] ≈ SB[2, 3] + (1 - SB[2, 3]) * γ[3]
    @test logit(φ[1, 2]) ≈ logit(SB[1, 2] + (1 - SB[1, 2]) * γ[2]) + log(1.5)
    z = Union{Missing,Int}[1 missing 0 missing 1; 0 1 missing missing 0]
    # brute force over the missing entries
    function full(zc)
        ll = 0.0
        for s in axes(zc, 1)
            ll += log(zc[s, 1] == 1 ? ψ1 : 1 - ψ1)
            for t in 2:size(zc, 2)
                q = zc[s, t-1] == 1 ? φ[s, t-1] : γ[t-1]
                ll += log(zc[s, t] == 1 ? q : 1 - q)
            end
        end
        return ll
    end
    miss = findall(ismissing, z)
    total = 0.0
    for fill_ in Iterators.product(ntuple(_ -> 0:1, length(miss))...)
        zc = coalesce.(z, 0)
        for (k, I) in enumerate(miss)
            zc[I] = fill_[k]
        end
        total += exp(full(zc))
    end
    @test dynamic_occupancy_loglik(z, ψ1, φ, γ) ≈ log(total)
    @test dynamic_occupancy_loglik(coalesce.(z, 1), ψ1, φ, γ) ≈ full(coalesce.(z, 1))
end

@testset "peregrines: parity with the authors' likelihood" begin
    data = peregrines()
    @test size(data.histories) == (893, 28)
    @test size(data.occupancy) == (146, 28)
    @test count(!ismissing, data.territory) == 43
    d = TerritoryData(data.histories, data.occupancy; data.territory, data.years,
                      sites=data.territories, site_years=data.territory_years,
                      survival=@formula(S ~ eagle_owl + arable_z))
    @test d.terms == ["(Intercept)", "eagle_owl", "arable_z"]
    T = 28
    pars = (β=[1.2, -0.3, 0.1], ε=collect(range(-0.2, 0.2; length=T - 1)), s=[0.4], p=[0.3, 0.6], r=0.2,
            ψ1=0.1, γ=collect(range(0.05, 0.3; length=T - 1)), κ=2.0)
    # reference: the authors' NIMBLE likelihood (dmslik3) ported to plain R, test/reference.R
    cmr = territory_loglik(d, pars; integrated=false)
    @test cmr ≈ REF["cmr"] rtol = 1e-9
    @test territory_loglik(d, pars) - cmr ≈ REF["occupancy"] rtol = 1e-9
    # differentiable, and the gradient matches finite differences
    g = ForwardDiff.gradient(b -> territory_loglik(d, merge(pars, (; β=b))), pars.β)
    h = 1e-6
    fd = [(territory_loglik(d, merge(pars, (; β=pars.β .+ h .* (1:3 .== k)))) -
           territory_loglik(d, merge(pars, (; β=pars.β .- h .* (1:3 .== k))))) / 2h for k in 1:3]
    @test g ≈ fd rtol = 1e-5
    gκ = ForwardDiff.derivative(κ -> territory_loglik(d, merge(pars, (; κ))), 2.0)
    @test isfinite(gκ)
    # displays: plain text without colour, coloured with
    s = sprint(show, MIME"text/plain"(), d)
    @test occursin("146 territories × 28 years", s) && !occursin('\e', s)
    @test occursin('\e', sprint(show, MIME"text/plain"(), d; context=:color => true))
    @test occursin("breeder", sprint(show, MIME"text/plain"(), LifeCycle()))
    @test occursin("850 unknown", sprint(show, MIME"text/plain"(), d.histories))
end

@testset "data checks" begin
    sim = simulate(StableRNG(3); M=10, T=6, n=30)
    @test_throws ArgumentError TerritoryData(sim.y, sim.z; territory=sim.terr, survival=@formula(S ~ x))
    @test_throws DimensionMismatch TerritoryData(sim.y[:, 1:5], sim.z; territory=sim.terr)
    z = copy(sim.z); z[1, 1] = 2
    @test_throws ArgumentError TerritoryData(sim.y, z; territory=sim.terr)
    d = TerritoryData(sim.y, sim.z; territory=sim.terr, sites=sim.sites, survival=@formula(S ~ x))
    @test size(d.X) == (10 * 5, 2)
    @test breeder_survival(d, [1.2, 0.6]) ≈ logistic.(1.2 .+ 0.6 .* sim.sites.x) * ones(1, 5)
end

# MCMC: recovery of simulated values. Slow; run with IPM_MCMC_TESTS=true (on Athena).
if get(ENV, "IPM_MCMC_TESTS", "false") == "true"
    @testset "recovers simulated values" begin
        sim = simulate(StableRNG(11); M=80, T=15, n=600)
        fit = territory_survival(sim.y, sim.z; territory=sim.terr, sites=sim.sites,
                                 survival=@formula(S ~ x), draws=500, warmup=500, chains=2, rng=StableRNG(12))
        tab = coeftable(fit; level=0.99)   # 5 checks at 99%: ~5% chance of a false failure
        row(n) = tab[tab.parameter .== n, :][1, :]
        for (n, v) in (("β: (Intercept)", 1.2), ("β: x", 0.6), ("κ", 1.0), ("survival, age 0", 0.35),
                       ("detection, breeders", 0.7))
            @test row(n).lower < v < row(n).upper
        end
        @test maximum(tab.rhat) < 1.05
        cmr = territory_survival(sim.y, sim.z; territory=sim.terr, sites=sim.sites, integrated=false,
                                 survival=@formula(S ~ x), draws=500, warmup=500, chains=2, rng=StableRNG(13))
        gain = precision_gain(fit, cmr)
        @test only(gain[gain.parameter .== "β: x", :gain]) > 0
        @test nrow(annual_survival(fit)) == 14
        @test nrow(site_survival(fit)) == 80
        @test nrow(colonization(fit)) == 14
        p = predict_survival(fit, (x=[-1.0, 1.0],))
        @test p.mean[2] > p.mean[1]
        s = sprint(show, MIME"text/plain"(), fit)
        @test occursin("Breeder survival", s) && occursin("Rhat", s)
        # the Gibbs version with latent recruitment territories agrees
        gfit = territory_survival(sim.y, sim.z; territory=sim.terr, sites=sim.sites, method=:gibbs,
                                  survival=@formula(S ~ x), draws=500, warmup=500, chains=2, rng=StableRNG(14))
        gt = coeftable(gfit; level=0.99)
        @test only(gt[gt.parameter .== "β: x", :lower]) < 0.6 < only(gt[gt.parameter .== "β: x", :upper])
        @test abs(only(gt[gt.parameter .== "β: (Intercept)", :mean]) - row("β: (Intercept)").mean) < 0.3
    end
end

end
