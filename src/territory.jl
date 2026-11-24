# The integrated territory-occupancy and capture-recapture model of
# Badia-Boher, Schaub, Prommer & Kéry (2026, Methods Ecol. Evol. 17:3220).

"""
    TerritoryData(histories, occupancy; territory, years=1:size(occupancy, 2),
                  sites=nothing, site_years=nothing, survival=@formula(S ~ 1),
                  lifecycle=LifeCycle())

Everything the integrated model needs:

- `histories`: capture histories, individuals × years, coded as in `lifecycle`
  (for the default [`LifeCycle`](@ref): 1 marked as a nestling, 2 seen as a
  one-year-old, 3 seen breeding, 4 recovered dead, 5 not seen).
- `occupancy`: territory occupancy, territories × years (1 occupied, 0 empty,
  `missing` not surveyed).
- `territory`: for each individual, the territory (row of `occupancy`) where it
  was seen breeding, or `missing`.
- `survival`: the right-hand side gives breeder survival's covariates (logit
  scale). They are looked up in `sites` (one row per territory, in order, or with
  a `territory` column) and `site_years` (one row per territory and year, with
  `territory` and `year` columns, for covariates that change over time). The
  survival from year `t` to `t + 1` uses the covariates of year `t`.
"""
struct TerritoryData{L<:AbstractLifeCycle}
    histories::CaptureHistories
    lifecycle::L
    occupancy::Matrix{Union{Missing,Int}}
    years::Vector{Int}
    survival::FormulaTerm
    X::Matrix{Float64}            # (territory, interval) rows, territory fastest
    terms::Vector{String}
    grid::DataFrame               # the covariates behind X
end

nterritories(d::TerritoryData) = size(d.occupancy, 1)
nintervals(d::TerritoryData) = size(d.occupancy, 2) - 1

function TerritoryData(histories::AbstractMatrix, occupancy::AbstractMatrix; territory,
                       years=1:size(occupancy, 2), sites=nothing, site_years=nothing,
                       survival::FormulaTerm=@formula(S ~ 1), lifecycle::AbstractLifeCycle=LifeCycle())
    M, T = size(occupancy)
    size(histories, 2) == T || throw(DimensionMismatch("histories cover $(size(histories, 2)) years, occupancy $T"))
    length(years) == T || throw(DimensionMismatch("$(length(years)) years for $T occasions"))
    N = nstates(lifecycle)
    h = CaptureHistories(histories; territory, notseen=N)
    any(>(M), h.territory) && throw(ArgumentError("a territory index exceeds the $M territories"))
    z = Matrix{Union{Missing,Int}}([ismissing(v) ? missing : Int(v) for v in occupancy])
    all(v -> ismissing(v) || v in (0, 1), z) || throw(ArgumentError("occupancy must be 0, 1 or missing"))
    grid = _survival_grid(M, collect(Int, years), sites, site_years)
    X, terms = _design(survival, grid)
    return TerritoryData(h, lifecycle, z, collect(Int, years), survival, X, terms, grid)
end

function _survival_grid(M, years, sites, site_years)
    T = length(years)
    grid = DataFrame(territory=repeat(1:M, T - 1), year=repeat(years[1:T-1]; inner=M))
    if sites !== nothing
        st = DataFrame(Tables.columntable(sites))
        if !hasproperty(st, :territory)
            nrow(st) == M || throw(DimensionMismatch("sites has $(nrow(st)) rows for $M territories"))
            st.territory = 1:M
        end
        grid = leftjoin(grid, st; on=:territory)
    end
    if site_years !== nothing
        sy = DataFrame(Tables.columntable(site_years))
        (hasproperty(sy, :territory) && hasproperty(sy, :year)) ||
            throw(ArgumentError("site_years needs `territory` and `year` columns"))
        dup = intersect(setdiff(propertynames(sy), [:territory, :year]), propertynames(grid))
        grid = leftjoin(grid, select(sy, Not(dup)); on=[:territory, :year])
    end
    sort!(grid, [:year, :territory])
    return grid
end

function _design(f::FormulaTerm, grid::DataFrame)
    vars = [t.sym for t in StatsModels.terms(f.rhs) if t isa Term]
    for v in vars
        hasproperty(grid, v) || throw(ArgumentError("survival covariate `$v` is in neither `sites` nor `site_years`"))
        any(ismissing, grid[!, v]) && throw(ArgumentError("survival covariate `$v` is missing for some territory-years"))
    end
    t = DataFrame(__response__=zeros(nrow(grid)))
    for v in vars
        t[!, v] = disallowmissing(grid[!, v])
    end
    f2 = FormulaTerm(Term(:__response__), f.rhs)
    sf = apply_schema(f2, schema(f2, t), StatisticalModel)
    X = modelcols(sf.rhs, t)
    X = Matrix{Float64}(X isa AbstractVector ? reshape(X, :, 1) : X)
    names = coefnames(sf.rhs)
    return X, names isa AbstractString ? [names] : collect(String, names)
end

"""
    breeder_survival(data, β, ε=nothing) -> Matrix

Breeder survival of every territory (rows) over every interval (columns):
`logistic(X β + ε[t])`, with `ε` the year effects on the logit scale (or none).
"""
function breeder_survival(d::TerritoryData, β::AbstractVector, ε=nothing)
    η = reshape(d.X * β, nterritories(d), nintervals(d))
    return ε === nothing ? logistic.(η) : logistic.(η .+ permutedims(ε))
end

"""
    territory_loglik(data, pars; integrated=true, territories=nothing)

The joint log-likelihood of the integrated model at parameters `pars`, a
`NamedTuple` with

- `β` (breeder survival coefficients) and optionally `ε` (year effects, logit
  scale, one per interval);
- `s`, `p`, `r`: juvenile survival, detection and recovery (see
  [`LifeCycle`](@ref));
- `ψ1`, `γ` (one per interval) and optionally `κ` (default 1): first-year
  occupancy, colonization and the persistence scaling.

It is [`multistate_loglik`](@ref) plus, with `integrated`,
[`dynamic_occupancy_loglik`](@ref) with persistence
[`territory_persistence`](@ref)`(SB, γ, κ)`: the two data sets share the
territories' breeder survival `SB`. `territories` passes latent recruitment
sites through to `multistate_loglik`. Use it with `@addlogprob!` to build a
larger model around this one.
"""
function territory_loglik(d::TerritoryData, pars; integrated::Bool=true, territories=nothing)
    if d.lifecycle isa LifeCycle               # ForwardDiff: one adjoint for the whole likelihood
        r = _territory_dual(d, pars, integrated, territories)
        r === nothing || return r
    end
    SB = breeder_survival(d, pars.β, get(pars, :ε, nothing))
    θ = (; s=pars.s, p=pars.p, r=get(pars, :r, 0.0))
    ll = multistate_loglik(d.histories, d.lifecycle, θ, SB; territories)
    integrated || return ll
    φ = territory_persistence(SB, pars.γ, get(pars, :κ, 1))
    return ll + dynamic_occupancy_loglik(d.occupancy, pars.ψ1, φ, pars.γ)
end

struct _Options
    integrated::Bool
    kappa::Bool
    year_effects::Bool
    prior_sd::Float64
    sigma_max::Float64
    kappa_max::Float64
end

# Priors follow the authors' case-study code: Beta(1, 1) on probabilities,
# Normal(0, 4) on survival coefficients, Uniform(0, 5) on the year SD and
# Uniform(0, 10) on κ. Year effects are non-centred: ε = σ ε̃.
@model function _territory_model(d, o, np, npar, nint, latent, nunknown, M)
    β ~ filldist(Normal(0, o.prior_sd), np)
    s ~ filldist(Beta(1, 1), npar.s)
    p ~ filldist(Beta(1, 1), npar.p)
    if npar.r > 0
        r ~ Beta(1, 1)
    else
        r = 0.0
    end
    if o.year_effects
        σ ~ Uniform(0, o.sigma_max)
        ε̃ ~ filldist(Normal(0, 1), nint)
        ε = σ .* ε̃
    else
        ε = nothing
    end
    if o.integrated
        ψ1 ~ Beta(1, 1)
        γ ~ filldist(Beta(1, 1), nint)
        if o.kappa
            κ ~ Uniform(0, o.kappa_max)
        else
            κ = 1.0
        end
    else
        ψ1, γ, κ = 0.5, fill(0.5, nint), 1.0
    end
    if latent
        ρ ~ filldist(DiscreteUniform(1, M), nunknown)
        @addlogprob! territory_loglik(d, (; β, ε, s, p, r, ψ1, γ, κ); integrated=o.integrated,
                                      territories=_expand_sites(d, ρ))
    else
        @addlogprob! territory_loglik(d, (; β, ε, s, p, r, ψ1, γ, κ); integrated=o.integrated)
    end
end

_unknown(d::TerritoryData) = findall(i -> d.histories.territory[d.histories.group[i]] == 0, 1:d.histories.nindividuals)

# latent sites of the unknown individuals -> a territory for every individual
function _expand_sites(d::TerritoryData, ρ)
    t = zeros(Int, d.histories.nindividuals)
    t[_unknown(d)] .= ρ
    return t
end

function _options(; integrated=true, kappa=true, year_effects=true, prior_sd=4.0, sigma_max=5.0, kappa_max=10.0)
    return _Options(integrated, kappa && integrated, year_effects, prior_sd, sigma_max, kappa_max)
end

"""
    territory_model(data::TerritoryData; integrated=true, kappa=true, year_effects=true,
                    prior_sd=4, sigma_max=5, kappa_max=10)

The integrated model as a PracticalBayes model, with the unknown recruitment
territories summed out: sample it with NUTS. Parameters: `β`, `σ` and `ε̃`
(standardised year effects, `ε = σ ε̃`), `s`, `p`, `r`, and with `integrated`
`ψ1`, `γ` and `κ`. `integrated=false` drops the occupancy data (a
capture-recapture-only model), `kappa=false` fixes κ = 1, and
`year_effects=false` drops the year effects.

```julia
chn = sample(territory_model(data), NUTS(0.8), 1000)
```
"""
function territory_model(d::TerritoryData; kw...)
    o = _options(; kw...)
    np = length(d.terms)
    return _territory_model(d, o, np, lifecycle_parameters(d.lifecycle), nintervals(d), false, 0, nterritories(d))
end

"""
    RecruitmentSites(data::TerritoryData; integrated=true)

A Gibbs kernel for the latent recruitment territories `ρ` of the individuals
never seen breeding: each is drawn exactly from its full conditional (see
[`recruitment_probabilities`](@ref)) given the other parameters. This is how the
authors' NIMBLE code handles them; [`territory_model`](@ref) sums them out
instead.
"""
struct RecruitmentSites <: AbstractGibbsKernel
    data::TerritoryData
end

function PracticalBayes.gibbs_step(rng, k::RecruitmentSites, names, c::ModelConditional)
    names == (:ρ,) || error("RecruitmentSites owns block :ρ, got $names")
    d, v = k.data, c.values
    ε = hasproperty(v, :σ) ? v.σ .* v.ε̃ : nothing
    SB = breeder_survival(d, v.β, ε)
    θ = (; s=v.s, p=v.p, r=hasproperty(v, :r) ? v.r : 0.0)
    P = recruitment_probabilities(d.histories, d.lifecycle, θ, SB)
    ρ = map(_unknown(d)) do i
        w = view(P, i, :)
        u, acc = rand(rng), 0.0
        for s in eachindex(w)
            acc += w[s]
            u <= acc && return s
        end
        return length(w)
    end
    return (; ρ)
end

"""
    territory_gibbs(data::TerritoryData; kw...) -> (model, sampler)

The integrated model with the recruitment territories of individuals never seen
breeding as latent parameters `ρ`, and a PracticalBayes `Gibbs` sampler:
[`RecruitmentSites`](@ref) for `ρ` and NUTS for everything else. Keywords as for
[`territory_model`](@ref). Add or swap blocks to extend it.

```julia
model, spl = territory_gibbs(data)
chn = sample(model, spl, 2000; n_adapts=1000, discard_initial=1000)
```
"""
function territory_gibbs(d::TerritoryData; kw...)
    o = _options(; kw...)
    npar = lifecycle_parameters(d.lifecycle)
    model = _territory_model(d, o, length(d.terms), npar, nintervals(d), true, length(_unknown(d)), nterritories(d))
    cont = Symbol[:β, :s, :p]
    npar.r > 0 && push!(cont, :r)
    o.year_effects && append!(cont, (:σ, :ε̃))
    o.integrated && append!(cont, (:ψ1, :γ))
    o.kappa && push!(cont, :κ)
    spl = Gibbs(Tuple(cont) => NUTS(0.8), :ρ => RecruitmentSites(d))
    return model, spl
end
