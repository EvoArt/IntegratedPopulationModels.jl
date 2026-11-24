# One-call fitting of the integrated territory model, and its summaries.

"""
    TerritoryFit

The result of [`territory_survival`](@ref): the data, the PracticalBayes chain
and the posterior draws. `fit[:κ]` returns the draws of one parameter (a vector,
or parameters × draws for vector parameters; `fit[:ε]` gives the year effects
on the logit scale). Summarise it with [`coeftable`](@ref),
[`annual_survival`](@ref), [`predict_survival`](@ref), [`site_survival`](@ref),
[`colonization`](@ref) and [`precision_gain`](@ref).
"""
struct TerritoryFit{D<:TerritoryData}
    data::D
    chain::Any
    method::Symbol
    nchains::Int
    options::_Options
    draws::Dict{Symbol,Matrix{Float64}}
end

ndraws(f::TerritoryFit) = size(f.draws[:β], 2)

function Base.getindex(f::TerritoryFit, name::Symbol)
    haskey(f.draws, name) || throw(KeyError(name))
    M = f.draws[name]
    return size(M, 1) == 1 && name in (:σ, :κ, :r, :ψ1) ? vec(M) : M
end

"""
    territory_survival(histories, occupancy; territory, years, sites, site_years,
                       survival=@formula(S ~ 1), lifecycle=LifeCycle(),
                       integrated=true, kappa=true, year_effects=true,
                       method=:nuts, draws=1000, warmup=1000, chains=4,
                       rng=Random.default_rng(), progress=false, adtype=AutoForwardDiff())

Fit the integrated model of territory occupancy and capture-recapture data of
Badia-Boher et al. (2026) and return a [`TerritoryFit`](@ref). The data
arguments are those of [`TerritoryData`](@ref), which can also be passed
directly in place of `histories` and `occupancy`.

Breeder survival varies among territories with the covariates in `survival`
and among years with random effects (`year_effects`). It drives both the
survival of marked breeders and the persistence of occupied territories,
`logit φ = logit(SB + (1 - SB)γ) + log κ`, so the occupancy of unmarked
territories informs survival too. `integrated=false` fits the capture-recapture
data alone, for comparison; `kappa=false` fixes κ = 1.

- `method = :nuts` sums out the unknown recruitment territories of individuals
  never seen breeding ([`territory_model`](@ref)); `:gibbs` samples them
  ([`territory_gibbs`](@ref)), as the authors' NIMBLE code does.
- `chains` run in parallel when Julia has several threads (`julia -t auto`).
"""
function territory_survival(histories::AbstractMatrix, occupancy::AbstractMatrix;
                            territory, years=1:size(occupancy, 2), sites=nothing, site_years=nothing,
                            survival::FormulaTerm=@formula(S ~ 1), lifecycle::AbstractLifeCycle=LifeCycle(), kw...)
    d = TerritoryData(histories, occupancy; territory, years, sites, site_years, survival, lifecycle)
    return territory_survival(d; kw...)
end

function territory_survival(d::TerritoryData; integrated::Bool=true, kappa::Bool=true, year_effects::Bool=true,
                            prior_sd::Real=4.0, method::Symbol=:nuts, draws::Integer=1000, warmup::Integer=1000,
                            chains::Integer=4, rng::AbstractRNG=Random.default_rng(), progress::Bool=false,
                            adtype=AutoForwardDiff())
    mkw = (; integrated, kappa, year_effects, prior_sd=Float64(prior_sd))
    o = _options(; mkw...)
    init = year_effects ? (; σ=0.5, ε̃=zeros(nintervals(d))) : NamedTuple()
    if method === :nuts
        model, spl, skw = territory_model(d; mkw...), NUTS(0.8), (; n_adapts=warmup)
    elseif method === :gibbs
        (model, spl), skw = territory_gibbs(d; mkw...), (; n_adapts=warmup, discard_initial=warmup)
    else
        throw(ArgumentError("method must be :nuts or :gibbs, got :$method"))
    end
    chn = chains == 1 ? sample(rng, model, spl, draws; progress, init, adtype, skw...) :
          sample(rng, model, spl, Threads.nthreads() > 1 ? MCMCThreads() : MCMCSerial(), draws, chains;
                 progress, init, adtype, skw...)
    return TerritoryFit(d, chn, method, chains, o, _collect_draws(chn, o, d))
end

function _collect_draws(chn, o::_Options, d::TerritoryData)
    out = Dict{Symbol,Matrix{Float64}}()
    grab(name) = (v = vec(chn[name]); first(v) isa AbstractVector ?
                  reduce(hcat, (Float64.(x) for x in v)) : permutedims(Float64.(v)))
    names = [:β, :s, :p]
    lifecycle_parameters(d.lifecycle).r > 0 && push!(names, :r)
    o.year_effects && append!(names, (:σ, :ε̃))
    o.integrated && append!(names, (:ψ1, :γ))
    o.kappa && push!(names, :κ)
    for n in names
        out[n] = grab(n)
    end
    o.year_effects && (out[:ε] = out[:σ] .* out[:ε̃])
    return out
end

_summary(x; level=0.95) = (mean=mean(x), sd=std(x), lower=quantile(x, (1 - level) / 2), upper=quantile(x, (1 + level) / 2))

"""
    coeftable(fit; level=0.95) -> DataFrame

Posterior mean, standard deviation, central interval, R̂ and bulk and tail
effective sample sizes of every parameter:
breeder survival coefficients `β` (logit scale), the year-effect SD `σ`, `κ`,
juvenile survival, detection, recovery and first-year occupancy `ψ1`.
"""
function coeftable(f::TerritoryFit; level=0.95)
    d, o = f.data, f.options
    rows = NamedTuple[]
    function add(name, x)
        dg = _diag(collect(Float64, x), f.nchains)
        push!(rows, (; parameter=name, _summary(x; level)..., rhat=dg.rhat, ess_bulk=dg.bulk, ess_tail=dg.tail))
    end
    for (k, t) in enumerate(d.terms)
        add("β: " * t, view(f.draws[:β], k, :))
    end
    o.year_effects && add("σ (year)", f[:σ])
    o.kappa && add("κ", f[:κ])
    lc = d.lifecycle
    for k in axes(f.draws[:s], 1)
        add(lc isa LifeCycle ? "survival, age $(k - 1)" : "s[$k]", view(f.draws[:s], k, :))
    end
    P = f.draws[:p]
    if size(P, 1) == 2
        add("detection, non-breeders", view(P, 1, :)); add("detection, breeders", view(P, 2, :))
    else
        for k in axes(P, 1)
            add(size(P, 1) == 1 ? "detection" : "p[$k]", view(P, k, :))
        end
    end
    haskey(f.draws, :r) && add("recovery", f[:r])
    o.integrated && add("ψ1", f[:ψ1])
    return DataFrame(rows)
end

# survival design rows for new covariate values, with the fitted schema
function _newdesign(f::TerritoryFit, newdata)
    d = f.data
    nt = DataFrame(Tables.columntable(newdata))
    vars = [t.sym for t in StatsModels.terms(d.survival.rhs) if t isa Term]
    t = DataFrame(__response__=zeros(nrow(d.grid)))
    for v in vars
        t[!, v] = disallowmissing(d.grid[!, v])
    end
    f2 = FormulaTerm(Term(:__response__), d.survival.rhs)
    sf = apply_schema(f2, schema(f2, t), StatisticalModel)
    nt.__response__ = zeros(nrow(nt))
    X = modelcols(sf.rhs, nt)
    return Matrix{Float64}(X isa AbstractVector ? reshape(X, :, 1) : X)
end

_band(L; level=0.95) = (mean=vec(mean(L; dims=2)),
                        lower=[quantile(r, (1 - level) / 2) for r in eachrow(L)],
                        upper=[quantile(r, (1 + level) / 2) for r in eachrow(L)])

"""
    predict_survival(fit, newdata; level=0.95) -> DataFrame

Breeder survival at the covariate values in each row of `newdata` (a table with
the columns the survival formula uses), in an average year (year effect 0):
`newdata` with `mean`, `lower` and `upper` columns added.

```julia
predict_survival(fit, (eagle_owl=[0, 1], arable_z=[0, 0]))
```
"""
function predict_survival(f::TerritoryFit, newdata; level=0.95)
    X = _newdesign(f, newdata)
    b = _band(logistic.(X * f.draws[:β]); level)
    out = DataFrame(Tables.columntable(newdata))
    out.mean, out.lower, out.upper = b.mean, b.lower, b.upper
    return out
end

"""
    annual_survival(fit; at=nothing, level=0.95) -> DataFrame

Breeder survival over each interval (`year` to `year + 1`), with the year effects:
at covariate values `at` (a one-row table), or at all covariates zero (the
intercept) by default.
"""
function annual_survival(f::TerritoryFit; at=nothing, level=0.95)
    f.options.year_effects || throw(ArgumentError("the model has no year effects"))
    d = f.data
    x = at === nothing ? [t == "(Intercept)" ? 1.0 : 0.0 for t in d.terms] : vec(_newdesign(f, at))
    η = vec(x' * f.draws[:β])                       # one value per draw
    b = _band(logistic.(permutedims(η) .+ f.draws[:ε]); level)
    return DataFrame(year=d.years[1:end-1], mean=b.mean, lower=b.lower, upper=b.upper)
end

"""
    site_survival(fit; level=0.95) -> DataFrame

Breeder survival of every territory, with time-varying covariates averaged over
the years and the year effect at 0: one row per territory. These are the values
behind a territory survival map.
"""
function site_survival(f::TerritoryFit; level=0.95)
    d = f.data
    M = nterritories(d)
    Xbar = reduce(vcat, (mean(d.X[s:M:end, :]; dims=1) for s in 1:M))
    b = _band(logistic.(Xbar * f.draws[:β]); level)
    return DataFrame(territory=1:M, mean=b.mean, lower=b.lower, upper=b.upper)
end

"""
    colonization(fit; level=0.95) -> DataFrame

Colonization probability of an empty territory over each interval.
"""
function colonization(f::TerritoryFit; level=0.95)
    f.options.integrated || throw(ArgumentError("a capture-recapture-only fit has no colonization"))
    b = _band(f.draws[:γ]; level)
    return DataFrame(year=f.data.years[1:end-1], mean=b.mean, lower=b.lower, upper=b.upper)
end

"""
    precision_gain(fit, reference) -> DataFrame
    precision_gain(table, reference_table) -> DataFrame

How much narrower `fit`'s credible intervals are than `reference`'s for the
parameters they share: `gain = 1 - width / reference_width` (0.4 means 40 %
narrower). Tables (e.g. two [`annual_survival`](@ref) results) are matched on
their first column.

```julia
precision_gain(integrated_fit, cmr_fit)
precision_gain(annual_survival(integrated_fit), annual_survival(cmr_fit))
```
"""
precision_gain(f::TerritoryFit, ref::TerritoryFit) = precision_gain(coeftable(f), coeftable(ref))
function precision_gain(a::DataFrame, b::DataFrame)
    key = first(propertynames(a))
    w(t) = select(t, key, [:lower, :upper] => ByRow((l, u) -> u - l) => :width)
    j = innerjoin(w(a), rename(w(b), :width => :reference_width); on=key)
    j.gain = 1 .- j.width ./ j.reference_width
    return j
end
