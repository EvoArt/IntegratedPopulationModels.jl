# Published hoopoe data and likelihood pieces for a counts + CMR + productivity IPM.

"""
    hoopoe() -> (; histories, age, years, counts, productivity_aggregate, productivity_individual)

The female hoopoe data from IPMbook (Schaub & Kéry 2022, chapter 14): 3,844
capture histories from Switzerland (2002–2017), annual breeding-pair counts,
and aggregate and individual fledgling records. The package's IPMbook data are
redistributed under GPL-3.0-or-later; cite the original data sources described
by IPMbook.
"""
function hoopoe()
    dir = joinpath(_DATA, "hoopoe")
    h = CSV.read(joinpath(dir, "capture_histories.csv"), DataFrame)
    ycols = names(h)[3:end]
    histories = Matrix{Int}(h[:, ycols])
    counts = CSV.read(joinpath(dir, "counts.csv"), DataFrame)
    productivity_aggregate = CSV.read(joinpath(dir, "productivity_aggregate.csv"), DataFrame)
    productivity_individual = CSV.read(joinpath(dir, "productivity_individual.csv"), DataFrame)
    return (; histories, age=Vector{Int}(h.age), years=parse.(Int, ycols), counts,
            productivity_aggregate, productivity_individual)
end

"""
    hoopoe_cmr_loglik(data; juvenile_survival, adult_survival, detection)

Conditional Cormack–Jolly–Seber likelihood for the binary hoopoe capture
histories, integrating over whether each female remains alive after a missed
year. The first interval for a female first ringed as a nestling uses juvenile
survival; all later intervals use adult survival.
"""
function hoopoe_cmr_loglik(d; juvenile_survival, adult_survival, detection)
    all(x -> 0 < x < 1, (juvenile_survival, adult_survival, detection)) ||
        throw(ArgumentError("survival and detection probabilities must be in (0, 1)"))
    ll = zero(promote_type(typeof(juvenile_survival), typeof(adult_survival), typeof(detection)))
    for i in axes(d.histories, 1)
        y = view(d.histories, i, :)
        firstseen = findfirst(==(1), y)
        firstseen === nothing && continue
        alive = one(ll)
        first_interval = true
        for t in firstseen+1:length(y)
            phi = d.age[i] == 1 && first_interval ? juvenile_survival : adult_survival
            q = alive * phi
            pseen = q * detection
            if y[t] == 1
                pseen > 0 || return -Inf
                ll += log(pseen)
                alive = one(q)
            else
                pnot = 1 - pseen
                pnot > 0 || return -Inf
                ll += log(pnot)
                alive = q * (1 - detection) / pnot
            end
            first_interval = false
        end
    end
    return ll
end

"""
    hoopoe_productivity_loglik(data; fledglings_nestling, fledglings_adult)

Poisson likelihood for the annual aggregate fledgling counts by mother age
class in the IPMbook hoopoe data. Rates are expected fledglings per monitored
mother in the nestling and adult classes, respectively.
"""
function hoopoe_productivity_loglik(d; fledglings_nestling, fledglings_adult)
    a = d.productivity_aggregate
    ll = zero(promote_type(typeof(fledglings_nestling), typeof(fledglings_adult)))
    for r in eachrow(a)
        ll += logpdf(Poisson(r.B1 * fledglings_nestling), r.J1)
        ll += logpdf(Poisson(r.B2 * fledglings_adult), r.J2)
    end
    return ll
end

"""
    hoopoe_count_loglik(data, abundance)

Poisson observation likelihood for the annual breeding-pair index conditional
on the latent annual abundance vector (mean abundance per year).
"""
function hoopoe_count_loglik(d, abundance::AbstractVector)
    length(abundance) == length(d.years) || throw(DimensionMismatch("abundance must have one value per year"))
    return sum(logpdf(Poisson(abundance[i]), d.counts.count[i]) for i in eachindex(abundance))
end

"""
    hoopoe_ipm_loglik(data, pars, abundance; recruitment)

A modular full-IPM log likelihood for hoopoe, combining capture–mark–recapture,
productivity, annual counts and a population projection. `pars` has
`juvenile_survival`, `adult_survival`, `detection`, `fledglings_nestling` and
`fledglings_adult`. Annual abundance is linked across years by
`N[t+1] ~ Poisson(adult_survival*N[t] + recruitment*(J1[t] + J2[t]))`.
The returned component is suitable for `@addlogprob!` in a larger PracticalBayes
model; put priors on the rates and a positive integer abundance vector there.
"""
function hoopoe_ipm_loglik(d, pars, abundance::AbstractVector; recruitment)
    length(abundance) == length(d.years) || throw(DimensionMismatch("abundance must have one value per year"))
    ll = hoopoe_cmr_loglik(d; juvenile_survival=pars.juvenile_survival,
                           adult_survival=pars.adult_survival, detection=pars.detection)
    ll += hoopoe_productivity_loglik(d; fledglings_nestling=pars.fledglings_nestling,
                                     fledglings_adult=pars.fledglings_adult)
    ll += hoopoe_count_loglik(d, abundance)
    a = d.productivity_aggregate
    for t in eachindex(abundance)[1:end-1]
        j = a.J1[t] + a.J2[t]
        mu = pars.adult_survival * abundance[t] + recruitment * j
        ll += logpdf(Poisson(mu), abundance[t+1])
    end
    return ll
end
# A bounded exact Gibbs update for the annual latent abundance vector.
struct HoopoeAbundance <: AbstractGibbsKernel
    data::Any
    K::Int
    function HoopoeAbundance(data, K::Integer=300)
        K > 0 || throw(ArgumentError("K must be positive"))
        new(data, Int(K))
    end
end

function PracticalBayes.gibbs_step(rng, k::HoopoeAbundance, names, c::ModelConditional)
    names == (:N,) || error("HoopoeAbundance owns block :N, got $names")
    d, v = k.data, c.values
    N = collect(Int, v.N)
    length(N) == length(d.years) || throw(DimensionMismatch("N must have one value per year"))
    a = d.productivity_aggregate
    for t in Random.randperm(rng, length(N))
        scores = Vector{Float64}(undef, k.K)
        for candidate in 1:k.K
            score = logpdf(Poisson(candidate), d.counts.count[t])
            if t > 1
                mu = v.adult_survival * N[t-1] + v.recruitment * (a.J1[t-1] + a.J2[t-1])
                score += logpdf(Poisson(mu), candidate)
            end
            if t < length(N)
                mu = v.adult_survival * candidate + v.recruitment * (a.J1[t] + a.J2[t])
                score += logpdf(Poisson(mu), N[t+1])
            end
            scores[candidate] = score
        end
        w = exp.(scores .- maximum(scores))
        u = Random.rand(rng) * sum(w)
        acc = 0.0
        for candidate in eachindex(w)
            acc += w[candidate]
            if u <= acc
                N[t] = candidate
                break
            end
        end
    end
    return NamedTuple{(:N,)}((N,))
end

@model function _hoopoe_ipm_model(d, K)
    juvenile_survival ~ Beta(1, 1)
    adult_survival ~ Beta(1, 1)
    detection ~ Beta(1, 1)
    fledglings_nestling ~ Gamma(2, 2)
    fledglings_adult ~ Gamma(2, 2)
    recruitment ~ Beta(1, 1)
    N = Vector{Int}(undef, length(d.years))
    for t in eachindex(N)
        N[t] ~ DiscreteUniform(1, K)
    end
    pars = (; juvenile_survival, adult_survival, detection, fledglings_nestling, fledglings_adult)
    @addlogprob! hoopoe_ipm_loglik(d, pars, N; recruitment)
end

"""
    hoopoe_ipm_model(data=hoopoe(); K=300)

A full Bayesian IPM for the IPMbook hoopoe data. Adult survival is shared by
the capture histories and the population projection; juvenile survival is
informed by histories of birds first ringed as nestlings; fledgling rates use
the productivity observations; annual abundance is observed through the
breeding-pair counts. `K` bounds the discrete annual abundance states.
"""
hoopoe_ipm_model(d=hoopoe(); K::Integer=300) = _hoopoe_ipm_model(d, Int(K))

"""
    hoopoe_ipm_gibbs(data=hoopoe(); K=300) -> (model, sampler)

A hybrid sampler for [`hoopoe_ipm_model`](@ref): bounded exact Gibbs updates
for annual abundance, with NUTS for survival, detection, productivity and
recruitment rates. Increase `K` until abundance draws stay clear of the bound.
"""
function hoopoe_ipm_gibbs(d=hoopoe(); K::Integer=300)
    model = hoopoe_ipm_model(d; K)
    sampler = Gibbs(:N => HoopoeAbundance(d, K),
                    :juvenile_survival => NUTS(), :adult_survival => NUTS(),
                    :detection => NUTS(), :fledglings_nestling => NUTS(),
                    :fledglings_adult => NUTS(), :recruitment => NUTS())
    return model, sampler
end