# Capture histories, pooled, and their likelihood under a multistate life cycle.

"""
    CaptureHistories(y; territory=fill(missing, size(y, 1)), notseen=maximum(y))

Encounter histories `y` (individuals × occasions) of observation codes, with
`notseen` meaning "not seen", and the territory (`1…M`) each individual is known
to have bred at (`missing` when it was never seen breeding).

Identical histories with the same territory are pooled, and each pooled history
is stored from its first to its last sighting only: the likelihood of the years
after the last sighting comes from one backward pass per territory (see
[`multistate_loglik`](@ref)), which makes the territories of individuals never
seen breeding cheap to sum out.
"""
struct CaptureHistories
    nindividuals::Int
    noccasions::Int
    notseen::Int
    first::Vector{Int}
    last::Vector{Int}
    codes::Vector{Vector{Int}}           # codes from first to last sighting
    territory::Vector{Int}               # 0 = unknown
    count::Vector{Int}
    group::Vector{Int}                   # pooled history of each individual
end

function CaptureHistories(y::AbstractMatrix; territory=fill(missing, size(y, 1)), notseen::Integer=maximum(y))
    n, T = size(y)
    length(territory) == n || throw(DimensionMismatch("$(length(territory)) territories for $n individuals"))
    keys = Dict{Tuple{Vector{Int},Int},Int}()
    first_, last_, codes, terr, count = Int[], Int[], Vector{Int}[], Int[], Int[]
    group = zeros(Int, n)
    for i in 1:n
        row = Int.(view(y, i, :))
        seen = findall(!=(notseen), row)
        isempty(seen) && throw(ArgumentError("individual $i is never seen"))
        all(c -> 1 <= c <= notseen, row) || throw(ArgumentError("individual $i has a code outside 1:$notseen"))
        f, l = first(seen), last(seen)
        site = ismissing(territory[i]) ? 0 : Int(territory[i])
        site >= 0 || throw(ArgumentError("territory of individual $i must be positive"))
        key = (row[f:end], site)            # pool on the history from marking onwards
        g = get!(keys, key) do
            push!(first_, f); push!(last_, l); push!(codes, row[f:l]); push!(terr, site); push!(count, 0)
            length(count)
        end
        count[g] += 1
        group[i] = g
    end
    return CaptureHistories(n, T, Int(notseen), first_, last_, codes, terr, count, group)
end

npooled(h::CaptureHistories) = length(h.count)

Base.show(io::IO, h::CaptureHistories) =
    print(io, "CaptureHistories(", h.nindividuals, " individuals, ", h.noccasions, " occasions)")

# P(not seen after occasion t | state at t) for every occasion and territory:
# one backward pass per territory. χ[t, s] is an SVector over states.
function _never_seen_again(lc::AbstractLifeCycle, θ, SB::AbstractMatrix, T::Integer, notseen)
    N = nstates(lc)
    M = size(SB, 1)
    E = emission(lc, θ, notseen)
    V = typeof(E .* pullback(lc, θ, SB[1, 1], ones(SVector{N,eltype(E)})))
    χ = Matrix{V}(undef, T, M)
    for s in 1:M
        v = ones(V)
        χ[T, s] = v
        for t in T-1:-1:1
            v = pullback(lc, θ, SB[s, t], E .* v)
            χ[t, s] = v
        end
    end
    return χ
end

# Likelihood (not log) of pooled history g if its individual bred at territory
# s: forward from marking to the last sighting, then the never-seen-again
# probability χ. Linear space is safe: a history of T occasions is a product of
# at most 2T probabilities. `E` holds the emission vector of every code.
@inline function _history_lik(lc, θ, SB, χ, E, h::CaptureHistories, g, s)
    f, codes = h.first[g], h.codes[g]
    χl = χ[h.last[g], s]
    length(codes) == 1 && return χl[codes[1]]       # never seen again: no forward step
    N = nstates(lc)
    α = SVector{N}(ntuple(k -> k == codes[1] ? one(eltype(χl)) : zero(eltype(χl)), Val(N)))
    for j in 2:length(codes)
        α = propagate(lc, θ, SB[s, f+j-2], α) .* E[codes[j]]
    end
    return sum(α .* χl)
end

_emissions(lc, θ) = ntuple(c -> emission(lc, θ, c), Val(nstates(lc)))

"""
    multistate_loglik(histories, lifecycle, θ, SB; territories=nothing)

Log-likelihood of capture `histories` ([`CaptureHistories`](@ref)) under a
multistate `lifecycle` ([`LifeCycle`](@ref)), conditional on first capture and
with the latent states summed out (Schaub & Badia-Boher 2025's marginalized
state-space likelihood).

- `θ`: the life cycle's parameters, a `NamedTuple` `(; s, p, r)` (see
  [`lifecycle_parameters`](@ref)).
- `SB`: breeder survival, territories × intervals (`SB[s, t]` from occasion `t`
  to `t + 1`). An individual with a known territory uses its row; one with an
  unknown territory is equally likely to have recruited to any territory, and
  that choice is summed out, unless
- `territories` gives a territory for every individual (a draw of the latent
  recruitment sites, as sampled by [`RecruitmentSites`](@ref)), in which case
  each individual uses its own.

Differentiable in `θ` and `SB` (ForwardDiff, Mooncake), so it can go straight
into `@addlogprob!`.
"""
function multistate_loglik(h::CaptureHistories, lc::AbstractLifeCycle, θ, SB::AbstractMatrix; territories=nothing)
    size(SB, 2) == h.noccasions - 1 ||
        throw(DimensionMismatch("SB has $(size(SB, 2)) intervals; the histories have $(h.noccasions) occasions"))
    if lc isa LifeCycle                       # ForwardDiff: gradient from the adjoint (gradient.jl)
        D = _dualtype(θ, SB)
        if D !== nothing
            r = _multistate_dual(D, h, lc, θ, SB, territories)
            r === nothing || return r
        end
    end
    χ = _never_seen_again(lc, θ, SB, h.noccasions, h.notseen)
    M = size(SB, 1)
    E = _emissions(lc, θ)
    ll = zero(eltype(eltype(χ)))
    if territories === nothing
        for g in 1:npooled(h)
            s = h.territory[g]
            if s == 0              # unknown territory: equally likely to be any of them
                L = zero(ll)
                for s′ in 1:M
                    L += _history_lik(lc, θ, SB, χ, E, h, g, s′)
                end
                ll += h.count[g] * log(L / M)
            else
                ll += h.count[g] * log(_history_lik(lc, θ, SB, χ, E, h, g, s))
            end
        end
    else
        length(territories) == h.nindividuals ||
            throw(DimensionMismatch("$(length(territories)) territories for $(h.nindividuals) individuals"))
        for i in 1:h.nindividuals
            g = h.group[i]
            ll += log(_history_lik(lc, θ, SB, χ, E, h, g, h.territory[g] == 0 ? Int(territories[i]) : h.territory[g]))
        end
    end
    return ll
end

"""
    recruitment_probabilities(histories, lifecycle, θ, SB) -> Matrix

For every individual (rows), the probability that it recruited to each territory
(columns), given its capture history: one-hot for individuals with a known
territory, and otherwise proportional to the history's likelihood at each
territory. These are the full conditionals that [`RecruitmentSites`](@ref) draws
from.
"""
function recruitment_probabilities(h::CaptureHistories, lc::AbstractLifeCycle, θ, SB::AbstractMatrix)
    χ = _never_seen_again(lc, θ, SB, h.noccasions, h.notseen)
    M = size(SB, 1)
    E = _emissions(lc, θ)
    P = zeros(h.nindividuals, M)
    cache = Dict{Int,Vector{Float64}}()
    for i in 1:h.nindividuals
        g = h.group[i]
        if h.territory[g] != 0
            P[i, h.territory[g]] = 1
        else
            P[i, :] .= get!(cache, g) do
                w = [Float64(_history_lik(lc, θ, SB, χ, E, h, g, s)) for s in 1:M]
                w ./ sum(w)
            end
        end
    end
    return P
end
