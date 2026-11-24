# Dynamic (multi-season) occupancy with perfect detection, and the link between
# territory persistence and breeder survival.

"""
    territory_persistence(SB, γ, κ=1)

Persistence of an occupied territory when its holder survives with probability
`SB` and a vacated territory is refilled with the colonization probability `γ`
(Roth & Amrhein 2010): `φ = SB + (1 - SB)γ`. The scaling parameter `κ`
(Badia-Boher et al. 2026) multiplies the odds, `logit φ = logit(SB + (1 - SB)γ)
+ log κ`, to absorb what the decomposition leaves out: breeding dispersal (κ < 1)
or faster-than-colonization refilling of vacated territories (κ > 1).

Broadcasts: with `SB` a territories × intervals matrix, `γ` is one value per
interval (a vector) or a matrix of the same size.
"""
territory_persistence(SB::Real, γ::Real, κ::Real=1) = _persistence(SB, γ, log(κ))
function territory_persistence(SB::AbstractMatrix, γ::AbstractVector, κ::Real=1)
    length(γ) == size(SB, 2) || throw(DimensionMismatch("$(length(γ)) colonization probabilities for $(size(SB, 2)) intervals"))
    return _persistence.(SB, permutedims(γ), log(κ))
end
territory_persistence(SB::AbstractMatrix, γ::AbstractMatrix, κ::Real=1) = _persistence.(SB, γ, log(κ))

# logistic(logit(q) + logκ) with q = SB + (1-SB)γ, written without forming 1 - q
@inline function _persistence(SB, γ, logκ)
    l = log(SB + (1 - SB) * γ) - log1p(-SB) - log1p(-γ) + logκ
    return logistic(l)
end

"""
    dynamic_occupancy_loglik(z, ψ1, φ, γ)

Log-likelihood of territory occupancy `z` (territories × occasions; `1`/`true`
occupied, `0` empty, `missing` not surveyed) under a dynamic occupancy model with
perfect detection (MacKenzie et al. 2003):

    z[s, 1] ~ Bernoulli(ψ1)
    z[s, t+1] ~ Bernoulli(z[s, t] φ[s, t] + (1 - z[s, t]) γ[t])

`ψ1` is a scalar or one value per territory, `φ` the persistence (territories ×
intervals, e.g. from [`territory_persistence`](@ref)) and `γ` colonization (one
per interval, or territories × intervals). Unsurveyed occasions are summed out
exactly by a two-state forward pass.
"""
function dynamic_occupancy_loglik(z::AbstractMatrix, ψ1, φ::AbstractMatrix, γ)
    M, T = size(z)
    size(φ) == (M, T - 1) || throw(DimensionMismatch("φ is $(size(φ)); expected ($M, $(T - 1))"))
    ll = zero(promote_type(eltype(φ), eltype(γ), eltype(ψ1)))
    for s in 1:M
        π1 = ψ1 isa AbstractVector ? ψ1[s] : ψ1      # P(occupied at t | data up to t-1)
        for t in 1:T
            if t > 1
                g = γ isa AbstractMatrix ? γ[s, t-1] : γ[t-1]
                π1 = π1 * φ[s, t-1] + (1 - π1) * g
            end
            zt = z[s, t]
            if !ismissing(zt)
                ll += zt == 1 ? log(π1) : log1p(-π1)
                π1 = zt == 1 ? one(π1) : zero(π1)
            end
        end
    end
    return ll
end
