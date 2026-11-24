# Life cycles for multistate capture-recapture: the latent states an individual
# moves through between occasions, and what can be observed in each.
#
# A life cycle defines four methods, all on static vectors of length N (the
# number of states), so the forward and backward passes allocate nothing and
# differentiate cleanly:
#
#   nstates(lc)                      N
#   propagate(lc, θ, sb, α)          αᵀΨ: state probabilities one occasion on
#   pullback(lc, θ, sb, v)           Ψv: expectations one occasion back
#   emission(lc, θ, code)            P(observation `code` | each state)
#
# `θ` holds the life cycle's own parameters and `sb` is the breeder survival of
# the individual's territory over the interval. Observation code `nstates(lc)`
# means "not seen", and an observed alive state's code is the state itself.

"""
    AbstractLifeCycle

A multistate capture-recapture life cycle. Subtypes implement `nstates`,
`propagate`, `pullback` and `emission` (see the source of [`LifeCycle`](@ref)) and
then work with [`multistate_loglik`](@ref) and everything built on it.
"""
abstract type AbstractLifeCycle end

"""
    LifeCycle(; first_breeding_age=2, juvenile_classes=max(1, first_breeding_age - 1),
              recoveries=true)

An age-structured life cycle for a territorial species, as in Badia-Boher et al.
(2026): individuals are marked (usually as nestlings), spend
`first_breeding_age` years as non-breeders, and then hold a breeding territory.

States, in order: one per pre-breeding age `0, 1, …, first_breeding_age - 1`,
then *breeder*, then (with `recoveries`) *newly dead*, then *dead*. Observation
codes are the same numbers: code `k` is "seen in state `k`" (for the newly dead,
"recovered dead"), and the last code, `nstates`, is "not seen".

Survival over each of the first `juvenile_classes` years of life is its own
constant parameter (`s[1]`, `s[2]`, …); every later year, including the
remaining pre-breeding years, is survived with the breeder survival of the
territory the individual recruits to. Non-breeders older than 0 are seen with
probability `p[1]`, breeders with `p[end]`, and dead individuals are recovered
with probability `r`. Nestlings are never seen again before age 1.

The peregrine falcons of Badia-Boher et al. start breeding at two:
`LifeCycle(first_breeding_age=2)` has states fledgling, one-year-old, breeder,
newly dead and dead, observed as codes 1–4, with 5 for not seen.
"""
struct LifeCycle{N} <: AbstractLifeCycle
    first_breeding_age::Int
    juvenile_classes::Int
    recoveries::Bool
end
function LifeCycle(; first_breeding_age::Integer=2, juvenile_classes::Integer=max(1, first_breeding_age - 1),
                   recoveries::Bool=true)
    a = Int(first_breeding_age)
    a >= 1 || throw(ArgumentError("first_breeding_age must be at least 1, got $a"))
    1 <= juvenile_classes <= a ||
        throw(ArgumentError("juvenile_classes must be between 1 and first_breeding_age = $a, got $juvenile_classes"))
    return LifeCycle{a + (recoveries ? 3 : 2)}(a, Int(juvenile_classes), recoveries)
end

nstates(::LifeCycle{N}) where {N} = N
nstates(lc::AbstractLifeCycle) = throw(MethodError(nstates, (lc,)))

"""
    lifecycle_parameters(lc::LifeCycle) -> NamedTuple

The number of each kind of parameter the life cycle needs: juvenile survivals
`s`, detection probabilities `p` (non-breeder and breeder, or breeder only when
`first_breeding_age == 1`) and recovery `r` (0 or 1).
"""
lifecycle_parameters(lc::LifeCycle) = (s=lc.juvenile_classes, p=lc.first_breeding_age >= 2 ? 2 : 1,
                                       r=lc.recoveries ? 1 : 0)

function state_names(lc::LifeCycle)
    a = lc.first_breeding_age
    names = ["age $k" for k in 0:a-1]
    push!(names, "breeder")
    lc.recoveries && push!(names, "newly dead")
    push!(names, "dead")
    return names
end

# survival from state k (an age class or breeder) given the territory's breeder survival
@inline _survival(lc::LifeCycle, θ, k, sb) = k <= lc.juvenile_classes ? θ.s[k] : sb

# The kernels build SVectors by functional updates in plain loops: no closures
# and no mutable buffers, so nothing reaches the heap even when the elements
# are dual numbers.

@inline _set(v::SVector, i, x) = Base.setindex(v, x, i)
@inline _add(v::SVector, i, x) = Base.setindex(v, v[i] + x, i)

@inline function propagate(lc::LifeCycle{N}, θ, sb, α::SVector{N}) where {N}
    a = lc.first_breeding_age
    T = promote_type(eltype(α), typeof(sb), eltype(θ.s))
    out = zero(SVector{N,T})
    dead = α[a+1] * (1 - sb)
    for k in 1:a
        q = _survival(lc, θ, k, sb)
        out = _add(out, k == a ? a + 1 : k + 1, α[k] * q)            # age k-1 to the next age, or to breeder
        dead += α[k] * (1 - q)
    end
    out = _add(out, a + 1, α[a+1] * sb)                                # breeder stays breeder
    if lc.recoveries
        out = _set(out, a + 2, dead)                       # newly dead
        out = _set(out, a + 3, α[a+2] + α[a+3])            # then dead
    else
        out = _set(out, a + 2, dead + α[a+2])
    end
    return out
end

@inline function pullback(lc::LifeCycle{N}, θ, sb, v::SVector{N}) where {N}
    a = lc.first_breeding_age
    T = promote_type(eltype(v), typeof(sb), eltype(θ.s))
    out = zero(SVector{N,T})
    for k in 1:a
        q = _survival(lc, θ, k, sb)
        out = _set(out, k, q * v[k == a ? a + 1 : k + 1] + (1 - q) * v[a+2])
    end
    out = _set(out, a + 1, sb * v[a+1] + (1 - sb) * v[a+2])
    if lc.recoveries
        out = _set(out, a + 2, v[a+3])
        out = _set(out, a + 3, v[a+3])
    else
        out = _set(out, a + 2, v[a+2])
    end
    return out
end

@inline function emission(lc::LifeCycle{N}, θ, code::Integer) where {N}
    a = lc.first_breeding_age
    T = promote_type(eltype(θ.p), lc.recoveries ? typeof(θ.r) : Float64)
    seen = zero(SVector{N,T})                              # P(seen | state); age 0 and dead never
    for k in 2:a
        seen = _set(seen, k, θ.p[1])
    end
    seen = _set(seen, a + 1, θ.p[end])
    lc.recoveries && (seen = _set(seen, a + 2, T(θ.r)))
    if code == N
        return one(T) .- seen
    end
    out = zero(SVector{N,T})
    return _set(out, code, seen[code])
end
