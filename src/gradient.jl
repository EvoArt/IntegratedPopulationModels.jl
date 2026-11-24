# A hand-written reverse pass (adjoint) for `multistate_loglik`.
#
# Summing out the territory of individuals never seen breeding repeats each
# history's forward pass at every territory, so pushing ~60 dual numbers through
# it (ForwardDiff's default) costs ~50x the log-likelihood. The adjoint gives
# ∂ℓ/∂SB and ∂ℓ/∂θ in a few times the cost of ℓ itself:
#
# - forward messages α_j = propagate(sb, α_{j-1}) ∘ E[c_j] are reversed with
#   b_{j-1} = pullback(sb, E[c_j] ∘ b_j), starting from b = χ at the last sighting;
# - the never-seen-again recursion χ_t = pullback(sb_t, E[N] ∘ χ_{t+1}) is
#   reversed once per territory, a_{t+1} = A_{t+1} + E[N] ∘ propagate(sb_t, a_t),
#   after every history has added its ∂ℓ/∂χ to A;
# - the local derivatives of each step in (sb, θ) come from small dual numbers
#   pushed through the life cycle's own propagate/pullback/emission, so any
#   AbstractLifeCycle gets its gradient without extra code.
#
# ForwardDiff then sees one Dual: value ℓ, partials Σ ∂ℓ/∂x ⋅ partials(x). A
# task-local cache computes the adjoint once per gradient, not once per chunk.

struct _LocalTag end

_θflat(θ) = vcat(collect(θ.s), collect(θ.p), θ.r)
_θunflat(v, ns, np) = (s=v[1:ns], p=v[ns+1:ns+np], r=v[ns+np+1])

# θ as duals seeded on partials 2…K (partial 1 is the step's own sb)
function _θdual(θ, ::Val{K}) where {K}
    v = _θflat(θ)
    ns, np = length(θ.s), length(θ.p)
    d = [ForwardDiff.Dual{_LocalTag}(v[m], ForwardDiff.Partials(ntuple(i -> float(i == m + 1), Val(K)))) for m in eachindex(v)]
    return _θunflat(d, ns, np)
end
_sbdual(sb, ::Val{K}) where {K} = ForwardDiff.Dual{_LocalTag}(sb, ForwardDiff.Partials(ntuple(i -> float(i == 1), Val(K))))

# Σ_k w[k] ∂y[k]: the first partial into gSB[s, t], the rest into gθ
@inline function _accumulate!(gSB, gθ, s, t, w, yd)
    acc = zero(ForwardDiff.partials(yd[1]))
    for k in eachindex(w)
        acc += w[k] * ForwardDiff.partials(yd[k])
    end
    gSB[s, t] += acc[1]
    for m in eachindex(gθ)
        gθ[m] += acc[m+1]
    end
end

# adds ω ∂L/∂(SB, θ) of pooled history g at territory s, and ω ∂L/∂χ to A
function _history_adjoint!(gSB, gθ, A, αs, lc, θ, θd, SB, χ, E, Ed, h, g, s, ω, ::Val{K}) where {K}
    f, codes, l = h.first[g], h.codes[g], h.last[g]
    N = nstates(lc)
    n = length(codes)
    if n == 1
        A[l, s] += ω * SVector{N}(ntuple(k -> float(k == codes[1]), Val(N)))
        return
    end
    αs[1] = SVector{N}(ntuple(k -> float(k == codes[1]), Val(N)))
    for j in 2:n
        αs[j] = propagate(lc, θ, SB[s, f+j-2], αs[j-1]) .* E[codes[j]]
    end
    A[l, s] += ω * αs[n]
    b = ω * χ[l, s]
    for j in n:-1:2
        t = f + j - 2
        sb = SB[s, t]
        yd = propagate(lc, θd, _sbdual(sb, Val(K)), αs[j-1]) .* Ed[codes[j]]
        _accumulate!(gSB, gθ, s, t, b, yd)
        b = pullback(lc, θ, sb, E[codes[j]] .* b)
    end
    return
end

function _multistate_value_grad(h::CaptureHistories, lc::AbstractLifeCycle, θ, SB::AbstractMatrix{Float64}, territories)
    return _multistate_value_grad(h, lc, θ, SB, territories, Val(length(_θflat(θ)) + 1))   # function barrier
end

function _multistate_value_grad(h::CaptureHistories, lc::AbstractLifeCycle, θ, SB::AbstractMatrix{Float64},
                                territories, K::Val{KK}) where {KK}
    T, M, N = h.noccasions, size(SB, 1), nstates(lc)
    nθ = KK - 1
    χ = _never_seen_again(lc, θ, SB, T, h.notseen)
    E = _emissions(lc, θ)
    θd = _θdual(θ, K)
    Ed = _emissions(lc, θd)
    gSB = zeros(M, T - 1)
    gθ = zeros(nθ)
    A = fill(zero(SVector{N,Float64}), T, M)
    αs = Vector{SVector{N,Float64}}(undef, T)
    ℓ = 0.0
    if territories === nothing
        for g in 1:npooled(h)
            w, s = h.count[g], h.territory[g]
            if s == 0
                L = 0.0
                for s′ in 1:M
                    L += _history_lik(lc, θ, SB, χ, E, h, g, s′)
                end
                ℓ += w * log(L / M)
                for s′ in 1:M
                    _history_adjoint!(gSB, gθ, A, αs, lc, θ, θd, SB, χ, E, Ed, h, g, s′, w / L, K)
                end
            else
                L = _history_lik(lc, θ, SB, χ, E, h, g, s)
                ℓ += w * log(L)
                _history_adjoint!(gSB, gθ, A, αs, lc, θ, θd, SB, χ, E, Ed, h, g, s, w / L, K)
            end
        end
    else
        for i in 1:h.nindividuals
            g = h.group[i]
            s = h.territory[g] == 0 ? Int(territories[i]) : h.territory[g]
            L = _history_lik(lc, θ, SB, χ, E, h, g, s)
            ℓ += log(L)
            _history_adjoint!(gSB, gθ, A, αs, lc, θ, θd, SB, χ, E, Ed, h, g, s, 1 / L, K)
        end
    end
    # reverse the never-seen-again recursion, one territory at a time
    for s in 1:M
        a = A[1, s]
        for t in 1:T-1
            sb = SB[s, t]
            yd = pullback(lc, θd, _sbdual(sb, K), Ed[h.notseen] .* χ[t+1, s])
            _accumulate!(gSB, gθ, s, t, a, yd)
            a = A[t+1, s] + E[h.notseen] .* propagate(lc, θ, sb, a)
        end
    end
    return ℓ, gSB, gθ
end

# --- ForwardDiff: one Dual out, from the adjoint --------------------------------

_value(x::ForwardDiff.Dual) = ForwardDiff.value(x)
_value(x::Real) = float(x)

function _dualtype(θ, SB)
    for x in (θ.s, θ.p, (θ.r,), SB)
        T = eltype(x)
        T <: ForwardDiff.Dual && return T
    end
    return nothing
end

# the adjoint for these primal inputs, computed once per gradient (ForwardDiff
# calls the function once per chunk with the same values)
function _cached_value_grad(h, lc, θv, SBv, territories)
    cache = get!(() -> Ref{Any}(nothing), task_local_storage(), :IntegratedPopulationModels_adjoint)::Ref{Any}
    c = cache[]
    if c !== nothing && c.h === h && c.lc == lc && c.θ == θv && c.SB == SBv && isequal(c.terr, territories)
        return c.result::Tuple{Float64,Matrix{Float64},Vector{Float64}}
    end
    result = _multistate_value_grad(h, lc, θv, SBv, territories)
    cache[] = (; h, lc, θ=θv, SB=copy(SBv), terr=territories === nothing ? nothing : copy(territories), result)
    return result::Tuple{Float64,Matrix{Float64},Vector{Float64}}
end

function _multistate_dual(::Type{D}, h, lc, θ, SB, territories) where {D<:ForwardDiff.Dual{Tg,V,P}} where {Tg,V,P}
    V <: ForwardDiff.Dual && return nothing          # nested duals (Hessians): use plain AD
    θv = (s=_value.(θ.s), p=_value.(θ.p), r=_value(θ.r))
    SBv = Matrix{Float64}(_value.(SB))
    ℓ, gSB, gθ = _cached_value_grad(h, lc, θv, SBv, territories)
    acc = zero(ForwardDiff.Partials{P,V})
    if eltype(SB) <: ForwardDiff.Dual
        for i in eachindex(SB, gSB)
            gSB[i] == 0 || (acc += gSB[i] * ForwardDiff.partials(SB[i]))
        end
    end
    for (x, g) in zip(_θflat(θ), gθ)
        x isa ForwardDiff.Dual && g != 0 && (acc += g * ForwardDiff.partials(x))
    end
    return ForwardDiff.Dual{Tg}(V(ℓ), acc)
end

# --- the whole integrated likelihood -------------------------------------------
#
# territory_loglik as one adjoint: the multistate part above, the dynamic
# occupancy filter reversed by hand, the persistence link's closed-form
# derivatives, and SB = logistic(Xβ + ε) chained back to β and ε.

# value and gradient of dynamic_occupancy_loglik in φ (territories × intervals), γ and ψ1
function _occupancy_value_grad(z, ψ1::Float64, φ::Matrix{Float64}, γ::Vector{Float64})
    M, T = size(z)
    gφ, gγ, gψ1 = zeros(M, T - 1), zeros(T - 1), 0.0
    π = zeros(T); π̃ = zeros(T)
    ℓ = 0.0
    for s in 1:M
        for t in 1:T                     # forward filter
            π[t] = t == 1 ? ψ1 : π̃[t-1] * φ[s, t-1] + (1 - π̃[t-1]) * γ[t-1]
            zt = z[s, t]
            if ismissing(zt)
                π̃[t] = π[t]
            else
                ℓ += zt == 1 ? log(π[t]) : log1p(-π[t])
                π̃[t] = zt
            end
        end
        āπ̃ = 0.0                         # reverse
        for t in T:-1:1
            zt = z[s, t]
            āπ = ismissing(zt) ? āπ̃ : (zt == 1 ? 1 / π[t] : -1 / (1 - π[t]))
            if t == 1
                gψ1 += āπ
            else
                gφ[s, t-1] += āπ * π̃[t-1]
                gγ[t-1] += āπ * (1 - π̃[t-1])
                āπ̃ = āπ * (φ[s, t-1] - γ[t-1])
            end
        end
    end
    return ℓ, gφ, gγ, gψ1
end

# the parameters, flattened in a fixed order: β, ε, s, p, r, ψ1, γ, κ
function _territory_flat(pars, integrated)
    ε = get(pars, :ε, nothing)
    parts = Any[pars.β, ε === nothing ? Float64[] : ε, pars.s, pars.p, [get(pars, :r, 0.0)]]
    integrated && append!(parts, ([pars.ψ1], pars.γ, [get(pars, :κ, 1.0)]))
    return reduce(vcat, (collect(x) for x in parts))
end

function _territory_value_grad(d::TerritoryData, pars, integrated::Bool, territories)
    β = pars.β
    ε = get(pars, :ε, nothing)
    M, nint = nterritories(d), nintervals(d)
    SB = breeder_survival(d, β, ε)
    θ = (; s=pars.s, p=pars.p, r=get(pars, :r, 0.0))
    ℓ, gSB, gθ = _multistate_value_grad(d.histories, d.lifecycle, θ, SB, territories)
    gψ1, gγ, gκ = 0.0, Float64[], 0.0
    if integrated
        γ, κ = collect(Float64, pars.γ), Float64(get(pars, :κ, 1.0))
        φ = territory_persistence(SB, γ, κ)
        ℓo, gφ, gγ, gψ1 = _occupancy_value_grad(d.occupancy, Float64(pars.ψ1), φ, γ)
        ℓ += ℓo
        for t in 1:nint, s in 1:M        # through logit φ = log q - log(1-SB) - log(1-γ) + log κ
            sb, g = SB[s, t], γ[t]
            q = sb + (1 - sb) * g
            gL = gφ[s, t] * φ[s, t] * (1 - φ[s, t])
            gSB[s, t] += gL * ((1 - g) / q + 1 / (1 - sb))
            gγ[t] += gL * ((1 - sb) / q + 1 / (1 - g))
            gκ += gL / κ
        end
    end
    gη = gSB .* SB .* (1 .- SB)
    gβ = d.X' * vec(gη)
    gε = ε === nothing ? Float64[] : vec(sum(gη; dims=1))
    parts = Any[gβ, gε, gθ]
    integrated && append!(parts, ([gψ1], gγ, [gκ]))
    return ℓ, reduce(vcat, parts)
end

function _territory_dual(d::TerritoryData, pars, integrated, territories)
    x = _territory_flat(pars, integrated)
    D = nothing
    for xi in x
        xi isa ForwardDiff.Dual && (D = typeof(xi); break)
    end
    D === nothing && return nothing
    return _territory_dual(D, d, pars, x, integrated, territories)
end

function _territory_dual(::Type{ForwardDiff.Dual{Tg,V,P}}, d, pars, x, integrated, territories) where {Tg,V,P}
    V <: ForwardDiff.Dual && return nothing          # nested duals: use plain AD
    all(xi -> !(xi isa ForwardDiff.Dual) || xi isa ForwardDiff.Dual{Tg,V,P}, x) || return nothing
    val(v) = v isa AbstractArray ? map(_value, v) : _value(v)
    pv = map(val, pars)
    ℓ, g = _cached_territory(d, pv, integrated, territories)
    acc = zero(ForwardDiff.Partials{P,V})
    for (xi, gi) in zip(x, g)
        xi isa ForwardDiff.Dual && (acc += gi * ForwardDiff.partials(xi))
    end
    return ForwardDiff.Dual{Tg}(V(ℓ), acc)
end

function _cached_territory(d, pv, integrated, territories)
    cache = get!(() -> Ref{Any}(nothing), task_local_storage(), :IntegratedPopulationModels_territory)::Ref{Any}
    c = cache[]
    if c !== nothing && c.d === d && c.pv == pv && c.integrated == integrated && isequal(c.terr, territories)
        return c.result::Tuple{Float64,Vector{Float64}}
    end
    result = _territory_value_grad(d, pv, integrated, territories)
    cache[] = (; d, pv, integrated, terr=territories === nothing ? nothing : copy(territories), result)
    return result::Tuple{Float64,Vector{Float64}}
end
