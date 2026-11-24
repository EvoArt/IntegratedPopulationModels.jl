# Displays. `show(io, x)` is one line; `show(io, MIME"text/plain"(), x)`, what
# the REPL prints, is a headline, key-value lines and (for fits) parameter
# tables in the style of PracticalBayesianRegression.

# ------------------------------------------------------------------ LifeCycle

function _arrows(io, lc::LifeCycle)
    names = state_names(lc)
    alive = names[1:lc.first_breeding_age+1]
    s = join((_sty(io, n; bold=n == "breeder") for n in alive), _note(io, " → "))
    s *= _note(io, " ↺")
    lc.recoveries && (s *= _note(io, "   (dead: recovered, then not seen)"))
    return s
end

Base.show(io::IO, lc::LifeCycle) =
    print(io, "LifeCycle(first_breeding_age=", lc.first_breeding_age, ", juvenile_classes=", lc.juvenile_classes,
          ", recoveries=", lc.recoveries, ")")

function Base.show(io::IO, ::MIME"text/plain", lc::LifeCycle{N}) where {N}
    _title(io, "LifeCycle", "$N states, breeding from age $(lc.first_breeding_age)")
    _kv(io, "states", _arrows(io, lc))
    js = join(("age $(k - 1)" for k in 1:lc.juvenile_classes), ", ")
    _kv(io, "survival", "own parameter for " * js * _note(io, "; then the territory's breeder survival"))
    codes = [string(k, " ", k <= lc.first_breeding_age ? "seen at age $(k - 1)" :
                            k == lc.first_breeding_age + 1 ? "seen breeding" : "recovered dead")
             for k in 1:N-1]
    _kv(io, "codes", join(codes, _note(io, ", ")) * _note(io, ", $N not seen"))
end

# ------------------------------------------------------------------ CaptureHistories

Base.show(io::IO, ::MIME"text/plain", h::CaptureHistories) = _show_histories(io, h)

function _show_histories(io, h::CaptureHistories; lc=nothing)
    k = count(==(0), h.territory[h.group])
    _title(io, "CaptureHistories", "$(_fmt(h.nindividuals)) individuals × $(h.noccasions) occasions")
    _kv(io, "pooled", "$(_fmt(npooled(h))) distinct histories")
    _kv(io, "territory", "$(_fmt(h.nindividuals - k)) known" * _dot(io) * "$(_fmt(k)) unknown " *
                         _note(io, "(summed out)"))
    resights = sum(h.count[g] * (length(h.codes[g]) - 1 - count(==(h.notseen), h.codes[g][2:end]))
                   for g in 1:npooled(h); init=0)
    never = sum(h.count[g] for g in 1:npooled(h) if h.last[g] == h.first[g]; init=0)
    _kv(io, "encounters", "$(_fmt(resights)) after marking" * _dot(io) *
                          "$(_fmt(never)) individuals never seen again")
    if lc isa LifeCycle
        n = zeros(Int, h.notseen - 1)
        for g in 1:npooled(h), c in h.codes[g][2:end]
            c < h.notseen && (n[c] += h.count[g])
        end
        names = ["seen at age $(k - 1)" for k in 1:lc.first_breeding_age]
        push!(names, "seen breeding")
        lc.recoveries && push!(names, "recovered dead")
        parts = [_sty(io, _fmt(n[k]); bold=true) * " " * names[k] for k in 2:length(names) if n[k] > 0]
        isempty(parts) || _kv(io, "", join(parts, _dot(io)))
    end
end

# ------------------------------------------------------------------ TerritoryData

Base.show(io::IO, d::TerritoryData) =
    print(io, "TerritoryData(", nterritories(d), " territories, ", length(d.years), " years, ",
          d.histories.nindividuals, " individuals)")

function Base.show(io::IO, ::MIME"text/plain", d::TerritoryData)
    M, T = size(d.occupancy)
    _title(io, "TerritoryData", "$M territories × $T years ($(first(d.years))–$(last(d.years)))")
    occ = [count(v -> !ismissing(v) && v == 1, view(d.occupancy, :, t)) for t in 1:T]
    nmiss = count(ismissing, d.occupancy)
    w = min(T, max(10, _termwidth(io) - _KEY_W - 30))
    _kv(io, "occupied", _spark(io, occ[end-w+1:end], 0, M; color=_PAL.occ) * "  " *
                        "$(occ[1]) → $(occ[end])" * _note(io, " of $M") *
                        (nmiss > 0 ? _dot(io) * _note(io, "$(_fmt(nmiss)) territory-years not surveyed") : ""))
    _kv(io, "survival", "logit SB ~ " * _sty(io, join(d.terms, " + "); bold=true))
    _kv(io, "life cycle", _arrows(io, d.lifecycle))
    println(io)
    _show_histories(io, d.histories; lc=d.lifecycle)
end

# ------------------------------------------------------------------ TerritoryFit

# (section, label, draws, kind, reference value)
function _fit_rows(f::TerritoryFit)
    d, o = f.data, f.options
    rows = Tuple{String,String,Vector{Float64},Symbol,Union{Nothing,Float64}}[]
    B = f.draws[:β]
    i0 = findfirst(==("(Intercept)"), d.terms)
    i0 === nothing || push!(rows, ("Breeder survival", "SB at covariates 0", logistic.(B[i0, :]), :prob, nothing))
    for (k, t) in enumerate(d.terms)
        push!(rows, ("Breeder survival", "β " * t, B[k, :], k == i0 ? :none : :coef, k == i0 ? nothing : 0.0))
    end
    o.year_effects && push!(rows, ("Breeder survival", "σ year", f[:σ], :sd, nothing))
    if o.integrated
        o.kappa && push!(rows, ("Territory dynamics", "κ", f[:κ], :coef, 1.0))
        push!(rows, ("Territory dynamics", "γ (mean of years)", vec(mean(f.draws[:γ]; dims=1)), :prob, nothing))
        push!(rows, ("Territory dynamics", "ψ1", f[:ψ1], :prob, nothing))
    end
    for k in axes(f.draws[:s], 1)
        push!(rows, ("Life cycle", "survival, age $(k - 1)", f.draws[:s][k, :], :prob, nothing))
    end
    P = f.draws[:p]
    if size(P, 1) == 2
        push!(rows, ("Life cycle", "detection, non-breeders", P[1, :], :prob, nothing))
        push!(rows, ("Life cycle", "detection, breeders", P[2, :], :prob, nothing))
    else
        push!(rows, ("Life cycle", "detection", P[1, :], :prob, nothing))
    end
    haskey(f.draws, :r) && push!(rows, ("Life cycle", "recovery", f[:r], :prob, nothing))
    return rows
end

function _diag(x, nchains)
    A = reshape(x, :, nchains, 1)
    bulk = MCMCDiagnosticTools.ess_rhat(A)
    return (rhat=only(bulk.rhat), bulk=only(bulk.ess), tail=only(MCMCDiagnosticTools.ess(A; kind=:tail)))
end

function _tone(kind, q, ref)
    kind === :sd && return _PAL.scale
    kind === :coef || return 0
    return q[1] > ref ? _PAL.pos : q[5] < ref ? _PAL.neg : _PAL.null
end

const _COLS = ["Estimate", "Est.Error", "l-95% CI", "u-95% CI", "Rhat", "Bulk_ESS", "Tail_ESS"]

function _render(io, rows, nchains)
    num = Matrix{Any}(undef, length(rows), 7)
    forest, spark = Any[], Any[]
    worst = (rhat=1.0, ess=Inf)
    for (k, (_, _, x, kind, ref)) in enumerate(rows)
        q = Tuple(quantile(x, [0.025, 0.25, 0.5, 0.75, 0.975]))
        dg = _diag(x, nchains)
        worst = (rhat=max(worst.rhat, dg.rhat), ess=min(worst.ess, dg.bulk, dg.tail))
        t = _tone(kind, q, something(ref, 0.0))
        low = 100 * nchains
        ess(e) = (n = round(Int, e); _cell(_sty(io, n; color=n < low ? _PAL.bad : nothing, bold=n < low)))
        num[k, :] = Any[_cell(_sty(io, _f3(mean(x)); color=t in (_PAL.pos, _PAL.neg) ? t : nothing, bold=true)),
                        _f3(std(x)), _f3(q[1]), _f3(q[5]),
                        _cell(_sty(io, _f2(dg.rhat); color=dg.rhat > 1.1 ? _PAL.bad : dg.rhat > 1.01 ? _PAL.amber : nothing,
                                   bold=dg.rhat > 1.1)), ess(dg.bulk), ess(dg.tail)]
        push!(forest, kind === :none ? "" : _cell(_forest(io, q, ref, t == 0 ? _PAL.spark : t)))
        push!(spark, _cell(_sparkline(io, x, (q[1], q[5]))))
    end
    labels = [r[2] for r in rows]
    local s
    for (fo, sp) in ((true, true), (true, false), (false, false))
        data = hcat(num, (fo ? [forest] : [])..., (sp ? [spark] : [])...)
        lab = vcat(_COLS, fo ? ["95% interval"] : String[], sp ? ["posterior"] : String[])
        s = sprint(; context=IOContext(io, :displaysize => (10_000, 10_000))) do o
            pretty_table(o, data; column_labels=[lab], row_labels=labels, table_format=_TABLE_FORMAT,
                         style=_TABLE_STYLE, alignment=vcat(fill(:r, 7), fill(:l, size(data, 2) - 7)),
                         fit_table_in_display_horizontally=false, fit_table_in_display_vertically=false)
        end
        _vwidth(s) <= _termwidth(io) && break
    end
    return chomp(s), worst
end

Base.show(io::IO, f::TerritoryFit) =
    print(io, "TerritoryFit(", f.options.integrated ? "integrated" : "capture-recapture only", ", ",
          join(f.data.terms, " + "), ")")

function Base.show(io::IO, ::MIME"text/plain", f::TerritoryFit)
    d, o = f.data, f.options
    kind = o.integrated ? "integrated: territory occupancy + capture-recapture" : "capture-recapture only"
    _title(io, "TerritoryFit", kind)
    _kv(io, "data", "$(nterritories(d)) territories" * _dot(io) * "$(_fmt(d.histories.nindividuals)) marked" *
                    _dot(io) * "$(first(d.years))–$(last(d.years))")
    _kv(io, "survival", "logit SB ~ " * _sty(io, join(d.terms, " + "); bold=true) *
                        (o.year_effects ? _note(io, " + ε[year]") : ""))
    o.integrated && _kv(io, "persistence", "logit φ = logit(SB + (1 − SB)γ)" * (o.kappa ? " + log κ" : ""))
    _kv(io, "draws", "$(f.nchains) chains × $(_fmt(ndraws(f) ÷ f.nchains))" * _dot(io) * uppercase(string(f.method)))
    rows = _fit_rows(f)
    worst = (rhat=1.0, ess=Inf)
    for sec in unique(first.(rows))
        t, w = _render(io, filter(r -> r[1] == sec, rows), f.nchains)
        worst = (rhat=max(worst.rhat, w.rhat), ess=min(worst.ess, w.ess))
        _section(io, sec, _vwidth(t))
        println(io, t)
    end
    println(io)
    nd = _divergences(f)
    _checks(io, [(worst.rhat <= 1.01, "max Rhat $(_f2(worst.rhat))"),
                 (worst.ess >= 100 * f.nchains, "min ESS $(round(Int, worst.ess))"),
                 (nd == 0, nd < 0 ? "divergences not recorded" : "$(nd) divergent transitions")])
end

function _divergences(f::TerritoryFit)
    for key in (:numerical_error, :divergent)
        try
            return round(Int, sum(f.chain[key]))
        catch
        end
    end
    return -1
end
