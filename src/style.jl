# Terminal styling for the displays (show.jl), shared with DenoiseDNA and
# PracticalBayesianRegression: xterm-256 colours (the same in every modern
# terminal), written only when the IO has :color so sprint(), logs and files
# get plain text.

const _PAL = (pos=75, neg=209, null=246, scale=150, head=117, good=114, warn=221, amber=214, bad=203,
              key=245, rule=240, tail=239, spark=117, occ=114, empty=239)

_hascolor(io) = get(io, :color, false)::Bool

function _sty(io, s; color=nothing, bold::Bool=false)
    _hascolor(io) || return string(s)
    pre = (bold ? "\e[1m" : "") * (color === nothing ? "" : "\e[38;5;$(color)m")
    return isempty(pre) ? string(s) : string(pre, s, "\e[0m")
end

_vis(s) = textwidth(replace(string(s), r"\e\[[0-9;]*m" => ""))
_vwidth(s) = maximum(l -> _vis(l), split(s, '\n'); init=0)
_termwidth(io) = clamp(displaysize(io)[2], 40, 200)

function _fmt(n::Integer)
    s = string(abs(n))
    k = length(s)
    b = IOBuffer()
    n < 0 && print(b, '-')
    for (i, c) in enumerate(s)
        print(b, c)
        r = k - i
        r > 0 && r % 3 == 0 && print(b, ',')
    end
    return String(take!(b))
end
_f2(x) = @sprintf("%.2f", x)
_f3(x) = @sprintf("%.3f", x)

_title(io, name, rest) = println(io, _sty(io, name; color=_PAL.head, bold=true), _sty(io, " · "; color=_PAL.rule), rest)
const _KEY_W = 13
_kv(io, k, v) = println(io, _sty(io, "  " * rpad(k, _KEY_W); color=_PAL.key), v)
_note(io, s) = _sty(io, s; color=_PAL.key)
_dot(io) = _sty(io, " · "; color=_PAL.rule)

function _section(io, title, width)
    t = " " * title * " "
    println(io)
    println(io, _sty(io, "──"; color=_PAL.rule), _sty(io, t; color=_PAL.head, bold=true),
            _sty(io, repeat('─', max(2, width - 2 - textwidth(t))); color=_PAL.rule))
end

# glyphs with their own colour indices (0 = default), written as runs
function _glyphs(io, g::Vector{Char}, c::Vector{Int})
    b = IOBuffer()
    k = 1
    while k <= length(g)
        j = k
        while j < length(g) && c[j+1] == c[k]
            j += 1
        end
        s = String(g[k:j])
        print(b, c[k] == 0 ? s : _sty(io, s; color=c[k]))
        k = j + 1
    end
    return String(take!(b))
end

const _SPARK = ('▁', '▂', '▃', '▄', '▅', '▆', '▇', '█')

# values on a lo..hi scale as one glyph each
function _spark(io, v, lo, hi; color=_PAL.spark)
    g = [_SPARK[1+round(Int, 7 * (hi > lo ? clamp((x - lo) / (hi - lo), 0, 1) : 0.5))] for x in v]
    return _glyphs(io, g, fill(color, length(g)))
end

# a histogram of posterior draws; bins outside the 95% interval dimmed
function _sparkline(io, x, lim; nb=12)
    lo, hi = quantile(x, 0.005), quantile(x, 0.995)
    hi > lo || return _sty(io, repeat('▄', nb); color=_PAL.spark)
    cnt = zeros(Int, nb)
    for v in x
        lo <= v <= hi || continue
        cnt[min(nb, 1 + floor(Int, (v - lo) / (hi - lo) * nb))] += 1
    end
    m = maximum(cnt)
    g = [_SPARK[1+round(Int, 7 * n / m)] for n in cnt]
    c = [lim[1] <= lo + (k - 0.5) * (hi - lo) / nb <= lim[2] ? _PAL.spark : _PAL.tail for k in 1:nb]
    return _glyphs(io, g, c)
end

# ──━━━●━━── : thin 95%, thick 50%, dot at the median; ┊ marks the reference
# value (0 for coefficients, 1 for κ) when it is on the axis
const _FOREST_W = 19
_axpos(v, ax, W) = clamp(1 + round(Int, (v - ax[1]) / (ax[2] - ax[1]) * (W - 1)), 1, W)
function _row_axis(q, ref)
    lo, hi = q[1], q[5]
    w = hi - lo
    w > 0 || return (lo - 1.0, hi + 1.0)
    ref !== nothing && lo - 2w <= ref <= hi + 2w && return (min(lo, ref) - 0.05w, max(hi, ref) + 0.05w)
    return (lo - 0.1w, hi + 0.1w)
end
function _forest(io, q, ref, col)
    W = _FOREST_W
    ax = _row_axis(q, ref)
    p = v -> _axpos(v, ax, W)
    g = fill(' ', W)
    c = zeros(Int, W)
    for k in p(q[1]):p(q[5])
        g[k] = '─'; c[k] = col
    end
    for k in p(q[2]):p(q[4])
        g[k] = '━'; c[k] = col
    end
    if ref !== nothing
        if ax[1] < ref < ax[2]
            z = p(ref)
            g[z] = g[z] == '─' ? '┼' : g[z] == '━' ? '╋' : '┊'
            g[z] == '┊' && (c[z] = _PAL.rule)
        else
            ax[1] > ref && g[1] == ' ' && (g[1] = '◂'; c[1] = _PAL.rule)
            ax[2] < ref && g[W] == ' ' && (g[W] = '▸'; c[W] = _PAL.rule)
        end
    end
    m = p(q[3])
    g[m] = '●'; c[m] = col
    return _glyphs(io, g, c)
end

_cell(s) = occursin('\e', s) ? AnsiTextCell(s) : s

const _TABLE_FORMAT = TextTableFormat(; borders=text_table_borders__unicode_rounded,
                                      vertical_lines_at_data_columns=:none)
const _TABLE_STYLE = TextTableStyle(; table_border=Crayon(; foreground=_PAL.rule))

# ✓/✗ items on one line
function _checks(io, items)
    isempty(items) && return
    println(io, " ", join((ok ? _sty(io, "✓ "; color=_PAL.good) * s : _sty(io, "✗ " * s; color=_PAL.warn, bold=true)
                           for (ok, s) in items), _sty(io, "  ·  "; color=_PAL.rule)))
end
