const _DATA = joinpath(@__DIR__, "..", "data")

"""
    peregrines() -> (; histories, territory, occupancy, years, territories, territory_years)

Peregrine falcons in Hungary, 1997–2024: the case study of Badia-Boher, Schaub,
Prommer & Kéry (2026), from their Zenodo archive
(doi:10.5281/zenodo.22750198, CC BY 4.0).

- `histories`: 893 birds ringed as nestlings × 28 years, coded for
  [`LifeCycle`](@ref)`(first_breeding_age=2)`: 1 ringed as a nestling, 2 seen as
  a one-year-old, 3 seen breeding, 4 recovered dead, 5 not seen.
- `territory`: the territory each bird was seen breeding at (`missing` for the
  850 never seen breeding).
- `occupancy`: 146 territories × 28 years, 1 if a pair bred there.
- `years`: `1997:2024`.
- `territories`: one row per territory: `eagle_owl` (1 if an eagle owl
  territory lies within 2 km).
- `territory_years`: one row per territory and year: `occupied`, `arable` (the
  proportion of arable land within 4 km) and `arable_z` (`arable` standardised
  within each year, the covariate of the original analysis).

```julia
data = peregrines()
fit = territory_survival(data.histories, data.occupancy; data.territory, data.years,
                         sites=data.territories, site_years=data.territory_years,
                         survival=@formula(S ~ eagle_owl + arable_z))
```
"""
function peregrines()
    dir = joinpath(_DATA, "peregrines")
    h = CSV.read(joinpath(dir, "histories.csv"), DataFrame)
    years = parse.(Int, names(h)[3:end])
    histories = Matrix{Int}(h[:, 3:end])
    territory = Vector{Union{Missing,Int}}(h.territory)
    territories = CSV.read(joinpath(dir, "territories.csv"), DataFrame)
    territory_years = CSV.read(joinpath(dir, "territory_years.csv"), DataFrame)
    M = nrow(territories)
    occupancy = zeros(Int, M, length(years))
    for r in eachrow(territory_years)
        occupancy[r.territory, r.year - first(years) + 1] = r.occupied
    end
    return (; histories, territory, occupancy, years, territories, territory_years)
end
