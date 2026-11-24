# Hungarian peregrine falcons, 1997–2024

Source: Badia-Boher, J. A., Schaub, M., Prommer, M., & Kéry, M. (2026). Supplementary
material to "An integrated model of territory occupancy and mark-recapture data for
estimating spatial variation in survival". Zenodo, doi:10.5281/zenodo.22750198.
Licence: CC BY 4.0. Paper: Methods in Ecology and Evolution 17:3220–3232,
doi:10.1111/2041-210x.70430. Data collected by MME-BirdLife Hungary and the Hungarian
Peregrine Falcon Conservation Working Group.

Converted from `data_peregrine.RData` with no change to the values:

- `histories.csv`: `ch` (one row per bird, one column per year) and `recvec`
  (`territory`, empty when the bird was never seen breeding). Codes: 1 ringed as a
  nestling, 2 seen as a one-year-old, 3 seen breeding, 4 recovered dead, 5 not seen.
- `territories.csv`: `eo` (`eagle_owl`).
- `territory_years.csv`: `z` (`occupied`) and `arable` in long format. `arable_z` is the
  standardised value of the original (`scale()` by year); `arable` is the proportion,
  recovered from the stored centre and scale. The original `arable` matrix has a 147th
  row, which the authors' model does not use; it is dropped here.
