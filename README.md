# IntegratedPopulationModels.jl

[![CI](https://github.com/EvoArt/IntegratedPopulationModels.jl/actions/workflows/CI.yml/badge.svg?branch=master)](https://github.com/EvoArt/IntegratedPopulationModels.jl/actions/workflows/CI.yml?query=branch%3Amaster)
[![Coverage](https://codecov.io/gh/EvoArt/IntegratedPopulationModels.jl/branch/master/graph/badge.svg)](https://codecov.io/gh/EvoArt/IntegratedPopulationModels.jl)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://EvoArt.github.io/IntegratedPopulationModels.jl/dev/)

Integrated models of animal populations, for
[PracticalBayes.jl](https://github.com/EvoArt/PracticalBayes.jl): several data sets analysed
together through the demographic rates they share.

The first is the integrated model of territory occupancy and capture-recapture data of
[Badia-Boher, Schaub, Prommer & Kéry (2026)](https://doi.org/10.1111/2041-210x.70430).
Breeder survival drives both the fate of marked birds and the persistence of occupied
territories, so territory occupancy, which is cheap to collect over large areas, sharpens
estimates of how survival varies in space and time.

## Put the data in, get answers out

```julia
using IntegratedPopulationModels

data = peregrines()      # Hungarian peregrine falcons, 1997–2024 (the paper's case study)
fit = territory_survival(data.histories, data.occupancy; data.territory, data.years,
                         sites=data.territories, site_years=data.territory_years,
                         survival=@formula(S ~ eagle_owl + arable_z))

predict_survival(fit, (eagle_owl=[0, 1], arable_z=[0, 0]))   # survival with and without eagle owls
annual_survival(fit)                                          # year by year
site_survival(fit)                                            # territory by territory
cmr = territory_survival(...; integrated=false)               # capture-recapture alone
precision_gain(fit, cmr)                                      # how much the occupancy data add
```

Capture histories are an `individuals × years` matrix of codes for a
`LifeCycle(first_breeding_age=…, recoveries=…)`; occupancy a `territories × years` matrix
(`missing` for years not surveyed); covariates are tables per territory and per
territory-year. Individuals never seen breeding have an unknown territory, which is summed
out exactly.

## Plug into PracticalBayes

The model is built from likelihood components that go straight into `@addlogprob!`, so a
larger model (counts, productivity, a full spatial IPM) adds terms around them:

| component | what it is |
|---|---|
| `multistate_loglik(histories, lifecycle, θ, SB)` | multistate capture-recapture-recovery, latent states summed out, unknown territories summed out |
| `dynamic_occupancy_loglik(z, ψ1, φ, γ)` | dynamic occupancy, unsurveyed years summed out |
| `territory_persistence(SB, γ, κ)` | `logit φ = logit(SB + (1 − SB)γ) + log κ` |
| `territory_loglik(data, pars)` | the joint likelihood of the integrated model |
| `territory_model(data)` | the whole model, for NUTS |
| `territory_gibbs(data)` | latent recruitment territories drawn by the `RecruitmentSites` Gibbs kernel, NUTS for the rest |

The capture-recapture likelihood runs forward only to each individual's last sighting and
takes the rest from one backward "never seen again" pass per territory, so summing out the
territory of hundreds of unmarked-at-breeding individuals stays cheap. It agrees with the
authors' NIMBLE likelihood to rounding error (see the tests).

## Full IPM example: hoopoe

The package also includes the IPMbook hoopoe streams (counts, capture histories
and productivity) and a teaching model that links them through adult survival
and annual population growth:

```julia
using IntegratedPopulationModels, PracticalBayes

data = hoopoe()
model, sampler = hoopoe_ipm_gibbs(data; K=300)
chain = sample(model, sampler, 1200; n_adapts=600, discard_initial=600)
```

`hoopoe_ipm_loglik` exposes the combined component for custom PracticalBayes
models. See the data README for attribution and licensing.