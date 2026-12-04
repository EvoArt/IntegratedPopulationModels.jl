```@meta
CurrentModule = IntegratedPopulationModels
```

# IntegratedPopulationModels.jl

Integrated models of animal populations for
[PracticalBayes.jl](https://github.com/EvoArt/PracticalBayes.jl): several data sets
analysed together through the demographic rates they share.

The first is the integrated model of territory occupancy and capture-recapture data of
[Badia-Boher, Schaub, Prommer & Kéry (2026)](https://doi.org/10.1111/2041-210x.70430).
Breeder survival `SB` drives the fate of marked breeders and the persistence of occupied
territories,

```math
\operatorname{logit} \varphi_{s,t} = \operatorname{logit}\bigl(S_{B,s,t} + (1 - S_{B,s,t})\,\gamma_t\bigr) + \log\kappa,
```

so occupancy data from territories whose owners were never marked inform survival too.
`κ` absorbs breeding dispersal (κ < 1) and fast refilling of vacated territories (κ > 1).

## Put the data in, get answers out

```julia
using IntegratedPopulationModels

data = peregrines()
fit = territory_survival(data.histories, data.occupancy; data.territory, data.years,
                         sites=data.territories, site_years=data.territory_years,
                         survival=@formula(S ~ eagle_owl + arable_z))
predict_survival(fit, (eagle_owl=[0, 1], arable_z=[0, 0]))
```

## Counts, capture histories and productivity

`hoopoe()` loads the IPMbook data. `hoopoe_ipm_model` and
`hoopoe_ipm_gibbs` fit the teaching model; `hoopoe_ipm_loglik` and its
capture-history, productivity and count components can be combined in custom
models. See [IPMbook](https://github.com/mikemeredith/IPMbook) for the original
published analyses and data attribution.

```julia
using IntegratedPopulationModels, PracticalBayes

data = hoopoe()
model, sampler = hoopoe_ipm_gibbs(data; K=300)
chain = sample(model, sampler, 1200; n_adapts=600, discard_initial=600)
```

## API

```@autodocs
Modules = [IntegratedPopulationModels]
```
