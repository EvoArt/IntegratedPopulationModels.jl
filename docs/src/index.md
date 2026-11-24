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

## API

```@autodocs
Modules = [IntegratedPopulationModels]
```
