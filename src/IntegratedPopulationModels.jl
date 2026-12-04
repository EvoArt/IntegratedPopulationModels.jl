"""
    IntegratedPopulationModels

Integrated models of animal populations for PracticalBayes: several data sets
analysed jointly through the demographic rates they share.

The first is the integrated model of territory occupancy and capture-recapture
data of Badia-Boher, Schaub, Prommer & Kéry (2026, Methods Ecol. Evol.
17:3220): breeder survival drives both the fate of marked birds and the
persistence of occupied territories, so territory occupancy, which is cheap to
collect, sharpens estimates of how survival varies in space and time.

Three ways in:

- [`territory_survival`](@ref): give the histories, occupancy and covariates, get
  a fit with tables of survival by year, territory and covariate.
- [`territory_model`](@ref) and the likelihood components
  [`multistate_loglik`](@ref), [`dynamic_occupancy_loglik`](@ref),
  [`territory_persistence`](@ref) and [`territory_loglik`](@ref), for
  `@addlogprob!` in a larger PracticalBayes model.
- [`territory_gibbs`](@ref): a Gibbs sampler with the latent recruitment
  territories drawn by an exact kernel ([`RecruitmentSites`](@ref)).
"""
module IntegratedPopulationModels

using PracticalBayes
using PracticalBayes: AbstractGibbsKernel, ModelConditional
using Distributions
using DataFrames, Tables
import CSV
import StatsModels
using StatsModels: @formula, FormulaTerm, Term, apply_schema, schema, modelcols, coefnames, StatisticalModel
import StatsModels: coeftable
using StaticArrays: SVector
import ForwardDiff
using LogExpFunctions: logistic, logit
using Random: Random, AbstractRNG
using Statistics: mean, std, quantile
using Printf: @printf, @sprintf
import MCMCDiagnosticTools
using PrettyTables: pretty_table, TextTableFormat, TextTableStyle, AnsiTextCell, text_table_borders__unicode_rounded
using Crayons: Crayon

export AbstractLifeCycle, LifeCycle, lifecycle_parameters, CaptureHistories
export multistate_loglik, recruitment_probabilities
export territory_persistence, dynamic_occupancy_loglik
export TerritoryData, breeder_survival, territory_loglik, territory_model, territory_gibbs, RecruitmentSites
export territory_survival, TerritoryFit, coeftable, predict_survival, annual_survival, site_survival,
       colonization, precision_gain
export peregrines, hoopoe, hoopoe_cmr_loglik, hoopoe_productivity_loglik, hoopoe_count_loglik, hoopoe_ipm_loglik, HoopoeAbundance, hoopoe_ipm_model, hoopoe_ipm_gibbs, @formula

include("style.jl")
include("lifecycle.jl")
include("histories.jl")
include("occupancy.jl")
include("territory.jl")
include("gradient.jl")
include("fit.jl")
include("show.jl")
include("datasets.jl")
include("hoopoe.jl")

end
