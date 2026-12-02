"""
    Credence

Expert-guided prior elicitation for Julia.
"""
module Credence

using HeterogeneousComputing:
    GenContext, get_rng, get_precision, get_compute_unit, allocate_array
using MeasureBase
using LinearAlgebra
import InverseFunctions: inverse
import ChangesOfVariables: with_logabsdet_jacobian
using Random: Random, AbstractRNG, rand, Xoshiro
using VarNames: VarNames, VarName, getvalue, getsym, getoptic, subsumes
import StatsAPI: fit
import Base: unlock
using Statistics: Statistics, mean, std, cov, cor, var, quantile
using QuadGK: quadgk
import TOML, SHA

export Probability, Quantile, Mean, Std, Statistic, Estimate, evaluate
export Hard, Approximate, AtLeast, AtMost, Between, EqualTo
export Candidate, Elicitation, Evaluate, FitResult, FitReport, fit, compare
export Analytic, MonteCarlo, Check, Validation, validate, select, measure
export Joint, Derived, Correlation, Covariance, CorrelationMatrix, CovarianceMatrix
export NormalFamily, LogNormalFamily, ScaledBetaFamily, TruncatedFamily, IIDFamily
export MvNormalFamily, MvLogNormalFamily, Independent, AllCombinations, unlock
export diagnostics, flatppl
export fit_summary, belief_summary, candidate_summary, priorplot
export GammaFamily, WeibullFamily, ExponentialFamily, StudentTFamily, CauchyFamily
export LaplaceFamily,
    HalfNormalFamily, HalfStudentTFamily, DirichletFamily, MvStudentTFamily
export Predictive, save_session, load_session
export HorseshoeFamily, RegularizedHorseshoeFamily, R2D2Family, DirichletLaplaceFamily
export GroupHorseshoeFamily, FunctionalHorseshoeFamily, MultiplicativeGammaFamily
export NormalGammaFamily, GeneralizedDoubleParetoFamily

export BoundedKL, TiltReport, tilt
export Quadrature, Expectation, logdensity_estimate
export FiniteReference

include("statistics.jl")
include("beliefs.jl")
include("targets.jl")
include("fitting.jl")
include("families.jl")
include("compound.jl")
include("compound/horseshoe.jl")
include("compound/r2d2.jl")
include("compound/dirichlet_laplace.jl")
include("compound/group_horseshoe.jl")
include("compound/functional_horseshoe.jl")
include("compound/multiplicative_gamma.jl")
include("compound/normal_gamma.jl")
include("compound/generalized_double_pareto.jl")
include("composition.jl")
include("recordmap.jl")
include("evaluation.jl")
include("compound_moments.jl")
include("validation.jl")
include("reporting.jl")
include("tilting.jl")
include("display.jl")
include("tilting_joint.jl")
include("tilting_continuous.jl")
include("tilting_finite.jl")
include("flatppl.jl")
include("tilting_flatppl.jl")
include("compound_flatppl.jl")
include("persistence.jl")
include("tilt_persistence.jl")

end
