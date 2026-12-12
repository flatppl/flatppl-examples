# posteriorDB

FlatPPL ports of models from
[posteriorDB revision 91027f9](https://github.com/stan-dev/posteriordb/tree/91027f9cdd13b7e76283fec3f2898f59d4b83ec4).
The original JSON files live in [`data/`](data). Each model loads its data
relative to its own file with `load_data`.

The [playground collection](../collections.json) includes models that sample quickly on a CPU. The larger
`GLMM_Poisson_model`, `Mh_model`, `gp_pois_regr`, `irt_2pl` and
`radon_variable_intercept_slope_noncentered` remain available in this repository.

| Model | Description | Parameters |
|---|---|---:|
| [Rate_1_model](Rate_1_model.flatppl) | Binomial rate | 1 |
| [Rate_4_model](Rate_4_model.flatppl) | Binomial rate with a prior-only comparison | 2 |
| [GLM_Binomial_model](GLM_Binomial_model.flatppl) | Binomial regression with a quadratic trend | 3 |
| [GLM_Poisson_model](GLM_Poisson_model.flatppl) | Poisson regression with a cubic trend | 4 |
| [GLMM_Poisson_model](GLMM_Poisson_model.flatppl) | Poisson regression with year effects | 45 |
| [kidscore_interaction](kidscore_interaction.flatppl) | Regression with an interaction | 5 |
| [blr](blr.flatppl) | Bayesian linear regression | 6 |
| [arK](arK.flatppl) | Autoregression on five observed lags | 7 |
| [eight_schools_centered](eight_schools_centered.flatppl) | Centered hierarchical Normal model | 10 |
| [Mh_model](Mh_model.flatppl) | Capture-recapture with individual effects | 388 |
| [gp_regr](gp_regr.flatppl) | Gaussian process regression | 3 |
| [dogs_hierarchical](dogs_hierarchical.flatppl) | Avoidance learning with observed trial histories | 2 |
| [low_dim_gauss_mix](low_dim_gauss_mix.flatppl) | Two-component Gaussian mixture with ordered means | 5 |
| [M0_model](M0_model.flatppl) | Capture-recapture with a shared capture probability | 2 |
| [Mb_model](Mb_model.flatppl) | Capture-recapture with a behavioral response | 3 |
| [Mt_model](Mt_model.flatppl) | Capture-recapture with occasion-specific detection | 4 |
| [arma11](arma11.flatppl) | ARMA(1,1) with observed history | 4 |
| [garch11](garch11.flatppl) | GARCH(1,1) conditional volatility | 4 |
| [Survey_model](Survey_model.flatppl) | Binomial surveys with a shared, marginalized population size | 1 |
| [wells_dist](wells_dist.flatppl) | Logistic regression on distance | 2 |
| [dugongs_model](dugongs_model.flatppl) | Nonlinear growth curve | 4 |
| [logmesquite_logvolume](logmesquite_logvolume.flatppl) | Log–log regression of mesquite weight on canopy volume | 3 |
| [kilpisjarvi](kilpisjarvi.flatppl) | Trend in Arctic summer temperatures | 3 |
| [sesame_one_pred_a](sesame_one_pred_a.flatppl) | Encouragement and Sesame Street viewing | 3 |
| [nes_logit_model](nes_logit_model.flatppl) | Presidential vote and income | 2 |
| [logearn_logheight_male](logearn_logheight_male.flatppl) | Earnings by height and sex | 4 |
| [surgical_model](surgical_model.flatppl) | Partially pooled mortality across twelve hospitals | 14 |
| [seeds_stanified_model](seeds_stanified_model.flatppl) | Seed germination by seed type, root extract and plate | 26 |
| [losscurve_sislob](losscurve_sislob.flatppl) | Insurance loss development across underwriting cohorts | 15 |
| [rats_model](rats_model.flatppl) | Individual growth trajectories from repeated weights of 30 rats | 65 |
| [pilots](pilots.flatppl) | Flight ratings with crossed crew and scenario effects | 18 |
| [diamonds](diamonds.flatppl) | Diamond prices from 24 physical and grading predictors | 26 |
| [bones_model](bones_model.flatppl) | Skeletal maturity from ordinal bone grades | 13 |
| [prophet](prophet.flatppl) | Package downloads with trend changes and seasonality | 62 |
| [accel_splines](accel_splines.flatppl) | Motorcycle impact acceleration with splines for both mean and noise | 82 |
| [multi_occupancy](multi_occupancy.flatppl) | Butterfly occupancy and detection across sites and repeat visits | 106 |
| [hmm_example](hmm_example.flatppl) | Two-state hidden Markov model, forward filter | 6 |
| [gp_pois_regr](gp_pois_regr.flatppl) | Latent Gaussian process with Poisson counts | 13 |
| [irt_2pl](irt_2pl.flatppl) | Two-parameter item response theory | 144 |
| [radon_variable_intercept_slope_noncentered](radon_variable_intercept_slope_noncentered.flatppl) | Varying intercepts and slopes by county | 175 |
| [lotka_volterra](lotka_volterra.flatppl) | Hudson's Bay hare and lynx populations | 8 |
| [one_comp_mm_elim_abs](one_comp_mm_elim_abs.flatppl) | Absorption and saturating elimination in one compartment | 4 |
| [hmm_drive_0](hmm_drive_0.flatppl) | Basketball drives from speed and distance to the hoop | 6 |
| [sir](sir.flatppl) | Waterborne transmission and weekly infection counts | 4 |
| [soil_incubation](soil_incubation.flatppl) | Carbon release from two interacting soil pools | 6 |
| [ldaK2](ldaK2.flatppl) | Two topics in three documents | 7 |
| [accel_gp](accel_gp.flatppl) | Motorcycle acceleration with Gaussian processes for mean and log scale | 66 |
| [election88_full](election88_full.flatppl) | Voting in the 1988 US presidential election | 90 |
| [uk_drivers_state_space](uk_drivers_state_space.flatppl) | UK road casualties with a local level and seasonal effects | 389 |
| [grsm_latent_reg_irt](grsm_latent_reg_irt.flatppl) | Science attitudes on a shared rating scale | 408 |
| [gpcm_latent_reg_irt](gpcm_latent_reg_irt.flatppl) | Partial credit on the TIMSS mathematics assessment | 530 |

Every model exposes `Pi_prior`, `Pi_post`, and `Pi_post_domain`.
`Pi_post_input` gives an example point for evaluating the posterior.
For example, save this query beside the models:

```flatppl
m = load_module("eight_schools_centered.flatppl")
point = elementof(m.Pi_post_domain)
inputs = point
outputs = logdensityof(m.Pi_post, point)
```

Compile the query with `flatppl stablehlo query.flatppl`, or load it through
[flatppl-python](https://flatppl.org/flatppl-python/).
`query.compile_transformed(logdensity=True)` supplies the unconstrained
target and both coordinate transforms for BlackJAX, including the Jacobian
inside StableHLO. For models that import the ODE module, run `flatppl prepare <model.flatppl>`
once to cache its pinned community solver.

Three models use fourth-order Runge–Kutta. `lotka_volterra` integrates
log populations in five steps per year. `one_comp_mm_elim_abs` takes 16
steps concentrated near the dose and two per later observation interval.
Over 10,000 posteriorDB draws per model, the maximum absolute log-density
differences from a tight DOP853 solve were 0.00290 and 0.000151, respectively.
Increase `substeps` to check accuracy elsewhere. For absorption, also
increase `initial_steps` to refine the first interval.

`sir` takes 28 steps in the first week and seven per week thereafter.
Across 1,000 pilot draws, its largest absolute log-density difference from
DOP853 was 0.00027. `soil_incubation` uses the exact two-pool solution.

Use NUTS for the ODE models. Check divergences and compare chains. If the
absorption fit diverges, try a target acceptance of 0.99. The positive rates
in `lotka_volterra` and the four positive parameters in `one_comp_mm_elim_abs`
retain Stan's Normal and Cauchy densities on the positive half-line.

The centered eight-schools model has funnel geometry.
The supplied starting points do not establish sampler convergence.

`kidscore_interaction` and `wells_dist` use Lebesgue measure for unbounded
coefficient priors, joined with a proper scale prior for Kidscore.
Use NUTS, RAM or slice sampling for these models and `hmm_example`.
Use NUTS for `logmesquite_logvolume`, `garch11`, `kilpisjarvi`, `sesame_one_pred_a`,
`nes_logit_model`, `logearn_logheight_male` and `rats_model`, which also have flat prior components.
NUTS also works well for `losscurve_sislob` and `seeds_stanified_model`, where
default AMIS concentrated its weight on a few draws. For `surgical_model`,
use NUTS and check the divergence count.

Use NUTS for `pilots`, `diamonds`, `bones_model`, `prophet`, `multi_occupancy`
and `accel_splines`. For butterfly occupancy and motorcycle acceleration, start with target
acceptance 0.90. The motorcycle spline can still produce divergences and reach
the tree depth limit. Compare chains before interpreting the acceleration curve.

Use NUTS for `hmm_drive_0` and both latent regression IRT models.
For `accel_gp`, try target acceptance 0.98 and maximum tree depth 11.
Its level is the mean fitted acceleration over the first 21 observations.

Compare chains before interpreting the fitted word probabilities in `ldaK2`.
Exchanging the topic labels alone cannot explain all the modes.
The level and seasonal effects in `uk_drivers_state_space` can mix slowly.
Use NUTS or RAM for this model because its flat priors preclude AMIS.
The default NUTS runs for `soil_incubation` and `election88_full` produced
divergences. Treat their summaries as provisional.

AMIS works well for the Gaussian mixture. RAM can remain in a secondary mode
from prior initialization, so compare chains before trusting its summaries.

These preserve the original posteriorDB posterior laws, including the GP
covariance's `sigma` diagonal term. They do not adopt
Wren's additional Kidscore/GLMM priors or its wider GLMM coefficient bound.

FlatPPL normalizes the half-Normal and half-Cauchy priors. The resulting
log density exceeds Stan's by `log(2)` for `arK`, `blr`,
`eight_schools_centered`, `kidscore_interaction`, `arma11`, `gp_pois_regr`, and `seeds_stanified_model`, by `2*log(2)` for
`gp_regr`, and by `3*log(2)` for `irt_2pl` and
`radon_variable_intercept_slope_noncentered`. Normalizing the bounded Uniform priors adds
`-log(40) - 3*log(20)` for `GLM_Poisson_model` and `-log(5)` for `Mh_model`.
The ordered mixture adds `3*log(2)` from its ordered means and two half-Normal scales.
Stan starts the forward recursions in `hmm_example` and `hmm_drive_0` with
weight one per state. Uniform initial probabilities add `-log(2)`.
Grouping words in `ldaK2` adds multinomial coefficients to the likelihood.
The two IRT models document the normalizing constants of their zero-sum priors.
These fixed offsets leave the posterior laws and gradients unchanged.
`uk_drivers_state_space` uses successive scale gaps, seasonal innovations
and bounded level fractions. `election88_full` groups 11,566 Bernoulli
observations into 1,458 cells with identical predictors. It preserves the
individual vote likelihood.
`garch11` fits `variance_fraction = beta1 / (1 - alpha1)`. The
score in that coordinate adds `log(2) + log(1 - alpha1)` to Stan's score
at the matching physical weights. The first term normalizes the uniform
triangle prior and the second is the coordinate Jacobian.
`kilpisjarvi` centers calendar year and `logearn_logheight_male` centers log height.
Their intercepts correspond to Stan's intercepts after a translation with unit Jacobian.
Use float64 for the earnings example in `flatppl-python`. Its float32 gradient
exceeds the reference tolerance near the fitted coefficients.

`pilots` and `multi_occupancy` use standardized Normal effects. The butterfly
model expresses the occupancy–detection correlation as `2 * rho01 - 1`.
In Stan's coordinates, the pilot, butterfly and Prophet log densities differ
from Stan's by `-3 * log(100)`, `log(2)` and `log(2)`, respectively.
Use float64 for gradient comparisons on `diamonds`, `prophet` and `accel_splines`.

The [testsuite corpus](https://github.com/flatppl/flatppl-testsuite/tree/main/corpora/posteriordb)
holds original Stan sources and independent density/gradient checks at
three points per model for a subset of this collection. It omits `gp_pois_regr`: a jitter of `1e-10` on a
nearly singular covariance makes its gradients depend on Cholesky roundoff,
and float32 cannot represent the jitter. Data retain posteriorDB's
[BSD license](LICENSE).
