# Changelog

## Unreleased

  - Add candidate summaries, result and belief lookup by ID, and warm starts for revised fits.
  - Display candidate fits and belief checks as tables in the REPL and documentation.
  - Add comparative scalar prior density plots through an optional Makie extension.
  - Support `preserve_marginals=true` for any named pair in an independent reference prior.
  - Support joint interval-probability tilting of named independent priors.
  - Restore batched draws for named tilted priors.
  - Preserve tilted-prior reports, numerical evidence, and validation through selection and saved sessions.
  - Add analytic bounded-KL reference-prior updates for interval probabilities.
  - Add scalar continuous bounded-KL projection with explicit normalization evidence.
  - Add finite bounded-KL projection with zero-mass and capped boundary solutions.
  - Preserve undefined population moments during sampled validation and stabilize correlation and R2D2 scales.
  - Distinguish saved callback bodies and preserve linear-range lengths.
  - Reuse compound-prior factors when computing coordinate Jacobians.
  - Add continuous compound shrinkage priors with joint latent scales, fitting, saved sessions, and noncentred Plaice coordinates.
  - Add positive, heavy-tailed, simplex, and multivariate Student-t families with fixed-parameter options.
  - Evaluate Dirichlet and Student-t marginals and component quantiles analytically.
  - Elicit predictive observations through conditional measures or explicit RNG simulators.
  - Save and restore fitted sessions, revisions, selections, and callback provenance as versioned TOML.
  - Preserve sampling plans during validation and compare candidates with simultaneous uncertainty bounds.
  - Add concise report displays, summary rows, and cross-belief consistency diagnostics.
  - Accept a single named parameter record as a candidate start.
  - Export supported priors as formatted FlatPPL expressions, with a standalone counting-model example.
  - Add named parameter beliefs, standard family adapters, array judgments, and explicit joint composition.
  - Support shared sampled evaluation, partial bounds, and fixed marginal selections.
  - Add the initial fitting, comparison, validation, and explicit-selection workflow.
  - Add optional Optimization and Plaice integrations, with scalar and Wren examples.
  - Work around Enzyme's copy rule for the read-only joint-prior example.
