# Chromophore-aware head — pass criteria (written before launch, 2026-12-24)

Question: is FluorCode's chromophore-aware pooling (not scale) the missing
ingredient for out-of-distribution brightness prediction?

Head = learned additive bias (init 3.0) on attention logits at the chromophore
triad (X-[YWFH]-G, located by motif nearest avGFP pos 65; 545/593 located;
per-split test coverage color 87% / family 99% / id50 60% / id30 25%).

The chromophore head COUNTS AS "the fix" on a shift split only if ALL hold:
  1. clears the naive floor in BOTH MAE and R^2,
  2. Spearman CI excludes zero in the correct (positive) direction,
  3. top-10 retrieval significant (hypergeometric p < 0.05),
  4. stable across the 3 seeds,
  AND 5. beats the generic head (6b2c153c) on that split,
  AND 6. beats the wrong-position control (gain is chromophore-specific).

If it only matches generic -> chromophore bias is NOT the missing ingredient;
the "scale is not the answer; neither is the specialized head" claim strengthens.
If wrongpos also improves -> the gain is not chromophore-specific.
Fair-test splits are color and family (high coverage); id30 bias is mostly
inactive (25%), so no strong claim is expected there either way.
