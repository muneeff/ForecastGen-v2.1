# Protocol decisions — ForecastGen v2.1

1. The current release uses M3 Monthly only and a 342-series short cohort after reserving the official 18-month horizon.
2. Forecast context is 12 monthly observations; horizon is 18; each training/generation window is 30 points.
3. Internal validation reserves the last 18 development observations. The official outer horizon is physically absent from the selection JSON.
4. Normalization, descriptor scaling, FCM fitting, FGAN, and synthetic quality filtering use only training observations/windows within the current stage.
5. Global training batches balance series owners before sampling windows.
6. The predictor for v2.1 is a fixed ResidualMLP (12→64→64→18, GELU, LayerNorm, dropout 0.1, last-value residual path). NLinear is retained only as a historical sensitivity result; the initial NLinear run selected alpha 0.0.
7. FGAN uses a conditional residual 1D CNN WGAN-GP, three FCM memberships, EMA, and ACF/first-difference auxiliary matching. No Lyapunov exponent or formal stability claim is made.
8. Synthetic quality filter: use nine window descriptors, standardized on real training windows; retain candidates whose nearest-real distance lies between q10 and q90 of the real leave-one-out nearest-neighbour distance distribution. This heuristic is fitted separately at each stage using training only.
9. MBB uses six-point blocks, generates equal candidate counts per series, and receives the exact same quality filter as FGAN.
10. For direct Real+FGAN versus Real+MBB comparisons, the two filtered pools are downsampled to equal candidate counts. Synthetic-only uses the full filtered FGAN pool.
11. Candidate ratios are {0, 0.25, 0.5, 1, 2}; a positive alpha is selected only if it improves over Real-only by more than one paired standard error on internal validation.
12. Current internal validation selected alpha=0.25. This is not external confirmation. Mean seasonal MASE: Real-only 0.95108; Real+FGAN 0.93321; Real+MBB 0.93823; Synthetic-only 0.97620.
13. Internal comparison FGAN vs Real-only is strong on validation. FGAN vs MBB has a small mean advantage but is not significant after Holm correction; avoid claiming confirmed superiority over MBB.
14. The final outer evaluation is a one-time independent test using ten new seeds, with the selected alpha as the primary policy and the predeclared positive alpha grid as secondary dose-response analyses. No settings may be tuned using outer-test results.
15. No domain-specific M3 conclusions are allowed without an independently verified domain crosswalk.


## Post-outer-test status (addendum; the frozen protocol above is unchanged)

The outer evaluation was completed for seeds 101–110. The selected alpha remained 0.25. At alpha 0.25, both FGAN and matched MBB had lower mean series-average MASE than Real-only after the predeclared Holm correction; the direct FGAN–MBB comparison was not significant. The results do not establish FGAN superiority or equivalence to MBB. See `OUTER_TEST_RESULTS.md` for the full results and scoped interpretation.
