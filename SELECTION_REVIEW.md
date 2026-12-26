# Selection history — ForecastGen v2.1

The initial exploratory NLinear/raw-FGAN internal run selected alpha = 0.0. This was not the final v2.1 model-selection result. Subsequent internal validation showed architecture-dependent augmentation utility; the fixed global ResidualMLP was selected before the outer evaluation, and the v2.1 validation protocol selected alpha = 0.25.

The initial exploratory result files are intentionally excluded from this clean release because they were superseded and are not part of the final predeclared result set. The model-selection decision and its implications remain disclosed here and in `PROTOCOL_DECISIONS.md`. The completed outer-test results are reported separately in `OUTER_TEST_RESULTS.md`.

This release does not claim that FGAN is superior to matched MBB, and the internal validation results should not be described as independent confirmation.
