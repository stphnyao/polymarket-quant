# Research scripts

One-off audits, validation harnesses, and diagnostic tools used during model
development. Not part of the daily production pipeline (predict, settle,
refresh) — keep here for reference + ad-hoc reruns.

## Validation / Benter framework

- `benter_full_validation.py` — full 7-check Benter validation (Δρ², α/γ
  joint regression, Tables 1-7, calibration, frequency stress, partition
  hygiene)
- `benter_bias_tables.py` — Tables 3/4/6/7 bias diagnostic
- `calibration_diagnostics.py` / `calibration_side_by_side.py` —
  binned p_model vs p_market vs actual win rate
- `feature_audit.py` — feature contribution audit (LOO Δlog-loss)

## Model exploration

- `walk_forward_eval.py` — leave-out-month walk-forward eval
- `forward_simulator.py` / `forward_simulator_models.py` — bet simulator
- `stress_test_frequency.py` / `stress_test_simulator.py` — multi-seed
  stability check across edge thresholds
- `strategy_hypothesis_tests.py` — pre-registered H1/H2/H3 tests
- `validate_extra_features.py` — spot-check extra features against
  known games

## Diagnostics

- `analyze_tail_losses.py` — high-disagreement losing-bet post-mortem
- `audit_pm_coverage.py` — PM market coverage gaps in 2025 backtest
- `diagnose_motivation_impact.py` — motivation-feature ablation
- `diagnostic_calibration.py` / `diagnostic_market_as_feature.py` /
  `diagnostic_threshold_failure.py` — assorted root-cause traces
- `team_inefficiency_eval.py` — per-team edge dispersion

To run any of these, invoke from the `mlb/` working directory; they all
import from `../scripts/` and read from `data/historical/`.
