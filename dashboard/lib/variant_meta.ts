// Per-sport variant labels + long-form descriptions. The dropdown in
// VariantSelector renders `${sportId}:${variant}` → label, and the
// description block under the dropdown renders `${sportId}:${variant}` →
// description. Keep these strings tight and concrete — they answer the
// user's "what's actually deployed and how is it trained?" question without
// scrolling.
//
// Adding a new sport variant: extend both maps with one entry each. The
// VariantSelector falls back to the bare variant string if no label is
// found, so missing entries fail loud rather than silent.

export const VARIANT_LABELS: Record<string, Record<string, string>> = {
  mlb: {
    A: "A · v1 CatBoost (legacy)",
    B: "B · scaffolding (legacy)",
    C: "C · ET 72-config ensemble",
    D: "D · H3 CatBoost (legacy)",
    D1: "D1 · D + career-vs-oppSP lineup (rolled back 5/17)",
    D2: "D2 · D HPs + lineup features (shadow + auto-trader)",
    D12: "D12 · 3-arch MLP ensemble (PROD)",
  },
  nba: {
    v20: "v20 · TabPFN + RAPM + Kalman (PROD)",
  },
  wnba: {
    v1: "v1 · CatBoost rolling team-form (PROD)",
  },
  atp: {
    prod: "ATP · per-tour CatBoost + iso + α/γ (PROD)",
  },
  wta: {
    prod: "WTA · per-tour CatBoost + iso + α/γ — Clay Discord (PROD)",
  },
  lol: {
    v8: "v8 · LightGBM (legacy)",
    v8c: "v8c · XGBoost + player features (PROD)",
  },
};

export const VARIANT_DESCRIPTIONS: Record<string, Record<string, string>> = {
  mlb: {
    A:
      "Legacy v1 CatBoost (50/3/0.05/3) on the canonical 87 features. " +
      "No isotonic calibration. α/γ fit on the first half of 2025 PM data " +
      "(S2). Kept for back-compat / comparison only — not the active model.",
    B:
      "Scaffolding variant for feature experiments. CatBoost on 97 features " +
      "(canonical + T1.3 + T4.18/19/20 add-ons), with isotonic. Cal trained " +
      "on full 2026 PM data (in-sample for α/γ). Not deployed.",
    C:
      "Extra Trees 72-config ensemble (n_estimators ∈ {300,500,1000} × depth " +
      "{4,5,6,8} × min_samples_leaf {20,30,50} × max_features {sqrt,0.5}). " +
      "91 features = canonical + 4 SP previous-year residual-luck features. " +
      "Walk-forward panel α/γ over 5 months of 2025 monthly OOF predictions.",
    D:
      "H3 CatBoost (200/3/0.02/3) trained on 2019-2024 pre-PM era. 88-feature " +
      "set. Iso + α/γ refit DAILY on ALL prior settled PM data (online " +
      "walk-forward analog). Was the production primary 2026-05-12 → 2026-05-15. " +
      "Now demoted to shadow for forward comparison vs D1.",
    D1:
      "D1 = D + 5 lineup-career-vs-oppSP-hand features. Rolled back " +
      "2026-05-17 after 5-fold CV head-to-head showed D wins every " +
      "metric. The D1 promotion was based on a methodology-fortunate " +
      "point estimate.",
    D2:
      "D2 = D hyperparameters + 5 lineup-career features with " +
      "n_pa>=1500 shrinkage on the rate features. PROMOTED 2026-05-17 " +
      "after robust multi-seed p=0.016 on PnL/$. Demoted to shadow " +
      "2026-05-19 in favor of D12. Still runs alongside D12 because " +
      "d2_auto_trade.py reads paper_trades.csv looking for variant=D2 " +
      "rows to execute real-money $1 trades.",
    D12:
      "D12 = 3-arch MLP mini-ensemble on D2's 93 features. Three " +
      "PyTorch MLPs with hidden=[128,64,32]/[256,128,64]/[64,32] and " +
      "dropout 0.20/0.25/0.10. Predictions averaged across the three " +
      "for variance reduction. Same iso + α/γ blend as D2 (α≈+0.82, " +
      "γ≈+0.25). PROMOTED 2026-05-19 after passing 5-fold time-series " +
      "CV: won 3/5 PnL + 3/5 AUC folds vs D2; stacked OOS AUC blend " +
      "+0.0029, log-loss -0.0006, PnL/$ better at every threshold " +
      "(especially +0.21 at thr=0.06 and +0.27 at thr=0.10). Bootstrap " +
      "CI on Δ-logloss [-0.003, +0.004] still crosses zero — " +
      "directional win, not statistically clean. Auto-trader stays " +
      "on D2 for real-money safety until 30+ days of forward D12 " +
      "paper-trade history confirm.",
  },
  nba: {
    v20:
      "Variant v20 deployed since 2026-05-09. TabPFN transformer foundation " +
      "model on top of strict per-season RAPM, Kalman team-strength filter, " +
      "EWMA rolling features, and min-weighted /48 normalization. No DARKO. " +
      "α/γ blend fit on Benter Sample 2, then frozen for serving. Honest " +
      "forward expectation: PnL/$ 0.5–0.7× the backtest. Paper-trade only " +
      "on the VPS — no live-money execution.",
  },
  wnba: {
    v1:
      "CatBoost on a rolling team-form feature set built from a 2018–2024 " +
      "pool (n≈1,706), with iso + α/γ fit on a 2025 walk-forward panel. " +
      "Per-game cadence; no per-quarter splits. Scaffolding sport — paper-" +
      "trade only as of now, live-money target end-May 2026.",
  },
  atp: {
    prod:
      "Per-tour CatBoost with Optuna-tuned HPs (iter=400, depth=5, lr=0.020, " +
      "tuned on Clay PnL/$ objective 2026-05-17). Features: 69-dim canonical " +
      "+ Elo + SERVE_ADV + COMPLETENESS + p1_rank_missing/p2_rank_missing " +
      "flags (added 2026-05-18 after live -39.6% PnL exposed rank=999 " +
      "sentinel bug). Iso + α/γ refit DAILY on all prior PM. Cap=0.999 " +
      "(NO cap). HARD gates: PASS if idle >180d, career <20 matches, max " +
      "rank ≥250 (unranked/Challenger), or tier_ord <3 (below ATP 250/500). " +
      "Validated combined April+May OOS: 21 bets, 71% hit, +36% PnL/$, " +
      "Δρ²+0.011.",
  },
  wta: {
    prod:
      "Same architecture as ATP (CatBoost + Optuna HPs depth=6 lr=0.013 " +
      "iter=300, iso + α/γ + freshness/rank/tier gates, rank_missing flags). " +
      "WTA Clay is the only Discord-live surface. Validated combined April+May " +
      "OOS: 39 bets, 56% hit, +9.1% PnL/$, Δρ² +0.004. Edge_rel filter " +
      "NOT used — gates handle the underdog-bug regime more directly. " +
      "All non-Clay WTA surfaces paper-trade only.",
  },
  lol: {
    v8:
      "v8 LightGBM trained on trailing-12mo with 1/patch_count weighting " +
      "(n_train=1,107, 18 patches kept, 86 feats). Iso + α/γ fit on cal " +
      "slice 2025-09-01 → 2026-03-01 (n=196), then FROZEN. Demoted to " +
      "legacy 2026-05-18 in favor of v8c (XGBoost + player features).",
    v8c:
      "v8c XGBoost default (n_est=500, depth=6, lr=0.05) on 104 features " +
      "(v8 86-feat set + 18 player career: DPM, vision/min, gold share, " +
      "gold@15, XP@15, KP, etc.). Same trailing-12mo + 1/patch_count " +
      "weighting (n_train=1,107). Iso + α/γ HARDCODED from v8 (α=+0.741, " +
      "γ=+0.436) since cal n=196 too small to refit safely on richer " +
      "feature set. FROZEN — never retrained on cadence (v9 lesson). " +
      "Deploy threshold 0.10 (chosen for PnL/$ monotonicity on realistic " +
      "Predexon ASK fills); deploy leagues = LCK + LPL + LEC + LCS " +
      "(expanded 2026-05-19 after re-eval on n=194 full holdout — original " +
      "v8c picked LCK+LPL on n=19 cohort and missed LEC +55% / LCS +84% " +
      "PnL/$; combined deploy PnL/$ jumps +15.5% → +35.8%). LCP and EWC " +
      "remain filtered (both negative). Daily α/γ/threshold drift monitor " +
      "at 14:00 UTC. Paper-trade only.",
  },
};

export function getVariantLabel(sportId: string, variant: string): string {
  return VARIANT_LABELS[sportId]?.[variant] ?? variant;
}

export function getVariantDescription(
  sportId: string,
  variant: string,
): string | null {
  return VARIANT_DESCRIPTIONS[sportId]?.[variant] ?? null;
}
