// Schema mirrors shared/dashboard_export.py. Keep in lockstep.
import fs from "node:fs/promises";
import path from "node:path";

export type RollingMetrics = {
  n: number;
  hit_rate: number | null;
  pnl_per_dollar: number | null;
  alerts: string[];
};

export type CumulativeMetrics = {
  n: number;
  pnl: number;
  staked: number;
  pnl_per_dollar: number | null;
};

export type ArtifactMetadata = {
  exists: boolean;
  age_h: number | null;
  max_age_h: number;
  stale: boolean;
  alpha: number | null;
  gamma: number | null;
  pickle_error?: string;
};

export type TennisArtifactBlock = {
  atp: ArtifactMetadata;
  wta: ArtifactMetadata;
  stale: boolean;
};

export type EquityPoint = { date: string; pnl: number };

// Cumulative α/γ-vs-n trace — each point is α/γ fit on the first n
// calibration rows. Shows when the Benter logit-pool weights stabilize.
export type AlphaGammaPoint = { n: number; alpha: number; gamma: number };
export type AlphaGammaTrace = {
  points: AlphaGammaPoint[];
  n_start: number | null;
  n_end: number | null;
  alpha_final: number | null;
  gamma_final: number | null;
  source: string;
};

// Data-partition timeline — train / calibration / walk-forward spans.
export type DataSegment = {
  label: string;
  start: string | null;
  end: string | null;
  n: number | null;
  approx_start: boolean;
};
export type DataPartition = { segments: DataSegment[] };

// Daily-recalibration health from systemd timer + service state.
export type RecalibJob = {
  job: string;          // "settle" | "refresh" | "overnight" | "morning"
  unit: string;
  last_run: string | null;
  age_h: number | null;
  result: string | null;  // "success" | "failed" | ...
};
export type RecalibStatus = {
  status: "ok" | "late" | "failed" | "unknown";
  jobs: RecalibJob[];
};

// Static holdout/walk-forward benchmark — metrics the betting strategy
// achieved on the model's out-of-sample test panel. A fixed reference point
// to compare live paper-trade performance against. null when not yet computed.
export type ThresholdSweepRow = {
  thr: number;
  n_bets: number;
  hit_rate?: number;
  avg_fill?: number;
  edge_vs_be?: number;
  stake_total?: number;
  pnl_total?: number;
  pnl_per_dollar?: number;
  final_bk?: number;
  growth_pct?: number;
  sharpe?: number | null;
  max_dd?: number;
};

// Calibration diagnostics surfaced in CalibrationCard. The reliability
// array always has 10 equal-width bins over p_blend ∈ [0, 1]; bins with
// zero settled bets carry n=0 and null predicted_avg/realized_rate
// (the UI greys them out instead of dropping them, so the diagonal
// reference stays anchored).
export type CalibrationBin = {
  bin_lo: number;
  bin_hi: number;
  n: number;
  predicted_avg: number | null;
  realized_rate: number | null;
};

export type CalibrationPoint = {
  date: string;     // YYYY-MM-DD, weekly Sunday samples
  n: number;        // bets in trailing-30d window at sample date
  brier: number;
};

export type Calibration = {
  reliability: CalibrationBin[];
  brier_over_time: CalibrationPoint[];
  brier_total: number;
  ece: number;
  n_settled: number;
};

// Single cohort row — same shape across every dimension. `key` is the
// dimension value (e.g. "5-10%", "Mon", "CLE"). Aggregates are over
// SETTLED bets only.
export type CohortRow = {
  key: string;
  n: number;
  hit_rate: number | null;
  sum_stake: number;
  sum_pnl: number;
  pnl_per_dollar: number | null;
};

// Map of dimension name → cohort rows (sorted by n desc on the backend).
// Dimensions vary by sport: every sport gets edge/p_blend/stake/dow/month/
// team/opp; MLB adds `by_variant`, tennis adds `by_surface`, LoL adds
// `by_league`. Empty dimensions are pruned by the backend.
export type Cohorts = Record<string, CohortRow[]>;

// Compact per-settled-bet payload that drives the client-side
// CounterfactualReplay sweep. See shared/dashboard_export.py
// _settled_replay_rows for the schema.
export type SettledReplayRow = {
  decision_at: string | null;
  edge: number | null;
  p_blend: number;     // never null — backend filters them out
  fill: number;        // never null
  won: 0 | 1;
  stake_actual: number | null;
  pnl_actual: number | null;
  bankroll: number | null;
};

export type HoldoutBenchmark = {
  hit_rate: number;
  pnl_per_dollar: number | null;
  sharpe: number | null;
  delta_rho2: number | null;
  delta_rho2_ci?: [number, number];
  n_bets: number;
  n_holdout?: number;
  threshold: number;
  threshold_sweep?: ThresholdSweepRow[];
  source: string;
  model_hps?: string;
};

export type Sport = {
  id: string;
  name: string;
  csv_exists: boolean;
  n_total: number;
  n_bets: number;
  n_settled: number;
  // Optional freshness signals (older snapshots may omit them).
  n_pending?: number;
  data_through?: string | null;
  rolling_30: RollingMetrics;
  cumulative: CumulativeMetrics;
  last_decision_at: string | null;
  last_bet_at: string | null;
  days_since_last_bet: number | null;
  model: ArtifactMetadata | TennisArtifactBlock;
  equity_curve: EquityPoint[];
  // Optional: per-sport recent bets (newest-first, ~100 max). Older snapshots
  // pre-dating this field may omit it, so callers must handle undefined.
  recent_bets?: RecentBet[];
  // Optional: holdout/walk-forward benchmark hit rate. null/undefined when
  // not yet computed for this sport.
  holdout?: HoldoutBenchmark | null;
  // Optional: cumulative α/γ-vs-n trace. null when no walk-forward trace
  // exists for this sport (e.g. NBA frozen-artifact eval, LoL too few rows).
  alpha_gamma_trace?: AlphaGammaTrace | null;
  // Optional: daily-recalibration job health.
  recalibration?: RecalibStatus;
  // Optional: train / calibration / walk-forward date+row spans.
  data_partition?: DataPartition | null;
  // MLB only: per-variant breakdown for the dashboard variant selector.
  // Top-level fields above reflect `default_variant` (D1 since 2026-05-16).
  variants_breakdown?: VariantsBreakdown | null;
  // Optional: per-band edge breakdown (holdout vs live). MLB-only for now —
  // surfaces structural and live PnL/$ across the seven |edge| bands so the
  // dashboard can flag drift (e.g. trap zone shifting away from 0.06-0.08).
  edge_band_monitor?: EdgeBandMonitor | null;
  // Optional: reliability bins + Brier-over-time + ECE on settled bets.
  // Null when fewer than 5 settled bets exist for this sport. See
  // CalibrationCard for the bet-only-bias caveat.
  calibration?: Calibration | null;
  // Optional: per-dimension cohort breakdowns. Dim names vary by sport;
  // empty dims pruned. Renders as a grid of small sortable tables.
  cohorts?: Cohorts;
  // Optional: per-settled-bet payload for the client-side CounterfactualReplay.
  // ~50 bytes per row × hundreds per sport → tiny.
  settled_replay_rows?: SettledReplayRow[];
  // Optional: settle-health summary (pending bets, oldest pending age,
  // overall status). Surfaces silent failures (e.g. tennis upstream lag).
  settle_health?: SettleHealth | null;
};

export type SettleHealth = {
  status: "ok" | "warn" | "stale" | "broken" | "unknown";
  n_bets?: number;
  n_settled?: number;
  n_pending?: number;
  oldest_pending_days?: number | null;
  oldest_pending_date?: string | null;
  last_bet_at?: string | null;
  sources?: Record<string, number>;
  reason?: string;
};

export type EdgeBandRow = {
  band: string;
  holdout_n: number;
  holdout_hit?: number | null;
  holdout_edge_vs_be?: number | null;
  holdout_pnl_per_unit?: number | null;
  live_n: number;
  live_hit?: number | null;
  live_edge_vs_be?: number | null;
  live_pnl_per_unit?: number | null;
};

export type EdgeBandMonitor = {
  generated_at: string;
  variant: string;
  bands: EdgeBandRow[];
};

export type VariantSlice = {
  n_total: number;
  n_bets: number;
  n_settled: number;
  n_pending: number;
  rolling_30: RollingMetrics;
  cumulative: CumulativeMetrics;
  last_decision_at: string | null;
  last_bet_at: string | null;
  // Train / cal partition spec for THIS variant. Differs across A/B/C/D/D1
  // because each variant has a different cal_source / training-window spec.
  data_partition?: DataPartition | null;
};

export type VariantsBreakdown = {
  default_variant: string;
  available: string[];
  by_variant: Record<string, VariantSlice>;
};

// Sport-specific name/value taxonomy block surfaced in BetDrillDown.
// Order is preserved by the backend; the UI renders each pair as a small
// labelled chip. Examples:
//   MLB     → [{label: "starting pitchers", value: "Kirby @ Lambert"}]
//   tennis  → [{label: "surface", value: "Clay"}, {label: "tier · round", ...}]
//   LoL     → [{label: "league", value: "LCK (BO3)"}, {label: "Δ elo", value: "+0.124"}]
export type BetTaxonomyEntry = { label: string; value: string };

export type RecentBet = {
  sport: string;
  // MLB-only: which variant placed this bet (A/B/C/D/D1). Other sports
  // currently have a single variant, so this is undefined for them.
  variant?: string | null;
  decision_at: string | null;
  team: string | null;
  opp: string | null;
  side: string | null;
  p_blend: number | null;
  p_pm: number | null;
  edge: number | null;
  stake: number | null;
  fill: number | null;
  outcome: string | null;
  pnl: number | null;

  // Drill-down fields — emitted per-sport on a best-effort basis. The UI
  // greys out any null value (e.g. MLB doesn't log α/γ per row).
  p_raw?: number | null;        // raw model output, BET-side perspective
  p_cal?: number | null;        // post-isotonic, BET-side perspective
  alpha?: number | null;        // α at decision time
  gamma?: number | null;        // γ at decision time
  threshold?: number | null;    // active edge threshold at decision
  kelly_frac?: number | null;   // active Kelly fraction at decision
  bankroll?: number | null;     // bankroll at decision
  closing_pm?: number | null;   // closing market price, BET-side
  clv?: number | null;          // closing-line value
  settled_at?: string | null;   // ISO timestamp when settled; null if pending
  holding_min?: number | null;  // minutes from decision to settle
  taxonomy?: BetTaxonomyEntry[];
};

export type DriftResult = {
  sport: string;
  n_total?: number;
  n_settled?: number;
  drift_detected?: boolean;
  direction?: string | null;
  trigger_index?: number | null;
  trigger_at?: string | null;
  max_stat?: number;
  hit_rate?: number;
  mean_p_blend?: number;
  error?: string;
};

export type Snapshot = {
  generated_at: string;
  window: number;
  sports: Sport[];
  recent_bets: RecentBet[];
  drift: Record<string, DriftResult>;
  drift_params: { delta: number; lambda: number };
};

const SNAPSHOT_PATH =
  process.env.DASHBOARD_SNAPSHOT ?? "/opt/shared/dashboard/snapshot.json";

export async function loadSnapshot(): Promise<Snapshot | { error: string }> {
  try {
    const raw = await fs.readFile(path.resolve(SNAPSHOT_PATH), "utf-8");
    return JSON.parse(raw) as Snapshot;
  } catch (e: any) {
    return { error: e?.message ?? "snapshot read failed" };
  }
}

// Tennis is the only sport with a per-tour model block. Normalize for UI.
export function modelSummary(model: Sport["model"]): {
  alpha: number | null;
  gamma: number | null;
  stale: boolean;
  age_h: number | null;
  max_age_h: number;
  detail?: string;
} {
  if ("atp" in model) {
    // Worst-of-two display so a stale ATP triggers the WARN color.
    const stale = model.atp.stale || model.wta.stale;
    const olderH = Math.max(
      model.atp.age_h ?? 0,
      model.wta.age_h ?? 0,
    );
    return {
      alpha: model.atp.alpha,
      gamma: model.atp.gamma,
      stale,
      age_h: olderH,
      max_age_h: model.atp.max_age_h,
      detail: `ATP α ${fmt(model.atp.alpha)} / WTA α ${fmt(model.wta.alpha)}`,
    };
  }
  return {
    alpha: model.alpha,
    gamma: model.gamma,
    stale: model.stale,
    age_h: model.age_h,
    max_age_h: model.max_age_h,
  };
}

function fmt(v: number | null) {
  return v == null ? "—" : v.toFixed(3);
}
