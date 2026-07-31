// Per-sport health status — shared by the sidebar, sport cards, and the
// Overview triage layout. The verdict is driven by the holdout Δρ² (does the
// model beat the market at all), with drift state and artifact staleness as
// downgrades.
import type { Sport, DriftResult } from "@/lib/snapshot";
import { modelSummary } from "@/lib/snapshot";

export type HealthStatus = "working" | "marginal" | "broken" | "unproven";

export type HealthVerdict = {
  status: HealthStatus;
  // short reason, e.g. "Δρ² +0.014" or "Δρ² negative · live -41%"
  reason: string;
  // tailwind classes for dot + text
  dotClass: string;
  textClass: string;
  label: string;
};

const STATUS_STYLE: Record<HealthStatus, { dot: string; text: string; label: string }> = {
  working:  { dot: "bg-emerald-400", text: "text-emerald-300", label: "working" },
  marginal: { dot: "bg-amber-400",   text: "text-amber-300",   label: "marginal" },
  broken:   { dot: "bg-rose-500",    text: "text-rose-300",    label: "broken" },
  unproven: { dot: "bg-neutral-500", text: "text-neutral-400", label: "unproven" },
};

function holdoutDeltaRho2(s: Sport): number | null {
  return s.holdout?.delta_rho2 ?? null;
}

function holdoutCI(s: Sport): [number, number] | null {
  const ci = s.holdout?.delta_rho2_ci;
  if (!ci || ci.length !== 2) return null;
  const [lo, hi] = ci;
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return null;
  return [lo, hi];
}

/**
 * Classify a sport.
 *
 * CI-aware logic (preferred when bootstrap CI present in holdout):
 *  - working  : CI entirely above 0 (statistically > market)
 *  - broken   : CI entirely below 0 (statistically < market)
 *  - marginal : CI straddles 0 (can't reject "market parity")
 *
 * Point-estimate fallback (for sports without CI):
 *  - working  : Δρ² ≥ +0.005
 *  - broken   : Δρ² ≤ −0.003
 *  - marginal : in between
 *
 * `working` is demoted to `marginal` if the artifact is stale OR drift is detected.
 */
export function sportHealth(
  s: Sport,
  drift: DriftResult | undefined,
): HealthVerdict {
  const drho = holdoutDeltaRho2(s);
  const ci = holdoutCI(s);
  const m = modelSummary(s.model);
  const driftHit = drift?.drift_detected === true;
  const stale = m.stale;

  let status: HealthStatus;
  let reason: string;

  if (drho == null) {
    status = "unproven";
    reason = "no holdout benchmark";
  } else if (ci != null) {
    // CI-aware classification — honest statistical read
    const [lo, hi] = ci;
    if (hi < 0) {
      status = "broken";
      reason = `Δρ² CI [${fmtRho(lo)}, ${fmtRho(hi)}] — < market`;
    } else if (lo > 0) {
      status = stale || driftHit ? "marginal" : "working";
      reason =
        stale ? `Δρ² ${fmtRho(drho)} · artifact stale`
        : driftHit ? `Δρ² ${fmtRho(drho)} · drift detected`
        : `Δρ² ${fmtRho(drho)} · CI > 0`;
    } else {
      // CI straddles 0 → bulk-Δρ² is statistically indistinguishable from 0.
      // PnL override: if threshold-filtered bets show strong Sharpe on a
      // meaningful sample, the betting edge IS real even though the bulk
      // calibration metric isn't significant. (Δρ² and tail-PnL measure
      // different things — see compute_holdout_benchmarks.py.)
      const sharpe = s.holdout?.sharpe ?? null;
      const nBets = s.holdout?.n_bets ?? 0;
      const pnlOverride =
        sharpe != null && sharpe >= 1.0 && nBets >= 30;
      if (pnlOverride) {
        status = stale || driftHit ? "marginal" : "working";
        const base = `PnL Sharpe ${fmtSharpe(sharpe)} on n=${nBets} (Δρ² CI straddles 0)`;
        reason =
          stale ? `${base} · artifact stale`
          : driftHit ? `${base} · drift detected`
          : base;
      } else {
        status = "marginal";
        const tone = drho < 0 ? " (point < 0)" : "";
        reason = `Δρ² ${fmtRho(drho)} · CI straddles 0${tone}`;
      }
    }
  } else if (drho <= -0.003) {
    status = "broken";
    reason = `Δρ² ${fmtRho(drho)} — worse than market`;
  } else if (drho >= 0.005) {
    status = stale || driftHit ? "marginal" : "working";
    reason =
      stale ? `Δρ² ${fmtRho(drho)} · artifact stale`
      : driftHit ? `Δρ² ${fmtRho(drho)} · drift detected`
      : `Δρ² ${fmtRho(drho)}`;
  } else {
    status = "marginal";
    reason = `Δρ² ${fmtRho(drho)} — near zero`;
  }

  const style = STATUS_STYLE[status];
  return {
    status,
    reason,
    dotClass: style.dot,
    textClass: style.text,
    label: style.label,
  };
}

function fmtRho(v: number): string {
  return (v >= 0 ? "+" : "") + v.toFixed(4);
}

function fmtSharpe(v: number): string {
  return (v >= 0 ? "+" : "") + v.toFixed(2);
}

// Sort order for the triage layout: broken first (needs attention), then
// marginal, unproven, working last.
export const STATUS_ORDER: Record<HealthStatus, number> = {
  broken: 0,
  marginal: 1,
  unproven: 2,
  working: 3,
};
