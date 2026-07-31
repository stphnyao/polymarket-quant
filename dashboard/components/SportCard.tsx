import Link from "next/link";
import type { Sport, DriftResult } from "@/lib/snapshot";
import { sportHealth } from "@/lib/health";
import { HealthBadge } from "@/components/HealthBadge";
import { Sparkline } from "@/components/Sparkline";
import { RecalibInline } from "@/components/RecalibStatus";
import { ProdVariantBadge } from "@/components/ProdVariantBadge";

function pct(v: number | null | undefined) {
  return v == null ? "—" : `${(v * 100).toFixed(1)}%`;
}
function signedPct(v: number | null | undefined) {
  if (v == null) return "—";
  const s = (v * 100).toFixed(1);
  return v >= 0 ? `+${s}%` : `${s}%`;
}
function signed(v: number | null | undefined, dp = 2) {
  if (v == null) return "—";
  return (v >= 0 ? "+" : "") + v.toFixed(dp);
}
function tone(v: number | null | undefined) {
  if (v == null) return "text-neutral-500";
  if (v > 0) return "text-emerald-400";
  if (v < 0) return "text-rose-400";
  return "text-neutral-300";
}
function hitTone(v: number | null | undefined) {
  if (v == null) return "text-neutral-500";
  return v >= 0.5 ? "text-emerald-400" : "text-rose-400";
}

/** A label + live value + holdout value, columns aligned so divergence pops. */
function CmpRow({
  label,
  live,
  liveTone,
  holdout,
  holdoutTone,
}: {
  label: string;
  live: string;
  liveTone: string;
  holdout: string;
  holdoutTone: string;
}) {
  return (
    <div className="grid grid-cols-[1fr_auto_auto] gap-x-3 text-sm py-0.5">
      <span className="text-neutral-400">{label}</span>
      <span className={`text-right tabular-nums w-20 ${liveTone}`}>{live}</span>
      <span className={`text-right tabular-nums w-20 ${holdoutTone}`}>
        {holdout}
      </span>
    </div>
  );
}

export function SportCard({
  sport,
  drift,
  href,
}: {
  sport: Sport;
  drift?: DriftResult;
  href?: string;
}) {
  const r = sport.rolling_30;
  const c = sport.cumulative;
  const h = sport.holdout;
  const verdict = sportHealth(sport, drift);
  const hasAlerts = r.alerts.length > 0;

  const inner = (
    <div
      className={`rounded-lg border p-4 transition-colors ${
        href ? "hover:border-neutral-700" : ""
      } ${
        verdict.status === "broken"
          ? "border-rose-800/50 bg-rose-950/15"
          : verdict.status === "marginal"
          ? "border-amber-800/40 bg-amber-950/10"
          : "border-neutral-800 bg-neutral-900/50"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-lg font-semibold leading-tight">{sport.name}</h3>
            <ProdVariantBadge sport={sport} size="xs" />
          </div>
          <div className="mt-0.5">
            <HealthBadge verdict={verdict} showReason />
          </div>
        </div>
        <span className="text-[11px] text-neutral-500 text-right shrink-0">
          {sport.n_bets} bet · {sport.n_settled} settled
        </span>
      </div>

      {/* column headers */}
      <div className="grid grid-cols-[1fr_auto_auto] gap-x-3 mt-3 mb-1
                        text-[10px] uppercase tracking-wider text-neutral-500">
        <span />
        <span className="text-right w-20">live</span>
        <span className="text-right w-20">holdout</span>
      </div>

      <CmpRow
        label="hit rate"
        live={pct(r.hit_rate)}
        liveTone={hitTone(r.hit_rate)}
        holdout={pct(h?.hit_rate)}
        holdoutTone={hitTone(h?.hit_rate)}
      />
      <CmpRow
        label="PnL/$"
        live={signedPct(c.pnl_per_dollar)}
        liveTone={tone(c.pnl_per_dollar)}
        holdout={signedPct(h?.pnl_per_dollar)}
        holdoutTone={tone(h?.pnl_per_dollar)}
      />
      <CmpRow
        label="Sharpe"
        live="—"
        liveTone="text-neutral-600"
        holdout={signed(h?.sharpe)}
        holdoutTone={tone(h?.sharpe)}
      />
      <CmpRow
        label="Δρ²"
        live="—"
        liveTone="text-neutral-600"
        holdout={signed(h?.delta_rho2, 4)}
        holdoutTone={tone(h?.delta_rho2)}
      />
      <CmpRow
        label="n"
        live={String(c.n)}
        liveTone="text-neutral-400"
        holdout={h ? String(h.n_bets) : "—"}
        holdoutTone="text-neutral-400"
      />

      <div className="mt-2 flex items-center justify-between gap-3">
        <span className="text-sm">
          <span className="text-neutral-500">cum </span>
          <span className={tone(c.pnl)}>
            {c.staked > 0
              ? `$${c.pnl.toFixed(2)} / $${c.staked.toFixed(0)}`
              : "—"}
          </span>
        </span>
        <Sparkline points={sport.equity_curve} width={140} height={28} />
      </div>

      {hasAlerts && (
        <div className="mt-2 text-xs text-amber-300/90 space-y-0.5">
          {r.alerts.map((a) => (
            <div key={a}>⚠ {a}</div>
          ))}
        </div>
      )}

      <div className="mt-2 flex items-center justify-between gap-2">
        <span className="text-[11px] text-neutral-500">
          last bet {sport.last_bet_at ?? "—"}
          {sport.days_since_last_bet != null
            ? ` (${sport.days_since_last_bet.toFixed(0)}d ago)`
            : ""}
        </span>
        <RecalibInline recalib={sport.recalibration} />
      </div>
    </div>
  );

  return href ? (
    <Link href={href} className="block">
      {inner}
    </Link>
  ) : (
    inner
  );
}
