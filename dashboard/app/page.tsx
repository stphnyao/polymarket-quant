import { loadSnapshot } from "@/lib/snapshot";
import { sportHealth, STATUS_ORDER, type HealthStatus } from "@/lib/health";
import { modelSummary } from "@/lib/snapshot";
import { SportCard } from "@/components/SportCard";
import { RecentBets } from "@/components/RecentBets";
import { TriggerButton } from "@/components/TriggerButton";
import { SettleHealthStrip } from "@/components/SettleHealthStrip";

export const dynamic = "force-dynamic";
export const revalidate = 0;

function fmtAge(iso: string) {
  const diffMs = Date.now() - new Date(iso).getTime();
  const m = Math.floor(diffMs / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m}m ago`;
  return `${Math.floor(m / 60)}h ${m % 60}m ago`;
}

const GROUP_LABEL: Record<HealthStatus, string> = {
  broken: "Broken — model worse than market",
  marginal: "Marginal — edge near zero",
  unproven: "Unproven — no holdout benchmark yet",
  working: "Working — positive holdout edge",
};

export default async function Page() {
  const snap = await loadSnapshot();

  if ("error" in snap) {
    return (
      <main className="p-6 max-w-3xl">
        <h1 className="text-2xl mb-4">Overview</h1>
        <div className="rounded-lg border border-rose-700/50 bg-rose-950/30 p-4">
          <div className="text-rose-300 font-medium mb-1">
            snapshot unavailable
          </div>
          <code className="text-xs text-rose-400/80">{snap.error}</code>
          <div className="mt-3 text-xs text-neutral-400">
            The export sidecar (shared/dashboard_export.py) hasn&apos;t run
            yet, or the timer is down. Check paper-dashboard-export.service
            on the VPS.
          </div>
        </div>
      </main>
    );
  }

  // classify every sport
  const classified = snap.sports.map((s) => ({
    sport: s,
    drift: snap.drift[s.id],
    verdict: sportHealth(s, snap.drift[s.id]),
  }));

  // build the alert list
  const alerts: { sport: string; msg: string; severity: "high" | "med" }[] = [];
  for (const { sport, drift, verdict } of classified) {
    if (verdict.status === "broken") {
      alerts.push({
        sport: sport.name,
        msg: verdict.reason,
        severity: "high",
      });
    }
    if (drift?.drift_detected) {
      alerts.push({
        sport: sport.name,
        msg: `drift detected (${drift.direction ?? "?"})`,
        severity: "high",
      });
    }
    const m = modelSummary(sport.model);
    if (m.stale) {
      alerts.push({
        sport: sport.name,
        msg: `artifact stale (${m.age_h != null ? m.age_h.toFixed(0) : "?"}h)`,
        severity: "med",
      });
    }
    for (const a of sport.rolling_30.alerts) {
      alerts.push({ sport: sport.name, msg: a, severity: "med" });
    }
    // Settle-pipeline alerts — surface silent failures. "warn" is a soft
    // notice (likely upstream lag); "stale" and "broken" are louder.
    const sh = sport.settle_health;
    if (sh && (sh.status === "stale" || sh.status === "broken")) {
      const ageNote =
        sh.oldest_pending_days != null
          ? `${sh.oldest_pending_days.toFixed(1)}d old`
          : "old";
      alerts.push({
        sport: sport.name,
        msg: `settle ${sh.status}: ${sh.n_pending ?? 0} pending (oldest ${ageNote})`,
        severity: "high",
      });
    } else if (sh && sh.status === "warn" && (sh.n_pending ?? 0) > 0) {
      const ageNote =
        sh.oldest_pending_days != null
          ? `${sh.oldest_pending_days.toFixed(1)}d`
          : "";
      alerts.push({
        sport: sport.name,
        msg: `settle warn: ${sh.n_pending} pending${ageNote ? ` (oldest ${ageNote})` : ""}`,
        severity: "med",
      });
    }
  }

  // group by status, ordered broken → marginal → unproven → working
  const groups = new Map<HealthStatus, typeof classified>();
  for (const c of classified) {
    const arr = groups.get(c.verdict.status) ?? [];
    arr.push(c);
    groups.set(c.verdict.status, arr);
  }
  const orderedGroups = [...groups.entries()].sort(
    ([a], [b]) => STATUS_ORDER[a] - STATUS_ORDER[b],
  );

  return (
    <main className="p-4 md:p-8 max-w-[1400px] mx-auto space-y-8">
      <header className="flex flex-wrap items-baseline justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">Overview</h1>
          <p className="text-xs text-neutral-500 mt-1">
            Cross-sport triage · rolling window: {snap.window} bets ·
            live vs holdout benchmark
          </p>
        </div>
        <div className="flex items-center gap-3">
          <TriggerButton sport="all" />
          <div className="text-xs text-neutral-500 text-right">
            snapshot: {fmtAge(snap.generated_at)}
            <div className="text-[10px] text-neutral-600">
              generated {snap.generated_at.replace("T", " ").slice(0, 19)}Z
            </div>
          </div>
        </div>
      </header>

      {/* alerts banner */}
      {alerts.length > 0 && (
        <section className="rounded-lg border border-amber-800/50 bg-amber-950/20 p-4">
          <h2 className="text-xs uppercase tracking-wider text-amber-300/90 mb-2">
            ⚠ Alerts ({alerts.length})
          </h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-x-6 gap-y-1">
            {alerts.map((a, i) => (
              <div key={i} className="text-sm flex gap-2">
                <span
                  className={
                    a.severity === "high"
                      ? "text-rose-400"
                      : "text-amber-400"
                  }
                >
                  {a.severity === "high" ? "●" : "○"}
                </span>
                <span className="text-neutral-300 font-medium">
                  {a.sport}
                </span>
                <span className="text-neutral-500">{a.msg}</span>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* at-a-glance settle health across every sport */}
      <SettleHealthStrip sports={snap.sports} />

      {/* triaged sport cards */}
      {orderedGroups.map(([status, items]) => (
        <section key={status}>
          <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
            {GROUP_LABEL[status]}{" "}
            <span className="text-neutral-600">({items.length})</span>
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {items.map(({ sport, drift }) => (
              <SportCard
                key={sport.id}
                sport={sport}
                drift={drift}
                href={`/${sport.id}`}
              />
            ))}
          </div>
        </section>
      ))}

      <RecentBets bets={snap.recent_bets} />

      <footer className="text-[11px] text-neutral-600 pt-4 border-t border-neutral-900">
        Sources: paper_trades.csv per sport · holdout_benchmarks.json ·
        drift_detector.py (δ={snap.drift_params.delta} · λ=
        {snap.drift_params.lambda}). Status: Δρ² holdout drives the verdict;
        drift + staleness downgrade.
      </footer>
    </main>
  );
}
