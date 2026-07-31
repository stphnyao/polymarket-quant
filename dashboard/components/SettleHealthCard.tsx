import type { SettleHealth } from "@/lib/snapshot";

const STATUS_STYLES: Record<SettleHealth["status"], string> = {
  ok: "border-emerald-800/60 bg-emerald-950/20 text-emerald-300",
  warn: "border-amber-800/60 bg-amber-950/20 text-amber-300",
  stale: "border-orange-800/60 bg-orange-950/20 text-orange-300",
  broken: "border-rose-800/60 bg-rose-950/20 text-rose-300",
  unknown: "border-neutral-800 bg-neutral-900/40 text-neutral-400",
};

const STATUS_LABEL: Record<SettleHealth["status"], string> = {
  ok: "OK",
  warn: "WARN",
  stale: "STALE",
  broken: "BROKEN",
  unknown: "?",
};

const STATUS_REASON: Record<SettleHealth["status"], string> = {
  ok: "All pending bets are recent. Settle pipeline healthy.",
  warn: "Some pending bets are >2 days old — likely upstream data lag.",
  stale: "Pending bets >5 days old — investigate the data source.",
  broken: "Pending bets >10 days old — settle silently failing.",
  unknown: "No paper_trades.csv or unreadable.",
};

/**
 * Settle health card — pending count, oldest pending age, overall status.
 * Surfaces silent settle failures (e.g. tennis upstream lag, LCK series
 * not yet on OE, missed daily settle runs).
 */
export function SettleHealthCard({
  health,
}: {
  health: SettleHealth | null | undefined;
}) {
  if (!health) return null;
  const cls = STATUS_STYLES[health.status] ?? STATUS_STYLES.unknown;
  const label = STATUS_LABEL[health.status] ?? "?";
  const reason = health.reason ?? STATUS_REASON[health.status];
  const sourceItems = Object.entries(health.sources ?? {});

  return (
    <section className={`rounded-lg border p-4 ${cls}`}>
      <header className="flex items-baseline justify-between gap-3">
        <h2 className="text-sm font-medium">Settle health</h2>
        <span className="font-mono text-[10px] uppercase tracking-wider">
          {label}
        </span>
      </header>
      <p className="mt-1 text-[11px] opacity-80">{reason}</p>
      <div className="mt-3 grid grid-cols-3 gap-x-4 gap-y-1 text-xs font-mono">
        <div>
          <div className="text-[10px] opacity-60 uppercase">settled</div>
          <div className="tabular-nums">{health.n_settled ?? 0}</div>
        </div>
        <div>
          <div className="text-[10px] opacity-60 uppercase">pending</div>
          <div className="tabular-nums">{health.n_pending ?? 0}</div>
        </div>
        <div>
          <div className="text-[10px] opacity-60 uppercase">oldest</div>
          <div className="tabular-nums">
            {health.oldest_pending_days != null
              ? `${health.oldest_pending_days.toFixed(1)}d`
              : "—"}
            {health.oldest_pending_date && (
              <span className="text-[10px] opacity-60 ml-1">
                ({health.oldest_pending_date})
              </span>
            )}
          </div>
        </div>
      </div>
      {sourceItems.length > 0 && (
        <div className="mt-3 pt-2 border-t border-current/20">
          <div className="text-[10px] opacity-60 uppercase mb-1">
            settle sources
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono">
            {sourceItems.map(([source, n]) => (
              <span key={source} className="tabular-nums">
                {source}: {n}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
