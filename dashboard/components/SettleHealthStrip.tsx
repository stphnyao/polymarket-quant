import Link from "next/link";
import type { Sport, SettleHealth } from "@/lib/snapshot";

const PILL: Record<SettleHealth["status"], string> = {
  ok: "border-emerald-800/60 bg-emerald-950/30 text-emerald-300",
  warn: "border-amber-800/60 bg-amber-950/30 text-amber-300",
  stale: "border-orange-800/60 bg-orange-950/30 text-orange-300",
  broken: "border-rose-800/60 bg-rose-950/30 text-rose-300",
  unknown: "border-neutral-800 bg-neutral-900/40 text-neutral-500",
};

const DOT: Record<SettleHealth["status"], string> = {
  ok: "bg-emerald-400",
  warn: "bg-amber-400",
  stale: "bg-orange-400",
  broken: "bg-rose-400",
  unknown: "bg-neutral-500",
};

/**
 * Compact at-a-glance strip of every sport's settle health. Each pill is
 * a link to the sport's detail page so a "warn" pill is one click away
 * from the full SettleHealthCard.
 */
export function SettleHealthStrip({ sports }: { sports: Sport[] }) {
  const items = sports
    .map((s) => ({ sport: s, health: s.settle_health }))
    .filter((x): x is { sport: Sport; health: SettleHealth } => !!x.health);
  if (items.length === 0) return null;

  return (
    <section className="rounded-lg border border-neutral-800 bg-neutral-900/40 p-4">
      <header className="flex items-baseline justify-between gap-3 mb-2">
        <h2 className="text-xs uppercase tracking-wider text-neutral-400">
          Settle health
        </h2>
        <span className="text-[10px] text-neutral-600">
          Pending bets per sport · oldest age
        </span>
      </header>
      <div className="flex flex-wrap gap-2">
        {items.map(({ sport, health }) => {
          const cls = PILL[health.status] ?? PILL.unknown;
          const dot = DOT[health.status] ?? DOT.unknown;
          const age = health.oldest_pending_days;
          const pending = health.n_pending ?? 0;
          return (
            <Link
              key={sport.id}
              href={`/${sport.id}`}
              className={`group flex items-center gap-2 rounded border px-2 py-1 text-xs font-mono transition-colors ${cls} hover:opacity-90`}
              title={`${sport.name}: ${health.status}${
                age != null ? ` · oldest pending ${age.toFixed(1)}d` : ""
              }`}
            >
              <span
                className={`inline-block h-1.5 w-1.5 rounded-full ${dot}`}
                aria-hidden="true"
              />
              <span className="font-semibold uppercase">{sport.name}</span>
              <span className="opacity-80">
                {pending > 0
                  ? `${pending} pend${
                      age != null ? ` · ${age.toFixed(1)}d` : ""
                    }`
                  : "0 pend"}
              </span>
            </Link>
          );
        })}
      </div>
    </section>
  );
}
