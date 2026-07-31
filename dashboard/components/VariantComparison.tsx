"use client";

import type { VariantsBreakdown } from "@/lib/snapshot";
import { useVariant } from "@/components/VariantContext";

// Short per-variant tag shown in the leftmost column. Mirrors the labels
// used in VariantSelector but tighter — the description block already lives
// in VariantSelector, this table is for at-a-glance comparison.
const VARIANT_TAG: Record<string, string> = {
  A: "A · v1 CB",
  B: "B · scaffolding",
  C: "C · ET 72-cfg",
  D: "D · H3 CB",
  D1: "D1 · H3+career",
};

// Holdout Δρ² is captured in holdout_benchmarks.json only for the prod
// variant (D1). For the others we surface "—" to be honest about coverage
// rather than fake a number.
const HOLDOUT_DRHO2: Record<string, number | null> = {
  A: null,
  B: null,
  C: null,
  D: null,
  D1: 0.0025,
};

function pct(n: number | null | undefined, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

function signedPct(n: number | null | undefined, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  const s = (n * 100).toFixed(digits);
  return n >= 0 ? `+${s}%` : `${s}%`;
}

function tone(v: number | null | undefined) {
  if (v == null || Number.isNaN(v)) return "text-neutral-500";
  if (v > 0) return "text-emerald-300";
  if (v < 0) return "text-rose-300";
  return "text-neutral-300";
}

function signed(v: number | null | undefined, dp = 4) {
  if (v == null || Number.isNaN(v)) return "—";
  return (v >= 0 ? "+" : "") + v.toFixed(dp);
}

export function VariantComparison({
  breakdown,
}: {
  breakdown: VariantsBreakdown;
}) {
  const ctx = useVariant();
  const selected = ctx?.selected ?? breakdown.default_variant;
  const order = breakdown.available;

  return (
    <section className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-4">
      <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
        Variant comparison ({order.length})
      </h2>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-xs uppercase text-neutral-500">
            <tr>
              <Th>variant</Th>
              <Th right>settled</Th>
              <Th right>pending</Th>
              <Th right>R30 hit</Th>
              <Th right>R30 PnL/$</Th>
              <Th right>cum bets</Th>
              <Th right>cum PnL/$</Th>
              <Th right>holdout Δρ²</Th>
              <Th right>last bet</Th>
            </tr>
          </thead>
          <tbody>
            {order.map((v) => {
              const slice = breakdown.by_variant[v];
              if (!slice) return null;
              const isSelected = v === selected;
              const isProd = v === breakdown.default_variant;
              const r = slice.rolling_30;
              const c = slice.cumulative;
              const dRho2 = HOLDOUT_DRHO2[v];
              const lastBet = slice.last_bet_at
                ? slice.last_bet_at.slice(0, 10)
                : "—";
              return (
                <tr
                  key={v}
                  onClick={() => ctx?.setSelected(v)}
                  className={[
                    "border-t border-zinc-800/60 transition-colors",
                    ctx ? "cursor-pointer" : "",
                    isSelected
                      ? "bg-emerald-950/30"
                      : "hover:bg-zinc-900/60",
                  ].join(" ")}
                >
                  <Td>
                    <span className="font-mono text-xs text-zinc-100">
                      {VARIANT_TAG[v] ?? v}
                    </span>
                    {isProd && (
                      <span className="ml-2 text-[10px] uppercase tracking-wider text-emerald-300">
                        prod
                      </span>
                    )}
                  </Td>
                  <Td right>{slice.n_settled}</Td>
                  <Td right>{slice.n_pending}</Td>
                  <Td right>{pct(r.hit_rate)}</Td>
                  <Td right tone={tone(r.pnl_per_dollar)}>
                    {signedPct(r.pnl_per_dollar)}
                  </Td>
                  <Td right>{c.n}</Td>
                  <Td right tone={tone(c.pnl_per_dollar)}>
                    {signedPct(c.pnl_per_dollar)}
                  </Td>
                  <Td right tone={tone(dRho2)}>
                    {signed(dRho2)}
                  </Td>
                  <Td right className="text-xs text-neutral-500">
                    {lastBet}
                  </Td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {ctx ? (
        <p className="text-[11px] text-neutral-500 mt-3">
          Click a row to swap the selected variant — the description, metrics
          tiles, partition timeline, and recent-bets table all follow.
        </p>
      ) : null}
    </section>
  );
}

function Th({ children, right }: { children: React.ReactNode; right?: boolean }) {
  return (
    <th
      className={`px-3 py-2 font-medium ${right ? "text-right" : "text-left"}`}
    >
      {children}
    </th>
  );
}

function Td({
  children,
  right,
  tone,
  className,
}: {
  children: React.ReactNode;
  right?: boolean;
  tone?: string;
  className?: string;
}) {
  return (
    <td
      className={[
        "px-3 py-2",
        right ? "text-right tabular-nums" : "",
        tone ?? "",
        className ?? "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {children}
    </td>
  );
}
