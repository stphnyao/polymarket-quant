"use client";

import { useState } from "react";
import type { CohortRow, Cohorts } from "@/lib/snapshot";

// Per-dimension cohort tables for the current sport. Renders as a
// collapsible section (closed by default — analysis is usually a "drill in"
// gesture, not the first thing the user wants to see). When open, the
// dimensions are shown in a 2-column grid, each as a small sortable table.
//
// Sort key state is per-table local — we don't try to sync across tables
// because the natural sort differs by dim (e.g. team usually wants n desc,
// edge bin wants the natural 0% → 10%+ order, which is the backend default).

type SortKey = "n" | "hit_rate" | "pnl_per_dollar" | "sum_pnl";
type SortDir = "asc" | "desc";

const DIM_LABELS: Record<string, string> = {
  by_edge_bin: "edge bin",
  by_p_blend_bin: "p_blend bin",
  by_stake_bin: "stake bin",
  by_dow: "day of week",
  by_month: "month",
  by_team: "team (top 20)",
  by_opp: "opponent (top 20)",
  by_variant: "variant",
  by_surface: "surface",
  by_league: "league",
};

// Dimensions where the BACKEND order is meaningful (e.g. natural bin
// ordering) so we don't replace it with n-desc by default. Numerical sort
// from the user is still allowed; we just don't pre-sort.
const NATURAL_ORDER = new Set([
  "by_edge_bin",
  "by_p_blend_bin",
  "by_stake_bin",
  "by_month",
]);

// Dimensions we render first (top-of-grid). Other dims appear after these
// in alphabetical order. The default order surfaces the highest-signal
// breakdowns above the fold.
const PRIMARY_ORDER = [
  "by_edge_bin",
  "by_p_blend_bin",
  "by_variant",
  "by_surface",
  "by_league",
  "by_month",
  "by_dow",
  "by_stake_bin",
  "by_team",
  "by_opp",
];

function pct(v: number | null | undefined, digits = 1): string {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function signedPct(v: number | null | undefined, digits = 1): string {
  if (v == null || Number.isNaN(v)) return "—";
  const s = (v * 100).toFixed(digits);
  return v >= 0 ? `+${s}%` : `${s}%`;
}

function tone(v: number | null | undefined): string {
  if (v == null) return "text-neutral-500";
  if (v > 0) return "text-emerald-300";
  if (v < 0) return "text-rose-300";
  return "text-neutral-300";
}

function CohortTable({
  dim,
  rows,
  baselineHitRate,
  baselinePnlPerDollar,
}: {
  dim: string;
  rows: CohortRow[];
  baselineHitRate: number | null;
  baselinePnlPerDollar: number | null;
}) {
  const [sortKey, setSortKey] = useState<SortKey | null>(
    NATURAL_ORDER.has(dim) ? null : "n",
  );
  const [sortDir, setSortDir] = useState<SortDir>("desc");

  const sorted =
    sortKey == null
      ? rows
      : [...rows].sort((a, b) => {
          const av = a[sortKey];
          const bv = b[sortKey];
          if (av == null && bv == null) return 0;
          if (av == null) return 1;   // nulls last
          if (bv == null) return -1;
          return sortDir === "asc" ? av - bv : bv - av;
        });

  function setSort(k: SortKey) {
    if (sortKey === k) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(k);
      setSortDir("desc");
    }
  }

  function arrow(k: SortKey): string {
    if (sortKey !== k) return "";
    return sortDir === "asc" ? " ↑" : " ↓";
  }

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-950/40">
      <div className="px-3 py-2 border-b border-zinc-800/60">
        <span className="text-xs uppercase tracking-wider text-neutral-400">
          {DIM_LABELS[dim] ?? dim.replace(/^by_/, "")}
        </span>
        <span className="ml-2 text-[10px] text-neutral-600">
          {rows.length} groups
        </span>
      </div>
      <div className="overflow-x-auto max-h-72 overflow-y-auto">
        <table className="w-full text-xs">
          <thead className="bg-zinc-900/60 text-[10px] uppercase text-neutral-500 sticky top-0">
            <tr>
              <Th>key</Th>
              <Th right onClick={() => setSort("n")}>n{arrow("n")}</Th>
              <Th right onClick={() => setSort("hit_rate")}>
                hit{arrow("hit_rate")}
              </Th>
              <Th right onClick={() => setSort("pnl_per_dollar")}>
                PnL/${arrow("pnl_per_dollar")}
              </Th>
              <Th right onClick={() => setSort("sum_pnl")}>
                Σ pnl{arrow("sum_pnl")}
              </Th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => {
              const lowN = r.n < 5;
              const hitDelta =
                baselineHitRate != null && r.hit_rate != null
                  ? r.hit_rate - baselineHitRate
                  : null;
              const pnlDelta =
                baselinePnlPerDollar != null && r.pnl_per_dollar != null
                  ? r.pnl_per_dollar - baselinePnlPerDollar
                  : null;
              return (
                <tr
                  key={r.key}
                  className={[
                    "border-t border-zinc-900/60",
                    lowN ? "text-neutral-500" : "",
                  ].join(" ")}
                  title={lowN ? `n<5 — low confidence (n=${r.n})` : undefined}
                >
                  <Td className="font-mono">
                    {r.key}
                    {lowN && (
                      <span className="ml-1 text-amber-500/70">⚠</span>
                    )}
                  </Td>
                  <Td right>{r.n}</Td>
                  <Td right tone={tone(hitDelta)}>
                    {pct(r.hit_rate)}
                  </Td>
                  <Td right tone={tone(pnlDelta)}>
                    {signedPct(r.pnl_per_dollar)}
                  </Td>
                  <Td right tone={tone(r.sum_pnl)}>
                    {r.sum_pnl >= 0 ? "+" : ""}
                    ${r.sum_pnl.toFixed(2)}
                  </Td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Th({
  children,
  right,
  onClick,
}: {
  children: React.ReactNode;
  right?: boolean;
  onClick?: () => void;
}) {
  return (
    <th
      onClick={onClick}
      className={[
        "px-3 py-2 font-medium",
        right ? "text-right" : "text-left",
        onClick ? "cursor-pointer hover:text-zinc-200 select-none" : "",
      ].join(" ")}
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
        "px-3 py-1.5",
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

export function CohortBreakdowns({
  cohorts,
  baselineHitRate,
  baselinePnlPerDollar,
}: {
  cohorts?: Cohorts;
  baselineHitRate: number | null;
  baselinePnlPerDollar: number | null;
}) {
  const [open, setOpen] = useState(false);

  if (!cohorts || Object.keys(cohorts).length === 0) {
    return null;
  }

  // Order: primary dims first (in the documented order), then the rest
  // alphabetically. Empty dims are already pruned by the backend.
  const dims = Object.keys(cohorts);
  const ordered = [
    ...PRIMARY_ORDER.filter((d) => dims.includes(d)),
    ...dims.filter((d) => !PRIMARY_ORDER.includes(d)).sort(),
  ];

  const totalRows = ordered.reduce((s, d) => s + cohorts[d].length, 0);

  return (
    <section>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex items-baseline gap-3 mb-3 select-none"
      >
        <h2 className="text-sm uppercase tracking-wider text-neutral-400">
          Cohort breakdowns
        </h2>
        <span className="text-[10px] text-neutral-600">
          {ordered.length} dims · {totalRows} groups
        </span>
        <span
          className={`inline-block text-neutral-500 transition-transform ${
            open ? "rotate-90" : ""
          }`}
        >
          ▸
        </span>
      </button>
      {open ? (
        <>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {ordered.map((dim) => (
              <CohortTable
                key={dim}
                dim={dim}
                rows={cohorts[dim]}
                baselineHitRate={baselineHitRate}
                baselinePnlPerDollar={baselinePnlPerDollar}
              />
            ))}
          </div>
          <p className="text-[10px] text-neutral-500 mt-3 leading-relaxed">
            Hit / PnL/$ are tone-coloured against the sport baseline (cumulative
            metrics). Rows with n&lt;5 are greyed and marked ⚠ — they're below
            the small-n threshold and may be noise. Click column headers to sort.
          </p>
        </>
      ) : null}
    </section>
  );
}
