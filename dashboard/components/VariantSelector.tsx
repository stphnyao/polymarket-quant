"use client";

import { useState } from "react";
import type {
  RollingMetrics,
  CumulativeMetrics,
  DataPartition,
  VariantsBreakdown,
} from "@/lib/snapshot";
import { DataTimeline } from "@/components/DataTimeline";
import { useVariant } from "@/components/VariantContext";
import {
  getVariantLabel,
  getVariantDescription,
} from "@/lib/variant_meta";

function fmt(n: number | null | undefined, digits = 2, suffix = "") {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return `${n.toFixed(digits)}${suffix}`;
}

function pct(n: number | null | undefined, digits = 1) {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

type Props = {
  sportId: string;
  breakdown: VariantsBreakdown;
  defaults: {
    n_total: number;
    n_bets: number;
    n_settled: number;
    rolling_30: RollingMetrics;
    cumulative: CumulativeMetrics;
    data_partition?: DataPartition | null;
  };
};

export function VariantSelector({ sportId, breakdown, defaults }: Props) {
  // Prefer the shared VariantContext (so MlbRecentBets stays in sync) but
  // fall back to local state if no provider is mounted.
  const ctx = useVariant();
  const [localSelected, setLocalSelected] = useState(breakdown.default_variant);
  const selected = ctx?.selected ?? localSelected;
  const setSelected = ctx?.setSelected ?? setLocalSelected;
  const isDefault = selected === breakdown.default_variant;
  const slice = breakdown.by_variant[selected];
  const description = getVariantDescription(sportId, selected);
  // Single-variant sports: render the variant tag as a static chip instead
  // of a 1-option dropdown (less misleading affordance — no choice to make).
  const isSoleVariant = breakdown.available.length <= 1;

  const view = isDefault
    ? defaults
    : slice
      ? {
          n_total: slice.n_total,
          n_bets: slice.n_bets,
          n_settled: slice.n_settled,
          rolling_30: slice.rolling_30,
          cumulative: slice.cumulative,
          data_partition: slice.data_partition,
        }
      : defaults;

  return (
    <div className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-4">
      <div className="flex items-center justify-between gap-4 mb-2">
        <div className="text-sm text-zinc-400">
          variant:{" "}
          {isDefault ? <span className="text-emerald-400">(prod)</span> : null}
        </div>
        {isSoleVariant ? (
          <span className="rounded-md bg-zinc-900 border border-zinc-700 px-3 py-1.5 text-sm font-mono text-zinc-100">
            {getVariantLabel(sportId, selected)}
          </span>
        ) : (
          <select
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
            className="rounded-md bg-zinc-900 border border-zinc-700 px-3 py-1.5 text-sm text-zinc-100"
            aria-label={`Select ${sportId.toUpperCase()} variant`}
          >
            {breakdown.available.map((v) => (
              <option key={v} value={v}>
                {getVariantLabel(sportId, v)}
              </option>
            ))}
          </select>
        )}
      </div>
      {description ? (
        <p className="text-xs text-zinc-400 mb-3 leading-relaxed">
          {description}
        </p>
      ) : null}

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
        <Stat label="settled" value={view.n_settled.toString()} />
        <Stat label="pending" value={(view.n_bets - view.n_settled).toString()} />
        <Stat label="rolling 30 hit" value={pct(view.rolling_30.hit_rate)} />
        <Stat
          label="rolling 30 PnL/$"
          value={pct(view.rolling_30.pnl_per_dollar)}
          tone={
            view.rolling_30.pnl_per_dollar !== null &&
            view.rolling_30.pnl_per_dollar !== undefined
              ? view.rolling_30.pnl_per_dollar >= 0
                ? "good"
                : "bad"
              : "neutral"
          }
        />
        <Stat label="cum bets" value={view.cumulative.n.toString()} />
        <Stat label="cum PnL" value={`$${fmt(view.cumulative.pnl, 2)}`} />
        <Stat label="cum staked" value={`$${fmt(view.cumulative.staked, 2)}`} />
        <Stat
          label="cum PnL/$"
          value={pct(view.cumulative.pnl_per_dollar)}
          tone={
            view.cumulative.pnl_per_dollar !== null &&
            view.cumulative.pnl_per_dollar !== undefined
              ? view.cumulative.pnl_per_dollar >= 0
                ? "good"
                : "bad"
              : "neutral"
          }
        />
      </div>

      {view.rolling_30.alerts && view.rolling_30.alerts.length > 0 ? (
        <ul className="mt-3 text-xs text-rose-300 list-disc list-inside">
          {view.rolling_30.alerts.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
      ) : null}

      {view.data_partition ? (
        <div className="mt-4 pt-4 border-t border-zinc-800/60">
          <DataTimeline partition={view.data_partition} />
        </div>
      ) : null}
    </div>
  );
}

function Stat({
  label,
  value,
  tone = "neutral",
}: {
  label: string;
  value: string;
  tone?: "good" | "bad" | "neutral";
}) {
  const cls =
    tone === "good"
      ? "text-emerald-300"
      : tone === "bad"
        ? "text-rose-300"
        : "text-zinc-100";
  return (
    <div>
      <div className="text-zinc-500 text-xs uppercase tracking-wide">{label}</div>
      <div className={`text-base font-medium ${cls}`}>{value}</div>
    </div>
  );
}
