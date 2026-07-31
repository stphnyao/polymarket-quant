"use client";

import type { AlphaGammaTrace } from "@/lib/snapshot";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  Tooltip,
  XAxis,
  YAxis,
  ReferenceLine,
} from "recharts";

// Two stacked panels — α-vs-n and γ-vs-n — sharing the n axis. Shows how the
// Benter logit-pool weights evolve as the calibration panel grows, and where
// they stabilize. α and γ get independent y-scales (they can differ a lot).
export function AlphaGammaChart({ trace }: { trace?: AlphaGammaTrace | null }) {
  if (!trace || trace.points.length < 3) {
    return (
      <section>
        <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
          Recalibration trace (α / γ vs n)
        </h2>
        <div className="text-neutral-500 text-sm rounded-lg border border-neutral-800 p-4">
          No walk-forward α/γ trace for this sport — either it uses a
          frozen-artifact eval (no per-n refit) or has too few calibration
          rows for the weights to be meaningful.
        </div>
      </section>
    );
  }

  const pts = trace.points;

  return (
    <section>
      <div className="flex items-baseline justify-between mb-3">
        <h2 className="text-sm uppercase tracking-wider text-neutral-400">
          Recalibration trace (α / γ vs n)
        </h2>
        <span className="text-[11px] text-neutral-500">
          n {trace.n_start}–{trace.n_end} · final α={trace.alpha_final} γ=
          {trace.gamma_final}
        </span>
      </div>
      <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-3 space-y-1">
        <Panel
          pts={pts}
          dataKey="alpha"
          label="α (model weight)"
          color="#60a5fa"
        />
        <Panel
          pts={pts}
          dataKey="gamma"
          label="γ (market weight)"
          color="#f472b6"
          showXAxis
        />
      </div>
      <div className="mt-2 text-[11px] text-neutral-500">
        Each point: α/γ refit on the first n settled calibration rows
        (cumulative). Flat tail ⇒ weights have stabilized.
      </div>
    </section>
  );
}

function Panel({
  pts,
  dataKey,
  label,
  color,
  showXAxis = false,
}: {
  pts: { n: number; alpha: number; gamma: number }[];
  dataKey: "alpha" | "gamma";
  label: string;
  color: string;
  showXAxis?: boolean;
}) {
  const final = pts[pts.length - 1][dataKey];
  return (
    <div>
      <div className="flex items-baseline justify-between px-1">
        <span className="text-xs" style={{ color }}>
          {label}
        </span>
        <span className="text-xs tabular-nums text-neutral-400">
          {final >= 0 ? "+" : ""}
          {final.toFixed(3)}
        </span>
      </div>
      <div style={{ width: "100%", height: showXAxis ? 130 : 110 }}>
        <ResponsiveContainer>
          <LineChart
            data={pts}
            margin={{ top: 4, right: 8, bottom: showXAxis ? 4 : 0, left: -18 }}
          >
            <ReferenceLine y={0} stroke="#404040" strokeDasharray="2 2" />
            <XAxis
              dataKey="n"
              type="number"
              domain={["dataMin", "dataMax"]}
              tick={{ fontSize: 9, fill: "#64748b" }}
              stroke="#27272a"
              hide={!showXAxis}
              label={
                showXAxis
                  ? {
                      value: "n (calibration rows)",
                      position: "insideBottom",
                      offset: -2,
                      fontSize: 9,
                      fill: "#64748b",
                    }
                  : undefined
              }
            />
            <YAxis
              tick={{ fontSize: 9, fill: "#64748b" }}
              stroke="#27272a"
              width={44}
              domain={["auto", "auto"]}
            />
            <Tooltip
              contentStyle={{
                background: "#0b0f14",
                border: "1px solid #27272a",
                fontSize: 12,
              }}
              labelFormatter={(n) => `n = ${n}`}
              formatter={(v: number) => [v.toFixed(4), dataKey]}
            />
            <Line
              type="monotone"
              dataKey={dataKey}
              stroke={color}
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
