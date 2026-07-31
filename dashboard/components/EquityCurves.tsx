"use client";

import type { Sport } from "@/lib/snapshot";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  Tooltip,
  XAxis,
  YAxis,
  ReferenceLine,
} from "recharts";

const SPORT_COLORS: Record<string, string> = {
  mlb: "#60a5fa",
  nba: "#fb923c",
  wnba: "#f472b6",
  tennis: "#facc15",
  atp: "#facc15",
  wta: "#fbbf24",
  lol: "#c084fc",
};

export function EquityCurves({ sports }: { sports: Sport[] }) {
  const sportsWithData = sports.filter((s) => s.equity_curve.length > 0);

  if (sportsWithData.length === 0) {
    return (
      <section>
        <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
          Equity curves
        </h2>
        <div className="text-neutral-500 text-sm rounded-lg border border-neutral-800 p-4">
          No settled bets across any sport yet. Curves will appear here once
          settle_paper logs its first win/loss.
        </div>
      </section>
    );
  }

  return (
    <section>
      <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
        Equity curves (cumulative PnL per sport)
      </h2>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {sportsWithData.map((s) => (
          <SportEquityChart key={s.id} sport={s} />
        ))}
      </div>
    </section>
  );
}

function SportEquityChart({ sport }: { sport: Sport }) {
  const color = SPORT_COLORS[sport.id] ?? "#94a3b8";
  const last = sport.equity_curve[sport.equity_curve.length - 1];
  const final = last?.pnl ?? 0;
  return (
    <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-3">
      <div className="flex items-baseline justify-between mb-2">
        <h3 className="text-sm font-medium" style={{ color }}>
          {sport.name}
        </h3>
        <span
          className={`text-sm tabular-nums ${
            final >= 0 ? "text-emerald-400" : "text-rose-400"
          }`}
        >
          {final >= 0 ? "+" : ""}${final.toFixed(2)}
        </span>
      </div>
      <div style={{ width: "100%", height: 120 }}>
        <ResponsiveContainer>
          <LineChart
            data={sport.equity_curve}
            margin={{ top: 5, right: 5, bottom: 0, left: -25 }}
          >
            <ReferenceLine y={0} stroke="#404040" strokeDasharray="2 2" />
            <XAxis
              dataKey="date"
              tick={{ fontSize: 9, fill: "#64748b" }}
              stroke="#27272a"
              hide
            />
            <YAxis
              tick={{ fontSize: 9, fill: "#64748b" }}
              stroke="#27272a"
              width={40}
            />
            <Tooltip
              contentStyle={{
                background: "#0b0f14",
                border: "1px solid #27272a",
                fontSize: 12,
              }}
              formatter={(v: number) => [`$${v.toFixed(2)}`, "cum PnL"]}
            />
            <Line
              type="monotone"
              dataKey="pnl"
              stroke={color}
              strokeWidth={1.5}
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-1 text-[10px] text-neutral-500">
        {sport.equity_curve.length} day(s) · n={sport.n_settled} settled
      </div>
    </div>
  );
}
