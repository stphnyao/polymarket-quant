"use client";

import { useMemo, useState } from "react";
import type { SettledReplayRow } from "@/lib/snapshot";

// Counterfactual replay: re-simulate every settled bet under a tweaked
// (threshold / kelly_frac / cap) policy and compare to the as-deployed
// outcome. All compute is client-side from the SettledReplayRow array
// — no server round-trip, instant slider feedback.
//
// Replay math:
//   start at bankroll_0 (default $100)
//   for each settled bet (in chronological order):
//     if |edge| < threshold      → skip (PASS)
//     full_kelly = max(0, (p_blend − fill) / (1 − fill))
//     stake = min(bankroll × kelly_frac × full_kelly, bankroll × max_cap)
//     stake = max(stake, 0)
//     if won: bankroll += stake × (1 / fill − 1)
//     else:   bankroll -= stake
//
// Caveats:
//   - Fills are held constant (same fill as the as-deployed bet). For
//     threshold=0 this is unrealistic — the book wouldn't absorb 100%
//     Kelly without slippage. UI footnotes this.
//   - We don't recompute α/γ → p_blend stays as logged.
//   - Initial bankroll = $100 (matches every sport's deployed config).

const STARTING_BANKROLL = 100;

function fullKelly(pBlend: number, fill: number): number {
  if (pBlend <= fill || fill <= 0 || fill >= 1) return 0;
  return (pBlend - fill) / (1 - fill);
}

type ReplayResult = {
  n_bets: number;
  n_wins: number;
  total_stake: number;
  total_pnl: number;
  final_bankroll: number;
  max_drawdown_pct: number;     // worst peak-to-trough on bankroll, as a positive number
  equity: { x: number; bankroll: number; pnl_cum: number }[];
};

function simulate(
  rows: SettledReplayRow[],
  threshold: number,
  kellyFrac: number,
  maxCap: number,
): ReplayResult {
  let bankroll = STARTING_BANKROLL;
  let peak = STARTING_BANKROLL;
  let maxDD = 0;
  let n_bets = 0;
  let n_wins = 0;
  let total_stake = 0;
  let total_pnl = 0;
  const equity: ReplayResult["equity"] = [
    { x: 0, bankroll: STARTING_BANKROLL, pnl_cum: 0 },
  ];

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const eAbs = Math.abs(r.edge ?? 0);
    if (eAbs < threshold) continue;

    const f = fullKelly(r.p_blend, r.fill);
    if (f <= 0) continue;

    let stake = bankroll * kellyFrac * f;
    const cap = bankroll * maxCap;
    if (stake > cap) stake = cap;
    if (stake <= 0) continue;
    if (bankroll <= 0) break;        // ruin — stop simulating

    n_bets++;
    total_stake += stake;
    if (r.won === 1) {
      const win = stake * (1 / r.fill - 1);
      bankroll += win;
      total_pnl += win;
      n_wins++;
    } else {
      bankroll -= stake;
      total_pnl -= stake;
    }
    if (bankroll > peak) peak = bankroll;
    const dd = peak > 0 ? (peak - bankroll) / peak : 0;
    if (dd > maxDD) maxDD = dd;
    equity.push({ x: i + 1, bankroll, pnl_cum: total_pnl });
  }

  return {
    n_bets,
    n_wins,
    total_stake,
    total_pnl,
    final_bankroll: bankroll,
    max_drawdown_pct: maxDD,
    equity,
  };
}

// Simulate the actual policy from the same payload — total_stake /
// total_pnl come straight from stake_actual / pnl_actual, but we still
// need to build an equity curve indexed the same way so the overlay lines
// up with the counterfactual.
function actualSeries(rows: SettledReplayRow[]): ReplayResult {
  let bankroll = STARTING_BANKROLL;
  let peak = STARTING_BANKROLL;
  let maxDD = 0;
  let n_bets = 0;
  let n_wins = 0;
  let total_stake = 0;
  let total_pnl = 0;
  const equity: ReplayResult["equity"] = [
    { x: 0, bankroll: STARTING_BANKROLL, pnl_cum: 0 },
  ];

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (r.stake_actual == null || r.pnl_actual == null) {
      equity.push({ x: i + 1, bankroll, pnl_cum: total_pnl });
      continue;
    }
    n_bets++;
    total_stake += r.stake_actual;
    total_pnl += r.pnl_actual;
    bankroll += r.pnl_actual;
    if (r.won === 1) n_wins++;
    if (bankroll > peak) peak = bankroll;
    const dd = peak > 0 ? (peak - bankroll) / peak : 0;
    if (dd > maxDD) maxDD = dd;
    equity.push({ x: i + 1, bankroll, pnl_cum: total_pnl });
  }

  return {
    n_bets,
    n_wins,
    total_stake,
    total_pnl,
    final_bankroll: bankroll,
    max_drawdown_pct: maxDD,
    equity,
  };
}

function pct(v: number, digits = 1): string {
  if (Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function signedPct(v: number, digits = 1): string {
  if (Number.isNaN(v)) return "—";
  const s = (v * 100).toFixed(digits);
  return v >= 0 ? `+${s}%` : `${s}%`;
}

function money(v: number): string {
  if (Number.isNaN(v)) return "—";
  return `${v >= 0 ? "" : "−"}$${Math.abs(v).toFixed(2)}`;
}

function tone(v: number): string {
  if (v > 0) return "text-emerald-300";
  if (v < 0) return "text-rose-300";
  return "text-neutral-300";
}

const SVG_W = 720;
const SVG_H = 200;
const PAD = { top: 12, right: 12, bottom: 28, left: 44 };

export function CounterfactualReplay({
  rows,
}: {
  rows?: SettledReplayRow[];
}) {
  const [open, setOpen] = useState(false);
  const [threshold, setThreshold] = useState(0.05);
  const [kellyFrac, setKellyFrac] = useState(0.10);
  const [maxCap, setMaxCap] = useState(0.05);   // 5% of bankroll per-bet cap

  const actual = useMemo(() => actualSeries(rows ?? []), [rows]);
  const counter = useMemo(
    () => simulate(rows ?? [], threshold, kellyFrac, maxCap),
    [rows, threshold, kellyFrac, maxCap],
  );

  if (!rows || rows.length < 5) {
    return null;
  }

  // Shared y-axis range across both curves so the overlay reads correctly.
  const allBks = [
    ...actual.equity.map((p) => p.bankroll),
    ...counter.equity.map((p) => p.bankroll),
  ];
  const yMin = Math.min(...allBks, STARTING_BANKROLL * 0.8);
  const yMax = Math.max(...allBks, STARTING_BANKROLL * 1.2);
  const yRange = Math.max(yMax - yMin, 1);

  const xMax = rows.length;
  const xPos = (x: number) =>
    PAD.left + (x / xMax) * (SVG_W - PAD.left - PAD.right);
  const yPos = (v: number) =>
    SVG_H - PAD.bottom - ((v - yMin) / yRange) * (SVG_H - PAD.top - PAD.bottom);

  function pathFor(eq: ReplayResult["equity"]): string {
    return eq
      .map((p, i) => `${i === 0 ? "M" : "L"} ${xPos(p.x)} ${yPos(p.bankroll)}`)
      .join(" ");
  }

  const actualPnlPerDollar =
    actual.total_stake > 0 ? actual.total_pnl / actual.total_stake : NaN;
  const counterPnlPerDollar =
    counter.total_stake > 0 ? counter.total_pnl / counter.total_stake : NaN;
  const actualHit = actual.n_bets > 0 ? actual.n_wins / actual.n_bets : NaN;
  const counterHit = counter.n_bets > 0 ? counter.n_wins / counter.n_bets : NaN;

  const deltaPnlPerDollar = Number.isFinite(actualPnlPerDollar)
    ? counterPnlPerDollar - actualPnlPerDollar
    : NaN;
  const deltaFinalBk = counter.final_bankroll - actual.final_bankroll;

  return (
    <section>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex items-baseline gap-3 mb-3 select-none"
      >
        <h2 className="text-sm uppercase tracking-wider text-neutral-400">
          Counterfactual replay
        </h2>
        <span className="text-[10px] text-neutral-600">
          {rows.length} settled · {actual.n_bets} bets under actual policy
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
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/40 p-4 space-y-5">
          {/* Sliders */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <Slider
              label="threshold"
              value={threshold}
              min={0}
              max={0.2}
              step={0.005}
              onChange={setThreshold}
              format={(v) => `${(v * 100).toFixed(1)}%`}
              hint="skip bets where |edge| is below this"
            />
            <Slider
              label="kelly fraction"
              value={kellyFrac}
              min={0.025}
              max={0.5}
              step={0.025}
              onChange={setKellyFrac}
              format={(v) => v.toFixed(3)}
              hint="multiplier on full Kelly per bet"
            />
            <Slider
              label="max cap"
              value={maxCap}
              min={0.01}
              max={0.5}
              step={0.01}
              onChange={setMaxCap}
              format={(v) => `${(v * 100).toFixed(0)}%`}
              hint="stake ≤ cap × bankroll per bet"
            />
          </div>

          {/* Side-by-side stats */}
          <div className="grid grid-cols-2 gap-4">
            <ResultPanel
              title="actual (as deployed)"
              tone="neutral"
              n_bets={actual.n_bets}
              hit={actualHit}
              pnl_per_dollar={actualPnlPerDollar}
              total_pnl={actual.total_pnl}
              final_bankroll={actual.final_bankroll}
              max_dd={actual.max_drawdown_pct}
            />
            <ResultPanel
              title="counterfactual"
              tone={
                Number.isFinite(deltaPnlPerDollar)
                  ? deltaPnlPerDollar > 0
                    ? "good"
                    : deltaPnlPerDollar < 0
                      ? "bad"
                      : "neutral"
                  : "neutral"
              }
              n_bets={counter.n_bets}
              hit={counterHit}
              pnl_per_dollar={counterPnlPerDollar}
              total_pnl={counter.total_pnl}
              final_bankroll={counter.final_bankroll}
              max_dd={counter.max_drawdown_pct}
              delta={{
                pnl_per_dollar: deltaPnlPerDollar,
                final_bankroll: deltaFinalBk,
              }}
            />
          </div>

          {/* Equity overlay */}
          <div>
            <div className="text-[10px] uppercase tracking-wider text-neutral-500 mb-1">
              bankroll equity — actual vs counterfactual
            </div>
            <svg
              width="100%"
              viewBox={`0 0 ${SVG_W} ${SVG_H}`}
              role="img"
              aria-label="Equity curve overlay"
            >
              {/* axes */}
              <line
                x1={PAD.left}
                y1={SVG_H - PAD.bottom}
                x2={SVG_W - PAD.right}
                y2={SVG_H - PAD.bottom}
                stroke="#3f3f46"
                strokeWidth={1}
              />
              <line
                x1={PAD.left}
                y1={PAD.top}
                x2={PAD.left}
                y2={SVG_H - PAD.bottom}
                stroke="#3f3f46"
                strokeWidth={1}
              />
              {/* starting bankroll reference */}
              <line
                x1={PAD.left}
                y1={yPos(STARTING_BANKROLL)}
                x2={SVG_W - PAD.right}
                y2={yPos(STARTING_BANKROLL)}
                stroke="#52525b"
                strokeDasharray="3 4"
                strokeWidth={1}
              />
              <text
                x={PAD.left - 4}
                y={yPos(STARTING_BANKROLL) + 3}
                fontSize={9}
                fill="#71717a"
                textAnchor="end"
              >
                ${STARTING_BANKROLL.toFixed(0)}
              </text>
              <text
                x={PAD.left - 4}
                y={yPos(yMax) + 8}
                fontSize={9}
                fill="#71717a"
                textAnchor="end"
              >
                ${yMax.toFixed(0)}
              </text>
              <text
                x={PAD.left - 4}
                y={yPos(yMin) - 2}
                fontSize={9}
                fill="#71717a"
                textAnchor="end"
              >
                ${yMin.toFixed(0)}
              </text>
              <text
                x={(SVG_W - PAD.right + PAD.left) / 2}
                y={SVG_H - 6}
                fontSize={10}
                fill="#a1a1aa"
                textAnchor="middle"
              >
                bet index (chronological)
              </text>
              {/* actual line */}
              <path
                d={pathFor(actual.equity)}
                fill="none"
                stroke="#a1a1aa"
                strokeWidth={1.5}
              />
              {/* counterfactual line */}
              <path
                d={pathFor(counter.equity)}
                fill="none"
                stroke="#34d399"
                strokeWidth={1.75}
              />
              {/* legend */}
              <g transform={`translate(${SVG_W - PAD.right - 160}, ${PAD.top + 6})`}>
                <rect x={0} y={0} width={160} height={32} fill="#09090b" fillOpacity={0.6} stroke="#27272a" />
                <line x1={8} y1={11} x2={28} y2={11} stroke="#a1a1aa" strokeWidth={1.5} />
                <text x={32} y={14} fontSize={10} fill="#a1a1aa">actual</text>
                <line x1={8} y1={24} x2={28} y2={24} stroke="#34d399" strokeWidth={1.75} />
                <text x={32} y={27} fontSize={10} fill="#34d399">counterfactual</text>
              </g>
            </svg>
          </div>

          <p className="text-[10px] text-neutral-500 leading-relaxed">
            <span className="text-amber-300/80">⚠ replay caveats:</span> fills
            are held constant from the deployed bets — at very low thresholds
            the book wouldn't absorb 100% Kelly without slippage. p_blend is
            taken as-logged (α/γ aren't refit). Starting bankroll = $100;
            bankroll compounds across bets in chronological order.
          </p>
        </div>
      ) : null}
    </section>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  hint,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format: (v: number) => string;
  hint?: string;
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between mb-1">
        <span className="text-[10px] uppercase tracking-wider text-neutral-500">
          {label}
        </span>
        <span className="text-sm font-mono text-zinc-100">
          {format(value)}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full accent-emerald-500"
      />
      {hint ? (
        <div className="text-[10px] text-neutral-600 mt-1">{hint}</div>
      ) : null}
    </div>
  );
}

function ResultPanel({
  title,
  tone: panelTone,
  n_bets,
  hit,
  pnl_per_dollar,
  total_pnl,
  final_bankroll,
  max_dd,
  delta,
}: {
  title: string;
  tone: "good" | "bad" | "neutral";
  n_bets: number;
  hit: number;
  pnl_per_dollar: number;
  total_pnl: number;
  final_bankroll: number;
  max_dd: number;
  delta?: { pnl_per_dollar: number; final_bankroll: number };
}) {
  const borderTone =
    panelTone === "good"
      ? "border-emerald-700/40"
      : panelTone === "bad"
        ? "border-rose-700/40"
        : "border-zinc-800";
  return (
    <div className={`rounded-lg border ${borderTone} p-3`}>
      <div className="text-[10px] uppercase tracking-wider text-neutral-500 mb-2">
        {title}
      </div>
      <div className="grid grid-cols-3 gap-x-3 gap-y-2 text-sm">
        <Stat label="n bets" value={n_bets.toString()} />
        <Stat label="hit" value={pct(hit)} />
        <Stat
          label="PnL/$"
          value={signedPct(pnl_per_dollar)}
          tone={tone(pnl_per_dollar)}
          delta={
            delta && Number.isFinite(delta.pnl_per_dollar)
              ? signedPct(delta.pnl_per_dollar)
              : undefined
          }
          deltaTone={delta ? tone(delta.pnl_per_dollar) : undefined}
        />
        <Stat
          label="Σ PnL"
          value={money(total_pnl)}
          tone={tone(total_pnl)}
        />
        <Stat
          label="final BK"
          value={money(final_bankroll)}
          tone={tone(final_bankroll - STARTING_BANKROLL)}
          delta={delta ? money(delta.final_bankroll) : undefined}
          deltaTone={delta ? tone(delta.final_bankroll) : undefined}
        />
        <Stat label="max DD" value={pct(max_dd)} tone="text-rose-300" />
      </div>
    </div>
  );
}

function Stat({
  label,
  value,
  tone,
  delta,
  deltaTone,
}: {
  label: string;
  value: string;
  tone?: string;
  delta?: string;
  deltaTone?: string;
}) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-neutral-500">
        {label}
      </div>
      <div className={`font-mono ${tone ?? "text-zinc-100"}`}>{value}</div>
      {delta != null ? (
        <div className={`text-[10px] font-mono ${deltaTone ?? ""}`}>
          Δ {delta}
        </div>
      ) : null}
    </div>
  );
}
