"use client";

import { Fragment, useState } from "react";
import type { RecentBet } from "@/lib/snapshot";
import { BetDrillDown } from "@/components/BetDrillDown";

function fmtDate(s: string | null) {
  if (!s) return "—";
  // strip fractional seconds / TZ for readability; keep "2026-05-12 22:30"
  return s.slice(0, 16).replace("T", " ");
}

function fmtPct(v: number | null) {
  return v == null ? "—" : `${(v * 100).toFixed(1)}%`;
}

function fmtSigned(v: number | null) {
  if (v == null) return "—";
  const s = (v * 100).toFixed(1);
  return v >= 0 ? `+${s}%` : `${s}%`;
}

function outcomeTone(o: string | null) {
  if (o === "W") return "text-emerald-400";
  if (o === "L") return "text-rose-400";
  return "text-neutral-500";
}

function sportBadge(sport: string) {
  const colors: Record<string, string> = {
    mlb: "bg-blue-900/40 text-blue-300",
    nba: "bg-orange-900/40 text-orange-300",
    wnba: "bg-pink-900/40 text-pink-300",
    tennis: "bg-yellow-900/40 text-yellow-300",
    atp: "bg-yellow-900/40 text-yellow-300",
    wta: "bg-amber-900/40 text-amber-300",
    lol: "bg-purple-900/40 text-purple-300",
  };
  return colors[sport] ?? "bg-neutral-800 text-neutral-300";
}

// Stable identity for a bet so the toggled-row state survives re-renders
// (which happen on variant-filter changes for MLB). Falls back to index
// when the bet doesn't have enough taxonomy to uniquely identify itself.
function betKey(b: RecentBet, i: number): string {
  return [b.sport, b.variant ?? "", b.decision_at ?? "", b.team ?? "", b.side ?? "", i].join("|");
}

export function RecentBets({ bets }: { bets: RecentBet[] }) {
  // Variant column is MLB-only (only MLB ever emits multiple A/B/C/D/D1
  // strategies on the same paper_trades.csv). Hide entirely for single-
  // variant sports so the table doesn't carry an "—" column with no info.
  const showVariant = bets.some((b) => !!b.variant);
  // Number of base columns (excluding expand-chevron column). Used for the
  // colspan of the drill-down row so it spans the whole table width.
  const baseCols = showVariant ? 11 : 10;
  const [open, setOpen] = useState<Set<string>>(() => new Set());

  function toggle(k: string) {
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(k)) next.delete(k);
      else next.add(k);
      return next;
    });
  }

  return (
    <section>
      <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
        Recent bets ({bets.length})
      </h2>
      <div className="overflow-x-auto rounded-lg border border-neutral-800">
        <table className="w-full text-sm">
          <thead className="bg-neutral-900/80 text-xs uppercase text-neutral-500">
            <tr>
              <Th className="w-8" />
              <Th>when</Th>
              <Th>sport</Th>
              {showVariant && <Th>variant</Th>}
              <Th>matchup</Th>
              <Th right>edge</Th>
              <Th right>p_blend</Th>
              <Th right>p_pm</Th>
              <Th right>stake</Th>
              <Th right>fill</Th>
              <Th right>outcome</Th>
              <Th right>pnl</Th>
            </tr>
          </thead>
          <tbody>
            {bets.map((b, i) => {
              const k = betKey(b, i);
              const isOpen = open.has(k);
              return (
                <Fragment key={k}>
                  <tr
                    onClick={() => toggle(k)}
                    className={[
                      "border-t border-neutral-900/60 cursor-pointer",
                      isOpen ? "bg-zinc-900/60" : "hover:bg-neutral-900/40",
                    ].join(" ")}
                  >
                    <Td className="text-neutral-500 select-none">
                      <span className={`inline-block transition-transform ${isOpen ? "rotate-90" : ""}`}>
                        ▸
                      </span>
                    </Td>
                    <Td className="text-neutral-400 whitespace-nowrap">
                      {fmtDate(b.decision_at)}
                    </Td>
                    <Td>
                      <span
                        className={`px-2 py-0.5 rounded text-xs ${sportBadge(b.sport)}`}
                      >
                        {b.sport}
                      </span>
                    </Td>
                    {showVariant && (
                      <Td>
                        {b.variant ? (
                          <span
                            className={`px-2 py-0.5 rounded text-xs font-mono ${
                              b.variant === "D1"
                                ? "bg-emerald-900/40 text-emerald-300"
                                : "bg-neutral-800 text-neutral-400"
                            }`}
                          >
                            {b.variant}
                          </span>
                        ) : (
                          <span className="text-neutral-600 text-xs">—</span>
                        )}
                      </Td>
                    )}
                    <Td>
                      <span className="font-semibold text-neutral-100">
                        {b.team ?? "—"}
                      </span>
                      <span className="text-neutral-600"> vs </span>
                      <span className="text-neutral-400">{b.opp ?? "—"}</span>
                      {b.side && (
                        <span className="ml-1 text-[10px] text-neutral-500">
                          ({b.side})
                        </span>
                      )}
                    </Td>
                    <Td right tone={b.edge != null && b.edge >= 0
                      ? "text-emerald-400"
                      : "text-rose-400"}>
                      {fmtSigned(b.edge)}
                    </Td>
                    <Td right>{fmtPct(b.p_blend)}</Td>
                    <Td right>{fmtPct(b.p_pm)}</Td>
                    <Td right>
                      {b.stake != null ? `$${b.stake.toFixed(2)}` : "—"}
                    </Td>
                    <Td right>{b.fill != null ? b.fill.toFixed(3) : "—"}</Td>
                    <Td right tone={outcomeTone(b.outcome)}>
                      {b.outcome ?? "—"}
                    </Td>
                    <Td right tone={b.pnl != null && b.pnl >= 0
                      ? "text-emerald-400"
                      : "text-rose-400"}>
                      {b.pnl != null
                        ? (b.pnl >= 0 ? "+" : "") + `$${b.pnl.toFixed(2)}`
                        : "—"}
                    </Td>
                  </tr>
                  {isOpen ? (
                    <tr className="bg-zinc-950/20">
                      <td colSpan={baseCols + 1} className="p-0">
                        <BetDrillDown bet={b} />
                      </td>
                    </tr>
                  ) : null}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function Th({
  children,
  right,
  className,
}: {
  children?: React.ReactNode;
  right?: boolean;
  className?: string;
}) {
  return (
    <th
      className={[
        "px-3 py-2 text-left font-medium",
        right ? "text-right" : "",
        className ?? "",
      ]
        .filter(Boolean)
        .join(" ")}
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
        right ? "text-right" : "",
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
