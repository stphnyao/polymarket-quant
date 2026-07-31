"use client";

import type { RecentBet } from "@/lib/snapshot";

// Expanded-row content shown when the user clicks the chevron on a RecentBets
// row. Renders four blocks:
//   1. Probabilities — raw → cal → blend vs market, with edge bar
//   2. Decision context — α, γ, threshold, kelly_frac, bankroll
//   3. Execution — stake, fill, holding time, outcome, pnl, closing market, CLV
//   4. Taxonomy — sport-specific facts (starting pitchers, surface, league, …)
//
// Every field is null-tolerant: if the backend couldn't extract it (e.g. MLB
// doesn't log α per-row yet), the value greys out and reads "—" so the user
// can see at a glance which sports have which signals.

function pct(v: number | null | undefined, digits = 1): string {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function signedPct(v: number | null | undefined, digits = 1): string {
  if (v == null || Number.isNaN(v)) return "—";
  const s = (v * 100).toFixed(digits);
  return v >= 0 ? `+${s}%` : `${s}%`;
}

function num(v: number | null | undefined, digits = 3): string {
  if (v == null || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function money(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return "—";
  return `$${v.toFixed(2)}`;
}

function fmtHoldingMin(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return "—";
  if (v < 60) return `${Math.round(v)}m`;
  if (v < 60 * 24) return `${(v / 60).toFixed(1)}h`;
  return `${(v / 60 / 24).toFixed(1)}d`;
}

function Stat({
  label,
  value,
  tone = "neutral",
  hint,
}: {
  label: string;
  value: string;
  tone?: "good" | "bad" | "neutral" | "muted";
  hint?: string;
}) {
  const cls =
    tone === "good"
      ? "text-emerald-300"
      : tone === "bad"
        ? "text-rose-300"
        : tone === "muted"
          ? "text-neutral-600"
          : "text-zinc-100";
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wider text-neutral-500">
        {label}
      </div>
      <div className={`text-sm font-mono ${cls}`}>{value}</div>
      {hint ? (
        <div className="text-[10px] text-neutral-600 mt-0.5">{hint}</div>
      ) : null}
    </div>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <h4 className="text-[10px] uppercase tracking-wider text-neutral-500 mb-2">
        {title}
      </h4>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">{children}</div>
    </div>
  );
}

// Horizontal edge bar — centred at 0, span ±0.20 (clipped). p_blend point on
// left, p_pm on right, gap between = edge. Quick visual for "is the edge
// driven by p_blend going up or p_pm going down?".
function EdgeBar({
  pBlend,
  pPm,
}: {
  pBlend: number | null | undefined;
  pPm: number | null | undefined;
}) {
  if (pBlend == null || pPm == null) return null;
  const lo = Math.min(pBlend, pPm);
  const hi = Math.max(pBlend, pPm);
  const xLo = `${(lo * 100).toFixed(1)}%`;
  const xHi = `${(hi * 100).toFixed(1)}%`;
  const edge = pBlend - pPm;
  const tone =
    edge > 0 ? "bg-emerald-500/70" : edge < 0 ? "bg-rose-500/70" : "bg-zinc-600";
  return (
    <div className="col-span-2 sm:col-span-4">
      <div className="text-[10px] uppercase tracking-wider text-neutral-500 mb-1">
        edge bar (0% → 100%)
      </div>
      <div className="relative h-3 bg-neutral-950/60 rounded">
        <div
          className={`absolute h-3 rounded ${tone}`}
          style={{ left: xLo, width: `${(hi - lo) * 100}%` }}
        />
        {/* p_pm marker (orange) */}
        <div
          className="absolute -top-1 h-5 w-px bg-orange-400"
          style={{ left: `${(pPm * 100).toFixed(1)}%` }}
          title={`p_pm = ${(pPm * 100).toFixed(1)}%`}
        />
        {/* p_blend marker (white) */}
        <div
          className="absolute -top-1 h-5 w-px bg-zinc-100"
          style={{ left: `${(pBlend * 100).toFixed(1)}%` }}
          title={`p_blend = ${(pBlend * 100).toFixed(1)}%`}
        />
      </div>
      <div className="flex justify-between text-[10px] text-neutral-500 mt-1">
        <span>
          p_blend <span className="text-zinc-100">{pct(pBlend)}</span>
        </span>
        <span>
          p_pm <span className="text-orange-300">{pct(pPm)}</span>
        </span>
      </div>
    </div>
  );
}

export function BetDrillDown({ bet }: { bet: RecentBet }) {
  const pnlTone =
    bet.pnl == null
      ? "muted"
      : bet.pnl > 0
        ? "good"
        : bet.pnl < 0
          ? "bad"
          : "neutral";
  const edgeTone =
    bet.edge == null
      ? "muted"
      : bet.edge > 0
        ? "good"
        : "bad";
  const clvTone =
    bet.clv == null
      ? "muted"
      : bet.clv > 0
        ? "good"
        : bet.clv < 0
          ? "bad"
          : "neutral";

  return (
    <div className="p-4 bg-zinc-950/40 border-t border-zinc-800/60 space-y-5">
      <Section title="probabilities">
        <Stat label="p_raw (model)" value={pct(bet.p_raw)} hint="pre-iso" />
        <Stat label="p_cal (post-iso)" value={pct(bet.p_cal)} hint="calibrated" />
        <Stat label="p_blend" value={pct(bet.p_blend)} hint="α/γ-pooled" />
        <Stat label="p_pm (market)" value={pct(bet.p_pm)} hint="at decision" />
        <EdgeBar pBlend={bet.p_blend} pPm={bet.p_pm} />
        <Stat label="edge" value={signedPct(bet.edge)} tone={edgeTone} />
      </Section>

      <Section title="decision context">
        <Stat label="α at decision" value={num(bet.alpha, 3)} />
        <Stat label="γ at decision" value={num(bet.gamma, 3)} />
        <Stat label="threshold" value={pct(bet.threshold, 2)} />
        <Stat label="kelly frac" value={num(bet.kelly_frac, 2)} />
        <Stat label="bankroll" value={money(bet.bankroll)} />
        {bet.variant ? (
          <Stat label="variant" value={bet.variant} />
        ) : null}
      </Section>

      <Section title="execution">
        <Stat label="stake" value={money(bet.stake)} />
        <Stat label="fill" value={num(bet.fill, 3)} />
        <Stat label="outcome" value={bet.outcome ?? "—"}
          tone={bet.outcome === "W" ? "good"
            : bet.outcome === "L" ? "bad"
            : "muted"} />
        <Stat label="pnl" value={money(bet.pnl)} tone={pnlTone} />
        <Stat label="closing pm" value={pct(bet.closing_pm)} />
        <Stat label="CLV" value={signedPct(bet.clv)} tone={clvTone}
          hint="closing-line value" />
        <Stat label="holding" value={fmtHoldingMin(bet.holding_min)} />
        <Stat label="settled" value={bet.settled_at?.slice(0, 16).replace("T", " ") ?? "—"}
          tone="muted" />
      </Section>

      {bet.taxonomy && bet.taxonomy.length > 0 ? (
        <Section title="taxonomy">
          {bet.taxonomy.map((t, i) => (
            <Stat key={i} label={t.label} value={t.value} />
          ))}
        </Section>
      ) : null}
    </div>
  );
}
