import type { Calibration } from "@/lib/snapshot";

// Reliability diagram + Brier-over-time + ECE callout for settled bets.
// Always renders in a fixed two-column layout: scatter on the left, Brier
// sparkline + numeric callouts on the right. Bins with n=0 still render
// as light grid points so the diagonal stays anchored visually.
//
// "Bet-only" caveat (top of card): we only have outcomes for bets we
// placed (edge >= threshold). True reliability would also need PASS rows.
// Worth labelling so the reader doesn't over-interpret the curve at
// extreme p_blend bins.

function pct(v: number | null | undefined, digits = 1): string {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

function num(v: number | null | undefined, digits = 4): string {
  if (v == null || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

function eceTone(ece: number): string {
  if (ece < 0.03) return "text-emerald-300";
  if (ece < 0.08) return "text-amber-300";
  return "text-rose-300";
}

function eceLabel(ece: number): string {
  if (ece < 0.03) return "well-calibrated";
  if (ece < 0.08) return "slight drift";
  return "miscalibrated";
}

const SVG_W = 360;
const SVG_H = 280;
const PAD = { top: 16, right: 16, bottom: 32, left: 40 };

function scatterX(v: number): number {
  return PAD.left + v * (SVG_W - PAD.left - PAD.right);
}
function scatterY(v: number): number {
  return SVG_H - PAD.bottom - v * (SVG_H - PAD.top - PAD.bottom);
}

const BRIER_W = 360;
const BRIER_H = 80;
const BPAD = { top: 8, right: 8, bottom: 22, left: 32 };

export function CalibrationCard({
  calibration,
}: {
  calibration?: Calibration | null;
}) {
  if (!calibration) {
    return (
      <section>
        <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
          Calibration
        </h2>
        <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-4 text-sm text-neutral-500">
          Fewer than 5 settled bets — not enough signal to compute a
          reliability diagram yet.
        </div>
      </section>
    );
  }

  const filled = calibration.reliability.filter(
    (b) => b.n > 0 && b.predicted_avg != null && b.realized_rate != null,
  );
  const maxN = Math.max(1, ...filled.map((b) => b.n));
  const minR = 3;
  const maxR = 14;
  const radius = (n: number) =>
    minR + (n / maxN) * (maxR - minR);

  // Brier sparkline scaling. We don't expand to 0—1; just clamp to observed
  // range with a touch of padding so changes look meaningful at small Brier.
  const brierVals = calibration.brier_over_time.map((p) => p.brier);
  const bMin = brierVals.length ? Math.min(...brierVals) : 0;
  const bMax = brierVals.length ? Math.max(...brierVals) : 1;
  const bRange = Math.max(bMax - bMin, 0.005);
  const brierX = (i: number, n: number) => {
    if (n <= 1) return BPAD.left;
    return (
      BPAD.left + (i / (n - 1)) * (BRIER_W - BPAD.left - BPAD.right)
    );
  };
  const brierY = (v: number) => {
    const t = (v - (bMin - bRange * 0.1)) / (bRange * 1.2);
    return (
      BRIER_H - BPAD.bottom - t * (BRIER_H - BPAD.top - BPAD.bottom)
    );
  };

  return (
    <section>
      <div className="flex items-baseline justify-between mb-3">
        <h2 className="text-sm uppercase tracking-wider text-neutral-400">
          Calibration
        </h2>
        <span className="text-[10px] text-neutral-600">
          bet-only · {calibration.n_settled} settled
        </span>
      </div>
      <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-4">
        <div className="grid md:grid-cols-[auto_1fr] gap-6">
          {/* Reliability scatter */}
          <div>
            <div className="text-[10px] uppercase tracking-wider text-neutral-500 mb-2">
              reliability — predicted vs realized
            </div>
            <svg
              width={SVG_W}
              height={SVG_H}
              role="img"
              aria-label="Reliability diagram"
            >
              {/* axes */}
              <line
                x1={scatterX(0)} y1={scatterY(0)}
                x2={scatterX(1)} y2={scatterY(0)}
                stroke="#3f3f46" strokeWidth={1}
              />
              <line
                x1={scatterX(0)} y1={scatterY(0)}
                x2={scatterX(0)} y2={scatterY(1)}
                stroke="#3f3f46" strokeWidth={1}
              />
              {/* perfect-calibration diagonal y=x */}
              <line
                x1={scatterX(0)} y1={scatterY(0)}
                x2={scatterX(1)} y2={scatterY(1)}
                stroke="#52525b" strokeDasharray="3 4" strokeWidth={1}
              />
              {/* tick labels */}
              {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                <g key={v}>
                  <text
                    x={scatterX(v)} y={SVG_H - PAD.bottom + 14}
                    fontSize={10} fill="#71717a" textAnchor="middle"
                  >
                    {`${(v * 100).toFixed(0)}%`}
                  </text>
                  <text
                    x={PAD.left - 6} y={scatterY(v) + 3}
                    fontSize={10} fill="#71717a" textAnchor="end"
                  >
                    {`${(v * 100).toFixed(0)}%`}
                  </text>
                </g>
              ))}
              <text
                x={(SVG_W - PAD.right + PAD.left) / 2}
                y={SVG_H - 4}
                fontSize={10} fill="#a1a1aa" textAnchor="middle"
              >
                predicted (p_blend)
              </text>
              <text
                x={10} y={SVG_H / 2}
                fontSize={10} fill="#a1a1aa"
                transform={`rotate(-90 10 ${SVG_H / 2})`}
                textAnchor="middle"
              >
                realized win-rate
              </text>
              {/* bin points */}
              {filled.map((b, i) => (
                <g key={i}>
                  <circle
                    cx={scatterX(b.predicted_avg as number)}
                    cy={scatterY(b.realized_rate as number)}
                    r={radius(b.n)}
                    fill="#10b98166"
                    stroke="#10b981"
                    strokeWidth={1}
                  >
                    <title>
                      {`bin ${(b.bin_lo * 100).toFixed(0)}-${(b.bin_hi * 100).toFixed(0)}%`}
                      {` · n=${b.n} · predicted ${(b.predicted_avg as number * 100).toFixed(1)}%`}
                      {` · realized ${(b.realized_rate as number * 100).toFixed(1)}%`}
                    </title>
                  </circle>
                </g>
              ))}
            </svg>
          </div>

          {/* Right column: ECE + Brier + sparkline */}
          <div className="space-y-4 min-w-0">
            <div>
              <div className="text-[10px] uppercase tracking-wider text-neutral-500">
                expected calibration error (ECE)
              </div>
              <div className={`text-2xl font-mono ${eceTone(calibration.ece)}`}>
                {num(calibration.ece, 4)}
              </div>
              <div className="text-[10px] text-neutral-500">
                {eceLabel(calibration.ece)} · weighted mean |predicted − realized|
                per bin
              </div>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div>
                <div className="text-[10px] uppercase tracking-wider text-neutral-500">
                  Brier (total)
                </div>
                <div className="text-base font-mono text-zinc-100">
                  {num(calibration.brier_total, 4)}
                </div>
                <div className="text-[10px] text-neutral-600">
                  lower is better · 0.25 = coin-flip
                </div>
              </div>
              <div>
                <div className="text-[10px] uppercase tracking-wider text-neutral-500">
                  n settled
                </div>
                <div className="text-base font-mono text-zinc-100">
                  {calibration.n_settled}
                </div>
              </div>
            </div>

            {calibration.brier_over_time.length >= 2 ? (
              <div>
                <div className="text-[10px] uppercase tracking-wider text-neutral-500 mb-1">
                  Brier rolling-30d
                </div>
                <svg width={BRIER_W} height={BRIER_H} role="img"
                  aria-label="Brier score over time">
                  {/* y range labels */}
                  <text x={BPAD.left - 4} y={BPAD.top + 8} fontSize={9}
                    fill="#71717a" textAnchor="end">
                    {(bMax + bRange * 0.1).toFixed(3)}
                  </text>
                  <text x={BPAD.left - 4} y={BRIER_H - BPAD.bottom + 2}
                    fontSize={9} fill="#71717a" textAnchor="end">
                    {Math.max(0, bMin - bRange * 0.1).toFixed(3)}
                  </text>
                  {/* baseline coin-flip reference if it fits */}
                  {bMin <= 0.25 && 0.25 <= bMax + bRange * 0.1 ? (
                    <line
                      x1={BPAD.left} y1={brierY(0.25)}
                      x2={BRIER_W - BPAD.right} y2={brierY(0.25)}
                      stroke="#52525b" strokeDasharray="2 3" strokeWidth={1}
                    />
                  ) : null}
                  {/* path */}
                  <path
                    d={calibration.brier_over_time
                      .map((p, i, arr) =>
                        `${i === 0 ? "M" : "L"} ${brierX(i, arr.length)} ${brierY(p.brier)}`,
                      )
                      .join(" ")}
                    fill="none"
                    stroke="#60a5fa"
                    strokeWidth={1.5}
                  />
                  {/* points */}
                  {calibration.brier_over_time.map((p, i, arr) => (
                    <circle
                      key={i}
                      cx={brierX(i, arr.length)}
                      cy={brierY(p.brier)}
                      r={2.5}
                      fill="#60a5fa"
                    >
                      <title>
                        {`${p.date} · brier=${p.brier.toFixed(4)} · n=${p.n}`}
                      </title>
                    </circle>
                  ))}
                  {/* date axis ends */}
                  <text x={BPAD.left} y={BRIER_H - 4} fontSize={9}
                    fill="#71717a">
                    {calibration.brier_over_time[0].date}
                  </text>
                  <text x={BRIER_W - BPAD.right} y={BRIER_H - 4}
                    fontSize={9} fill="#71717a" textAnchor="end">
                    {calibration.brier_over_time.at(-1)!.date}
                  </text>
                </svg>
              </div>
            ) : (
              <div className="text-[10px] text-neutral-500">
                Brier-over-time needs at least 2 weekly samples; not enough
                bets across time yet.
              </div>
            )}

            <p className="text-[10px] text-neutral-500 leading-relaxed">
              <span className="text-amber-300/80">⚠ bet-only:</span> reliability
              is computed on settled BETs (edge ≥ threshold), not on every
              prediction. True calibration would also require PASS rows.
              Extreme-p_blend bins (≥80% or ≤20%) may carry survivorship
              bias from the threshold gate.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
