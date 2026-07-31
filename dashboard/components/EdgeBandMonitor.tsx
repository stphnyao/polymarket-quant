import { EdgeBandMonitor as MonitorData, EdgeBandRow } from "@/lib/snapshot";

function pct(v: number | null | undefined, dp: number = 1) {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(dp)}%`;
}

function signed(v: number | null | undefined, dp: number = 1, suffix = "%") {
  if (v == null || !Number.isFinite(v)) return "—";
  const x = v * (suffix === "%" ? 100 : 1);
  return `${x >= 0 ? "+" : ""}${x.toFixed(dp)}${suffix}`;
}

function toneFor(v: number | null | undefined) {
  if (v == null || !Number.isFinite(v)) return "text-neutral-600";
  if (v > 0.01) return "text-emerald-400";
  if (v < -0.01) return "text-rose-400";
  return "text-neutral-300";
}

function isTrap(band: string): boolean {
  return band.includes("⚠") || band.startsWith("0.06");
}

/**
 * Per-band edge-vs-BE breakdown for MLB D2. Shows the structural holdout
 * expectation alongside live D2 results — drift in either column flags that
 * the "trap zone" is shifting or the production cohort is mis-calibrated.
 */
export function EdgeBandMonitor({
  monitor,
}: {
  monitor: MonitorData | null | undefined;
}) {
  if (!monitor || !monitor.bands || monitor.bands.length === 0) return null;
  const rows = monitor.bands;
  const totalLive = rows.reduce((s, r) => s + (r.live_n ?? 0), 0);
  const generated = monitor.generated_at?.slice(0, 16).replace("T", " ") ?? "—";

  return (
    <section className="rounded-lg border border-neutral-800 bg-neutral-900/40 p-4">
      <header className="flex items-baseline justify-between mb-2">
        <h2 className="text-sm font-medium text-neutral-300">
          Edge-band monitor
        </h2>
        <span className="text-[10px] text-neutral-500">
          variant={monitor.variant} · live n={totalLive} · {generated}
        </span>
      </header>
      <div className="overflow-x-auto">
        <table className="text-xs w-full font-mono">
          <thead className="text-neutral-500">
            <tr className="border-b border-neutral-800">
              <th className="text-left pl-1 py-1.5 font-normal">band</th>
              <th
                className="text-right pr-2 font-normal border-l border-neutral-800 pl-2"
                colSpan={4}
              >
                holdout (5-fold CV)
              </th>
              <th
                className="text-right pr-1 font-normal border-l border-neutral-800 pl-2"
                colSpan={4}
              >
                live D2
              </th>
            </tr>
            <tr className="border-b border-neutral-800 text-[10px]">
              <th className="text-left pl-1 py-1 font-normal"></th>
              <th className="text-right pr-2 font-normal border-l border-neutral-800 pl-2">
                n
              </th>
              <th className="text-right pr-2 font-normal">hit</th>
              <th className="text-right pr-2 font-normal">edge</th>
              <th className="text-right pr-2 font-normal">PnL/u</th>
              <th className="text-right pr-2 font-normal border-l border-neutral-800 pl-2">
                n
              </th>
              <th className="text-right pr-2 font-normal">hit</th>
              <th className="text-right pr-2 font-normal">edge</th>
              <th className="text-right pr-1 font-normal">PnL/u</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r: EdgeBandRow, i: number) => {
              const trap = isTrap(r.band);
              const haveLive = (r.live_n ?? 0) > 0;
              return (
                <tr
                  key={i}
                  className={`border-b border-neutral-900 ${
                    trap ? "bg-amber-950/30" : ""
                  }`}
                >
                  <td
                    className={`text-left pl-1 py-1 tabular-nums ${
                      trap ? "text-amber-400" : "text-neutral-300"
                    }`}
                  >
                    {r.band}
                  </td>
                  <td className="text-right pr-2 tabular-nums border-l border-neutral-800 pl-2 text-neutral-500">
                    {r.holdout_n ?? 0}
                  </td>
                  <td className="text-right pr-2 tabular-nums">
                    {pct(r.holdout_hit)}
                  </td>
                  <td
                    className={`text-right pr-2 tabular-nums ${toneFor(
                      r.holdout_edge_vs_be,
                    )}`}
                  >
                    {signed(r.holdout_edge_vs_be)}
                  </td>
                  <td
                    className={`text-right pr-2 tabular-nums ${toneFor(
                      r.holdout_pnl_per_unit,
                    )}`}
                  >
                    {signed(r.holdout_pnl_per_unit)}
                  </td>
                  <td className="text-right pr-2 tabular-nums border-l border-neutral-800 pl-2 text-neutral-500">
                    {r.live_n ?? 0}
                  </td>
                  {haveLive ? (
                    <>
                      <td className="text-right pr-2 tabular-nums">
                        {pct(r.live_hit)}
                      </td>
                      <td
                        className={`text-right pr-2 tabular-nums ${toneFor(
                          r.live_edge_vs_be,
                        )}`}
                      >
                        {signed(r.live_edge_vs_be)}
                      </td>
                      <td
                        className={`text-right pr-1 tabular-nums ${toneFor(
                          r.live_pnl_per_unit,
                        )}`}
                      >
                        {signed(r.live_pnl_per_unit)}
                      </td>
                    </>
                  ) : (
                    <td
                      colSpan={3}
                      className="text-right pr-1 text-neutral-700"
                    >
                      —
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-[10px] text-neutral-600">
        Holdout = 5-fold time-series CV on D2's training panel. Live = settled
        D2 paper trades. PnL/u = mean per-unit PnL (1$ stake at the Polymarket
        fill, 1% taker fee). Amber row = trap zone — D2 currently skips this
        band via its donut filter. Watch for the trap zone shifting band over
        time.
      </p>
    </section>
  );
}
