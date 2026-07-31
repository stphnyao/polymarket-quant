import { HoldoutBenchmark, ThresholdSweepRow } from "@/lib/snapshot";

function pct(v: number | null | undefined, dp: number = 1) {
  if (v == null || !Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(dp)}%`;
}

function signed(v: number | null | undefined, dp: number = 1, suffix = "%") {
  if (v == null || !Number.isFinite(v)) return "—";
  const x = v * (suffix === "%" ? 100 : 1);
  return `${x >= 0 ? "+" : ""}${x.toFixed(dp)}${suffix}`;
}

function num(v: number | null | undefined, dp: number = 2) {
  if (v == null || !Number.isFinite(v)) return "—";
  return v.toFixed(dp);
}

/** Threshold sweep table — shows what the holdout looks like at each
 * production-candidate threshold. Highlights the deployed threshold row. */
export function ThresholdSweep({
  holdout,
  deployedThreshold,
}: {
  holdout: HoldoutBenchmark | null | undefined;
  deployedThreshold?: number;
}) {
  if (!holdout?.threshold_sweep || holdout.threshold_sweep.length === 0) {
    return null;
  }
  const rows = holdout.threshold_sweep;
  const thr0 = deployedThreshold ?? holdout.threshold;
  const eq = (a: number, b: number) => Math.abs(a - b) < 1e-9;

  return (
    <section className="rounded-lg border border-neutral-800 bg-neutral-900/40 p-4">
      <header className="flex items-baseline justify-between mb-2">
        <h2 className="text-sm font-medium text-neutral-300">
          Holdout threshold sweep
        </h2>
        <span className="text-[10px] text-neutral-500">
          n_holdout={holdout.n_holdout ?? "—"} ·
          {" "}deployed thr={thr0.toFixed(2)}
        </span>
      </header>
      <div className="overflow-x-auto">
        <table className="text-xs w-full font-mono">
          <thead className="text-neutral-500">
            <tr className="border-b border-neutral-800">
              <th className="text-right pr-3 py-1.5 font-normal">thr</th>
              <th className="text-right pr-3 font-normal">bets</th>
              <th className="text-right pr-3 font-normal">hit%</th>
              <th className="text-right pr-3 font-normal">fill%</th>
              <th className="text-right pr-3 font-normal">edge</th>
              <th className="text-right pr-3 font-normal">PnL/$</th>
              <th className="text-right pr-3 font-normal">final</th>
              <th className="text-right pr-3 font-normal">Sharpe</th>
              <th className="text-right pr-1 font-normal">maxDD</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r: ThresholdSweepRow, i: number) => {
              const isDeployed = eq(r.thr, thr0);
              const noBets = (r.n_bets ?? 0) === 0;
              const ppdTone =
                r.pnl_per_dollar == null
                  ? "text-neutral-600"
                  : r.pnl_per_dollar > 0
                  ? "text-emerald-400"
                  : "text-rose-400";
              const sharpeTone =
                r.sharpe == null
                  ? "text-neutral-600"
                  : r.sharpe >= 1
                  ? "text-emerald-400"
                  : r.sharpe > 0
                  ? "text-neutral-300"
                  : "text-rose-400";
              return (
                <tr
                  key={i}
                  className={`border-b border-neutral-900 ${
                    isDeployed ? "bg-neutral-800/50" : ""
                  }`}
                >
                  <td className="text-right pr-3 py-1 tabular-nums">
                    {r.thr.toFixed(2)}
                    {isDeployed && (
                      <span className="ml-1 text-[9px] text-amber-400">●</span>
                    )}
                  </td>
                  <td className="text-right pr-3 tabular-nums">
                    {r.n_bets ?? 0}
                  </td>
                  {noBets ? (
                    <td
                      colSpan={7}
                      className="text-neutral-600 text-center"
                    >
                      no bets at this threshold
                    </td>
                  ) : (
                    <>
                      <td className="text-right pr-3 tabular-nums">
                        {pct(r.hit_rate)}
                      </td>
                      <td className="text-right pr-3 tabular-nums text-neutral-500">
                        {pct(r.avg_fill)}
                      </td>
                      <td className="text-right pr-3 tabular-nums">
                        {signed(r.edge_vs_be)}
                      </td>
                      <td
                        className={`text-right pr-3 tabular-nums ${ppdTone}`}
                      >
                        {signed(r.pnl_per_dollar)}
                      </td>
                      <td className="text-right pr-3 tabular-nums">
                        ${num(r.final_bk)}
                      </td>
                      <td
                        className={`text-right pr-3 tabular-nums ${sharpeTone}`}
                      >
                        {signed(r.sharpe, 2, "")}
                      </td>
                      <td className="text-right pr-1 tabular-nums">
                        {signed(r.max_dd)}
                      </td>
                    </>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-[10px] text-neutral-600">
        Same OOS panel, replayed at each threshold. ● = deployed setting.
        Bets sized via Kelly@0.10 with $100 starting bankroll, $0.50 min stake,
        1% taker fee.
      </p>
    </section>
  );
}
