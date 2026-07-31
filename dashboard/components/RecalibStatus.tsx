import type { RecalibStatus as RecalibStatusType } from "@/lib/snapshot";

const STATUS_STYLE: Record<
  RecalibStatusType["status"],
  { dot: string; text: string; label: string }
> = {
  ok:      { dot: "bg-emerald-400", text: "text-emerald-300", label: "on schedule" },
  late:    { dot: "bg-amber-400",   text: "text-amber-300",   label: "late" },
  failed:  { dot: "bg-rose-500",    text: "text-rose-300",    label: "failed" },
  unknown: { dot: "bg-neutral-500", text: "text-neutral-400", label: "unknown" },
};

function fmtAge(h: number | null) {
  if (h == null) return "—";
  return h < 48 ? `${h.toFixed(0)}h ago` : `${(h / 24).toFixed(1)}d ago`;
}

/** Compact one-line indicator for the SportCard. */
export function RecalibInline({ recalib }: { recalib?: RecalibStatusType }) {
  if (!recalib) return null;
  const s = STATUS_STYLE[recalib.status];
  return (
    <span className="inline-flex items-center gap-1.5 text-[11px]">
      <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} />
      <span className="text-neutral-500">recalib</span>
      <span className={s.text}>{s.label}</span>
    </span>
  );
}

/** Full per-job breakdown for the sport detail page. */
export function RecalibStatus({ recalib }: { recalib?: RecalibStatusType }) {
  if (!recalib || recalib.jobs.length === 0) {
    return (
      <section>
        <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
          Daily recalibration
        </h2>
        <div className="text-neutral-500 text-sm rounded-lg border border-neutral-800 p-4">
          No recalibration units found for this sport.
        </div>
      </section>
    );
  }
  const s = STATUS_STYLE[recalib.status];
  return (
    <section>
      <div className="flex items-baseline gap-2 mb-3">
        <h2 className="text-sm uppercase tracking-wider text-neutral-400">
          Daily recalibration
        </h2>
        <span className="inline-flex items-center gap-1.5">
          <span className={`h-2 w-2 rounded-full ${s.dot}`} />
          <span className={`text-xs ${s.text}`}>{s.label}</span>
        </span>
      </div>
      <div className="rounded-lg border border-neutral-800 overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-neutral-900/80 text-xs uppercase text-neutral-500">
            <tr>
              <th className="px-3 py-2 text-left font-medium">job</th>
              <th className="px-3 py-2 text-left font-medium">unit</th>
              <th className="px-3 py-2 text-right font-medium">last run</th>
              <th className="px-3 py-2 text-right font-medium">result</th>
            </tr>
          </thead>
          <tbody>
            {recalib.jobs.map((j) => {
              const ok = j.result === "success" || j.result === null;
              const stale = j.age_h != null && j.age_h > 28;
              return (
                <tr key={j.unit} className="border-t border-neutral-900/60">
                  <td className="px-3 py-2 font-medium">{j.job}</td>
                  <td className="px-3 py-2 text-neutral-500 text-xs">
                    {j.unit}
                  </td>
                  <td
                    className={`px-3 py-2 text-right ${
                      stale ? "text-amber-400" : "text-neutral-300"
                    }`}
                  >
                    {fmtAge(j.age_h)}
                  </td>
                  <td
                    className={`px-3 py-2 text-right ${
                      ok ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {j.result ?? "—"} {ok ? "" : "❌"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-2 text-[11px] text-neutral-500">
        settle = refit iso + α/γ on freshly-settled rows · refresh = rebuild
        features + retrain fundamental. From systemd timer + service state.
      </div>
    </section>
  );
}
