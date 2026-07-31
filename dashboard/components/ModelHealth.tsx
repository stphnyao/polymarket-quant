import type { Sport, DriftResult } from "@/lib/snapshot";
import { modelSummary } from "@/lib/snapshot";

function ageStr(h: number | null) {
  if (h == null) return "—";
  return h < 48 ? `${h.toFixed(1)}h` : `${(h / 24).toFixed(1)}d`;
}

function fmtAlpha(v: number | null) {
  if (v == null) return "—";
  return v >= 0 ? `+${v.toFixed(3)}` : v.toFixed(3);
}

export function ModelHealth({
  sports,
  drift,
}: {
  sports: Sport[];
  drift: Record<string, DriftResult>;
}) {
  return (
    <section>
      <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
        Model health
      </h2>
      <div className="rounded-lg border border-neutral-800 overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-neutral-900/80 text-xs uppercase text-neutral-500">
            <tr>
              <th className="px-3 py-2 text-left font-medium">sport</th>
              <th className="px-3 py-2 text-right font-medium">α</th>
              <th className="px-3 py-2 text-right font-medium">γ</th>
              <th className="px-3 py-2 text-right font-medium">artifact age</th>
              <th className="px-3 py-2 text-right font-medium">budget</th>
              <th className="px-3 py-2 text-right font-medium">drift</th>
            </tr>
          </thead>
          <tbody>
            {sports.map((s) => {
              const m = modelSummary(s.model);
              const d = drift[s.id];
              const driftTriggered = d?.drift_detected === true;
              return (
                <tr
                  key={s.id}
                  className="border-t border-neutral-900/60"
                >
                  <td className="px-3 py-2">
                    <span className="font-medium">{s.name}</span>
                    {m.detail && (
                      <div className="text-[11px] text-neutral-500">
                        {m.detail}
                      </div>
                    )}
                  </td>
                  <td className="px-3 py-2 text-right">{fmtAlpha(m.alpha)}</td>
                  <td className="px-3 py-2 text-right">{fmtAlpha(m.gamma)}</td>
                  <td
                    className={`px-3 py-2 text-right ${
                      m.stale ? "text-rose-400" : "text-emerald-400"
                    }`}
                  >
                    {ageStr(m.age_h)} {m.stale && "❌"}
                  </td>
                  <td className="px-3 py-2 text-right text-neutral-500">
                    ≤ {ageStr(m.max_age_h)}
                  </td>
                  <td className="px-3 py-2 text-right">
                    {!d || d.error ? (
                      <span className="text-neutral-500">—</span>
                    ) : d.n_settled != null && d.n_settled < 10 ? (
                      <span className="text-neutral-500">
                        n={d.n_settled}
                      </span>
                    ) : driftTriggered ? (
                      <span className="text-amber-300">
                        ⚠ {d.direction?.includes("UNDER") ? "UNDER" : "OVER"}{" "}
                        @ {d.trigger_index}
                      </span>
                    ) : (
                      <span className="text-emerald-400">
                        clean (PH={d.max_stat?.toFixed(2) ?? "—"})
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-2 text-[11px] text-neutral-500">
        artifact-age budget: MLB/Tennis/WNBA 36h · NBA 9d · LoL 90d
      </div>
    </section>
  );
}
