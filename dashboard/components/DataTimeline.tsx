import type { DataPartition, DataSegment } from "@/lib/snapshot";

// Horizontal Gantt of the data partition: train → calibration → walk-forward.
// Each bar is positioned proportionally on a shared time axis so the relative
// spans (big train pool, recent thin walk-forward) are visible at a glance.

const SEG_STYLE = [
  { bar: "bg-blue-500/70", text: "text-blue-300" },     // train
  { bar: "bg-amber-500/70", text: "text-amber-300" },   // calibration
  { bar: "bg-emerald-500/70", text: "text-emerald-300" }, // walk-forward
  { bar: "bg-purple-500/70", text: "text-purple-300" }, // extra
];

function parse(d: string | null): number | null {
  if (!d) return null;
  const t = Date.parse(d);
  return Number.isNaN(t) ? null : t;
}

function fmtDate(d: string | null): string {
  if (!d) return "—";
  return d.slice(0, 10);
}

export function DataTimeline({
  partition,
}: {
  partition?: DataPartition | null;
}) {
  if (!partition || partition.segments.length === 0) {
    return (
      <section>
        <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
          Data partition
        </h2>
        <div className="text-neutral-500 text-sm rounded-lg border border-neutral-800 p-4">
          No partition metadata for this sport — its artifact doesn&apos;t
          record the train / calibration / walk-forward spans.
        </div>
      </section>
    );
  }

  const segs = partition.segments;
  // global time axis
  const starts = segs.map((s) => parse(s.start)).filter((t): t is number => t != null);
  const ends = segs.map((s) => parse(s.end)).filter((t): t is number => t != null);
  const t0 = Math.min(...starts, ...ends);
  const t1 = Math.max(...starts, ...ends);
  const span = t1 - t0 || 1;

  const pos = (d: string | null, fallback: number) => {
    const t = parse(d);
    return t == null ? fallback : ((t - t0) / span) * 100;
  };

  return (
    <section>
      <h2 className="text-sm uppercase tracking-wider text-neutral-400 mb-3">
        Data partition
      </h2>
      <div className="rounded-lg border border-neutral-800 bg-neutral-900/50 p-4 space-y-3">
        {segs.map((seg, i) => {
          const style = SEG_STYLE[i] ?? SEG_STYLE[SEG_STYLE.length - 1];
          const left = pos(seg.start, 0);
          const right = pos(seg.end, 100);
          const width = Math.max(right - left, 2);
          return (
            <div key={seg.label}>
              <div className="flex items-baseline justify-between text-xs mb-1">
                <span className={style.text}>{seg.label}</span>
                <span className="tabular-nums text-neutral-500">
                  {seg.n != null ? `${seg.n.toLocaleString()} rows` : ""}
                </span>
              </div>
              {/* track */}
              <div className="relative h-5 rounded bg-neutral-950/60">
                <div
                  className={`absolute h-5 rounded ${style.bar}`}
                  style={{ left: `${left}%`, width: `${width}%` }}
                  title={`${fmtDate(seg.start)} → ${fmtDate(seg.end)}`}
                />
              </div>
              <div className="flex justify-between text-[10px] text-neutral-600 mt-0.5">
                <span>
                  {seg.approx_start ? "~" : ""}
                  {fmtDate(seg.start)}
                </span>
                <span>{fmtDate(seg.end)}</span>
              </div>
            </div>
          );
        })}
      </div>
      <div className="mt-2 text-[11px] text-neutral-500">
        Spans from the deployed artifact&apos;s metadata. ~ = documented
        data-era start (artifacts record the train cutoff, not the start).
      </div>
    </section>
  );
}
