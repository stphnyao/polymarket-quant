import type { EquityPoint } from "@/lib/snapshot";

// Tiny inline equity sparkline — pure SVG, no chart lib, no client JS.
// Renders the cumulative-PnL curve; green if it ends positive, rose if not.
export function Sparkline({
  points,
  width = 160,
  height = 32,
}: {
  points: EquityPoint[];
  width?: number;
  height?: number;
}) {
  if (!points || points.length < 2) {
    return (
      <div
        className="text-[10px] text-neutral-600 flex items-center"
        style={{ width, height }}
      >
        no settled bets yet
      </div>
    );
  }

  const ys = points.map((p) => p.pnl);
  const min = Math.min(...ys, 0);
  const max = Math.max(...ys, 0);
  const span = max - min || 1;
  const stepX = width / (points.length - 1);

  const coords = points.map((p, i) => {
    const x = i * stepX;
    const y = height - ((p.pnl - min) / span) * height;
    return [x, y] as const;
  });
  const path = coords
    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
    .join(" ");

  const final = ys[ys.length - 1];
  const stroke = final >= 0 ? "#34d399" : "#fb7185";
  // zero line
  const zeroY = height - ((0 - min) / span) * height;

  return (
    <svg width={width} height={height} className="overflow-visible">
      <line
        x1={0}
        x2={width}
        y1={zeroY}
        y2={zeroY}
        stroke="#404040"
        strokeWidth={1}
        strokeDasharray="2 2"
      />
      <path d={path} fill="none" stroke={stroke} strokeWidth={1.5} />
      <circle
        cx={coords[coords.length - 1][0]}
        cy={coords[coords.length - 1][1]}
        r={2}
        fill={stroke}
      />
    </svg>
  );
}
