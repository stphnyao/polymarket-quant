import type { Sport } from "@/lib/snapshot";

/**
 * Compact "PROD · <variant>" pill. Reads the deployed variant from the
 * sport's variants_breakdown (default_variant). Falls back to "—" if the
 * snapshot predates variants_breakdown or the field is empty.
 */
export function ProdVariantBadge({
  sport,
  size = "sm",
}: {
  sport: Sport;
  size?: "sm" | "xs";
}) {
  const variant = sport.variants_breakdown?.default_variant ?? null;
  const text = variant ?? "—";
  const isXs = size === "xs";
  return (
    <span
      title={
        variant
          ? `Production variant for ${sport.name}: ${variant}`
          : `No production variant declared for ${sport.name}`
      }
      className={`inline-flex items-center gap-1 rounded border border-emerald-800/60 bg-emerald-950/30 text-emerald-300 font-mono uppercase tracking-wider ${
        isXs ? "px-1 py-0 text-[9px]" : "px-1.5 py-0.5 text-[10px]"
      }`}
    >
      <span
        className={`rounded-full bg-emerald-400 ${
          isXs ? "h-1 w-1" : "h-1.5 w-1.5"
        }`}
        aria-hidden="true"
      />
      <span>prod</span>
      <span className="text-emerald-200/90 font-semibold">{text}</span>
    </span>
  );
}
