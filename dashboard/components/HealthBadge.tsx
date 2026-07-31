import type { HealthVerdict } from "@/lib/health";

export function HealthBadge({
  verdict,
  showReason = false,
}: {
  verdict: HealthVerdict;
  showReason?: boolean;
}) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className={`h-2 w-2 rounded-full ${verdict.dotClass}`} />
      <span className={`text-xs ${verdict.textClass}`}>{verdict.label}</span>
      {showReason && (
        <span className="text-[11px] text-neutral-500">· {verdict.reason}</span>
      )}
    </span>
  );
}
