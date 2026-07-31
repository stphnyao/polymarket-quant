"use client";

import type { RecentBet } from "@/lib/snapshot";
import { useVariant } from "@/components/VariantContext";
import { RecentBets } from "@/components/RecentBets";

// Client wrapper for the MLB recent-bets table: reads the selected variant
// from VariantContext (written by VariantSelector) and filters the row list
// to that variant before delegating to the dumb display component. Rows
// without a variant field (rare legacy) are kept under the prod default so
// the table never empties out on an unexpected schema.
export function MlbRecentBets({
  bets,
  defaultVariant,
}: {
  bets: RecentBet[];
  defaultVariant: string;
}) {
  const ctx = useVariant();
  const selected = ctx?.selected ?? defaultVariant;
  const filtered = bets.filter((b) => {
    if (!b.variant) return selected === defaultVariant;
    return b.variant === selected;
  });
  return <RecentBets bets={filtered} />;
}
