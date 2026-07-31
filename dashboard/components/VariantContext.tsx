"use client";

// Shared client-side state for the MLB variant filter. The page hoists this
// provider around every component that needs to react to the selected variant
// (VariantSelector writes; MlbRecentBets reads-and-filters). Server components
// in between are unaffected and re-render once when the dropdown changes
// only via the client subtree, not via a network round-trip.
import { createContext, useContext, useState } from "react";

type VariantCtx = {
  selected: string;
  setSelected: (v: string) => void;
};

const Ctx = createContext<VariantCtx | null>(null);

export function VariantProvider({
  defaultVariant,
  children,
}: {
  defaultVariant: string;
  children: React.ReactNode;
}) {
  const [selected, setSelected] = useState(defaultVariant);
  return (
    <Ctx.Provider value={{ selected, setSelected }}>{children}</Ctx.Provider>
  );
}

// Returns null when no provider is mounted — consumers should fall back to
// their own local state in that case (e.g. non-MLB pages don't mount the
// provider but the VariantSelector still works as a standalone widget).
export function useVariant() {
  return useContext(Ctx);
}
