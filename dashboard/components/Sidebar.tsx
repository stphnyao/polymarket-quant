"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { SPORTS } from "@/lib/sports";

// dotClass per sport id (e.g. "bg-emerald-400"), computed server-side in
// the layout from the snapshot. "" / undefined → no dot (e.g. Overview).
export type HealthDots = Record<string, string>;

export function Sidebar({ healthDots }: { healthDots?: HealthDots }) {
  const pathname = usePathname() ?? "/";

  const items: { href: string; label: string; accent?: string; id?: string }[] = [
    { href: "/", label: "Overview" },
    ...SPORTS.map((s) => ({
      href: `/${s.id}`,
      label: s.name,
      accent: s.accent,
      id: s.id,
    })),
  ];

  return (
    <aside className="w-56 shrink-0 border-r border-neutral-900 bg-neutral-950/60 min-h-screen p-4 sticky top-0">
      <div className="mb-6">
        <div className="text-sm font-semibold tracking-wide">paper-dashboard</div>
        <div className="text-[10px] text-neutral-500 mt-0.5">
          cross-sport monitor
        </div>
      </div>
      <nav className="space-y-0.5">
        {items.map((item) => {
          const active =
            item.href === "/"
              ? pathname === "/"
              : pathname === item.href || pathname.startsWith(`${item.href}/`);
          const dot = item.id ? healthDots?.[item.id] : undefined;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={[
                "flex items-center justify-between rounded-md px-3 py-1.5 text-sm transition-colors",
                active
                  ? "bg-neutral-800/80 text-neutral-50"
                  : "text-neutral-400 hover:bg-neutral-900/60 hover:text-neutral-100",
              ].join(" ")}
            >
              <span className={active ? "" : item.accent ?? ""}>
                {item.label}
              </span>
              {dot && <span className={`h-2 w-2 rounded-full ${dot}`} />}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
