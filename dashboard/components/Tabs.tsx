import Link from "next/link";

export type Tab = {
  id: string;
  label: string;
  /** Optional count badge (e.g. "3" or "0/4") shown next to the label. */
  badge?: string | number | null;
};

/**
 * Sticky tab navigation rendered as Next.js Links.
 *
 * Tab state lives in the URL (`?tab=...`) so deep links + the browser
 * back button work without any client-side state. Each tab is a Link
 * with `scroll={false}` so switching tabs doesn't jump-scroll on long
 * pages.
 *
 * Place this directly below the page's sticky header. The component
 * sticks itself ~56px down (matching our header height) so both stay
 * pinned without overlapping.
 */
export function Tabs({
  basePath,
  tabs,
  activeTab,
  extraQuery,
}: {
  basePath: string;             // e.g. "/mlb"
  tabs: Tab[];
  activeTab: string;
  /** Preserved across tab switches (e.g. variant=D2). */
  extraQuery?: Record<string, string | undefined>;
}) {
  const buildHref = (tabId: string) => {
    const params = new URLSearchParams();
    params.set("tab", tabId);
    for (const [k, v] of Object.entries(extraQuery ?? {})) {
      if (v) params.set(k, v);
    }
    return `${basePath}?${params.toString()}`;
  };

  return (
    <nav
      className="sticky top-[60px] z-10 -mx-4 md:-mx-8 px-4 md:px-8
                  bg-neutral-950/85 backdrop-blur border-b border-neutral-800"
    >
      <div className="flex gap-0 overflow-x-auto -mb-px">
        {tabs.map((t) => {
          const isActive = t.id === activeTab;
          return (
            <Link
              key={t.id}
              href={buildHref(t.id)}
              scroll={false}
              prefetch={false}
              className={`
                relative px-4 py-3 text-sm whitespace-nowrap transition-colors
                ${
                  isActive
                    ? "text-neutral-100 font-medium"
                    : "text-neutral-500 hover:text-neutral-300"
                }
              `}
            >
              {t.label}
              {t.badge != null && t.badge !== "" && (
                <span
                  className={`ml-2 text-[10px] tabular-nums px-1.5 py-0.5 rounded ${
                    isActive
                      ? "bg-neutral-700 text-neutral-200"
                      : "bg-neutral-800/80 text-neutral-500"
                  }`}
                >
                  {t.badge}
                </span>
              )}
              {isActive && (
                <span
                  aria-hidden="true"
                  className="absolute left-0 right-0 bottom-0 h-[2px] bg-neutral-100"
                />
              )}
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
