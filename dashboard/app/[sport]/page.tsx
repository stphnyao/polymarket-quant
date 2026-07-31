import { notFound } from "next/navigation";
import { loadSnapshot } from "@/lib/snapshot";
import { SportCard } from "@/components/SportCard";
import { VariantSelector } from "@/components/VariantSelector";
import { RecentBets } from "@/components/RecentBets";
import { MlbRecentBets } from "@/components/MlbRecentBets";
import { VariantComparison } from "@/components/VariantComparison";
import { VariantProvider } from "@/components/VariantContext";
import { ModelHealth } from "@/components/ModelHealth";
import { EquityCurves } from "@/components/EquityCurves";
import { AlphaGammaChart } from "@/components/AlphaGammaChart";
import { RecalibStatus } from "@/components/RecalibStatus";
import { TriggerButton } from "@/components/TriggerButton";
import { DataTimeline } from "@/components/DataTimeline";
import { ThresholdSweep } from "@/components/ThresholdSweep";
import { EdgeBandMonitor } from "@/components/EdgeBandMonitor";
import { CalibrationCard } from "@/components/CalibrationCard";
import { CohortBreakdowns } from "@/components/CohortBreakdowns";
import { CounterfactualReplay } from "@/components/CounterfactualReplay";
import { ProdVariantBadge } from "@/components/ProdVariantBadge";
import { SettleHealthCard } from "@/components/SettleHealthCard";
import { Tabs, type Tab } from "@/components/Tabs";
import { SPORT_IDS, findSport } from "@/lib/sports";

export const dynamic = "force-dynamic";
export const revalidate = 0;

export async function generateStaticParams() {
  return SPORT_IDS.map((sport) => ({ sport }));
}

function fmtAge(iso: string) {
  const diffMs = Date.now() - new Date(iso).getTime();
  const m = Math.floor(diffMs / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m}m ago`;
  return `${Math.floor(m / 60)}h ${m % 60}m ago`;
}

type TabId = "health" | "performance" | "cohorts" | "bets" | "variants";
const DEFAULT_TAB: TabId = "health";

export default async function SportPage({
  params,
  searchParams,
}: {
  params: { sport: string };
  searchParams?: { tab?: string };
}) {
  const meta = findSport(params.sport);
  if (!meta) notFound();

  const snap = await loadSnapshot();

  if ("error" in snap) {
    return (
      <main className="p-6 max-w-3xl">
        <h1 className="text-2xl mb-4">{meta.name}</h1>
        <div className="rounded-lg border border-rose-700/50 bg-rose-950/30 p-4">
          <div className="text-rose-300 font-medium mb-1">
            snapshot unavailable
          </div>
          <code className="text-xs text-rose-400/80">{snap.error}</code>
        </div>
      </main>
    );
  }

  const sport = snap.sports.find((s) => s.id === meta.id);
  const sportBets =
    sport?.recent_bets && sport.recent_bets.length > 0
      ? sport.recent_bets
      : snap.recent_bets.filter((b) => b.sport === meta.id);
  const sportDrift = snap.drift[meta.id]
    ? { [meta.id]: snap.drift[meta.id] }
    : {};

  const vb = sport?.variants_breakdown;
  const isMulti = !!vb && vb.available.length > 1;

  // Tab definitions — Variants only shown for multi-variant sports
  const allTabs: Tab[] = [
    { id: "health",      label: "Health" },
    { id: "performance", label: "Performance" },
    { id: "cohorts",     label: "Cohorts" },
    {
      id: "bets",
      label: "Bets",
      badge: sport ? sport.n_bets : null,
    },
    ...(isMulti
      ? ([
          {
            id: "variants",
            label: "Variants",
            badge: vb!.available.length,
          },
        ] as Tab[])
      : []),
  ];
  const activeTab: TabId = (
    allTabs.find((t) => t.id === searchParams?.tab)?.id ?? DEFAULT_TAB
  ) as TabId;

  const ageMs = Date.now() - new Date(snap.generated_at).getTime();
  const snapStale = ageMs > 30 * 60 * 1000;

  return (
    <main className="p-4 md:p-8 max-w-[1400px] mx-auto">
      {/* Sticky header — visible across every tab while scrolling */}
      <header
        className="sticky top-0 z-20 -mx-4 md:-mx-8 px-4 md:px-8 py-3
                     bg-neutral-950/85 backdrop-blur border-b border-neutral-900
                     flex flex-wrap items-baseline justify-between gap-3"
      >
        <div>
          <div className="flex items-center gap-2">
            <h1 className={`text-2xl font-semibold ${meta.accent}`}>
              {meta.name}
            </h1>
            {sport && <ProdVariantBadge sport={sport} />}
          </div>
          <p className="text-xs text-neutral-500 mt-0.5">
            {sport
              ? `${sport.n_bets} bet · ${sport.n_settled} settled${
                  (sport.n_pending ?? 0) > 0
                    ? ` · ${sport.n_pending} pending`
                    : ""
                } · window: ${snap.window}`
              : "no data yet"}
          </p>
        </div>
        <div className="flex items-center gap-3">
          <TriggerButton sport={meta.id} />
          <div
            className={`text-xs text-right ${
              snapStale ? "text-amber-400" : "text-neutral-500"
            }`}
          >
            snapshot: {fmtAge(snap.generated_at)}
            {snapStale && <span className="ml-1">⚠</span>}
            <div className="text-[10px] text-neutral-600">
              {snap.generated_at.replace("T", " ").slice(0, 16)}Z
            </div>
          </div>
        </div>
      </header>

      {sport ? (
        <>
          {/* VariantSelector lives ABOVE the tabs — it's the context
              selector that affects every tab, not a tab itself. */}
          {vb && (
            <div className="mt-6">
              <VariantSelector
                sportId={meta.id}
                breakdown={vb}
                defaults={{
                  n_total: sport.n_total,
                  n_bets: sport.n_bets,
                  n_settled: sport.n_settled,
                  rolling_30: sport.rolling_30,
                  cumulative: sport.cumulative,
                  data_partition: sport.data_partition,
                }}
              />
            </div>
          )}

          <Tabs
            basePath={`/${meta.id}`}
            tabs={allTabs}
            activeTab={activeTab}
          />

          {/* Tab content. Each panel uses its own internal layout —
              2-col grid for paired cards, full-width for charts/tables. */}
          {(() => {
            const body = (() => {
              switch (activeTab) {
                case "health":
                  return (
                    <div className="space-y-4 pt-6">
                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
                        <SportCard sport={sport} drift={snap.drift[meta.id]} />
                        <ModelHealth sports={[sport]} drift={sportDrift} />
                      </div>
                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
                        <SettleHealthCard health={sport.settle_health} />
                        <RecalibStatus recalib={sport.recalibration} />
                      </div>
                      <DataTimeline partition={sport.data_partition} />
                    </div>
                  );
                case "performance":
                  return (
                    <div className="space-y-4 pt-6">
                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
                        <ThresholdSweep holdout={sport.holdout} />
                        <EdgeBandMonitor monitor={sport.edge_band_monitor} />
                      </div>
                      <CalibrationCard calibration={sport.calibration} />
                      <AlphaGammaChart trace={sport.alpha_gamma_trace} />
                      <EquityCurves sports={[sport]} />
                    </div>
                  );
                case "cohorts":
                  return (
                    <div className="space-y-4 pt-6">
                      <CohortBreakdowns
                        cohorts={sport.cohorts}
                        baselineHitRate={sport.rolling_30?.hit_rate ?? null}
                        baselinePnlPerDollar={
                          sport.cumulative?.pnl_per_dollar ?? null
                        }
                      />
                      <CounterfactualReplay
                        rows={sport.settled_replay_rows}
                      />
                    </div>
                  );
                case "bets":
                  return (
                    <div className="space-y-4 pt-6">
                      {isMulti ? (
                        <MlbRecentBets
                          bets={sportBets}
                          defaultVariant={vb!.default_variant}
                        />
                      ) : (
                        <RecentBets bets={sportBets} />
                      )}
                    </div>
                  );
                case "variants":
                  return (
                    <div className="space-y-4 pt-6">
                      {isMulti && <VariantComparison breakdown={vb!} />}
                    </div>
                  );
              }
            })();
            return vb ? (
              <VariantProvider defaultVariant={vb.default_variant}>
                {body}
              </VariantProvider>
            ) : (
              body
            );
          })()}
        </>
      ) : (
        <div className="mt-6 rounded-lg border border-neutral-800 bg-neutral-900/50 p-6 text-sm text-neutral-400">
          No data for {meta.name} in the current snapshot.
        </div>
      )}

      <footer className="mt-12 text-[11px] text-neutral-600 pt-4 border-t border-neutral-900">
        Source: /opt/paper-{meta.id}/data/paper_trades.csv · drift δ=
        {snap.drift_params.delta} · λ={snap.drift_params.lambda}
      </footer>
    </main>
  );
}
