import "./globals.css";
import type { ReactNode } from "react";
import { Sidebar, type HealthDots } from "@/components/Sidebar";
import { loadSnapshot } from "@/lib/snapshot";
import { sportHealth } from "@/lib/health";

export const metadata = {
  title: "paper-dashboard",
  description: "Cross-sport paper-trade monitoring",
};

// Re-read the snapshot per request so sidebar health dots stay fresh.
export const dynamic = "force-dynamic";

async function computeHealthDots(): Promise<HealthDots> {
  const snap = await loadSnapshot();
  if ("error" in snap) return {};
  const dots: HealthDots = {};
  for (const sport of snap.sports) {
    dots[sport.id] = sportHealth(sport, snap.drift[sport.id]).dotClass;
  }
  return dots;
}

export default async function RootLayout({
  children,
}: {
  children: ReactNode;
}) {
  const healthDots = await computeHealthDots();
  return (
    <html lang="en">
      <body className="min-h-screen">
        <div className="flex">
          <Sidebar healthDots={healthDots} />
          <div className="flex-1 min-w-0">{children}</div>
        </div>
      </body>
    </html>
  );
}
