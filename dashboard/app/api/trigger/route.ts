import { NextRequest, NextResponse } from "next/server";
import { execFile } from "node:child_process";
import { promisify } from "node:util";

const execFileP = promisify(execFile);

export const dynamic = "force-dynamic";

// sport id → systemd pretip unit. atp/wta share the tennis unit — one
// predict_today run handles both tours. "all" fans out to every unit.
const UNITS: Record<string, string> = {
  mlb: "paper-mlb-pretip.service",
  nba: "paper-rapm-overnight.service",
  wnba: "paper-wnba-pretip.service",
  atp: "paper-tennis-pretip.service",
  wta: "paper-tennis-pretip.service",
  lol: "paper-lol-pretip.service",
};

export async function POST(req: NextRequest) {
  let body: { sport?: string };
  try {
    body = await req.json();
  } catch {
    return NextResponse.json(
      { ok: false, error: "bad request body" },
      { status: 400 },
    );
  }

  const sport = body.sport;
  if (typeof sport !== "string") {
    return NextResponse.json(
      { ok: false, error: "missing sport" },
      { status: 400 },
    );
  }

  // Resolve to a fixed allowlist of unit names — no user input is ever
  // interpolated into the command.
  let units: string[];
  if (sport === "all") {
    units = [...new Set(Object.values(UNITS))];
  } else if (UNITS[sport]) {
    units = [UNITS[sport]];
  } else {
    return NextResponse.json(
      { ok: false, error: `unknown sport: ${sport}` },
      { status: 400 },
    );
  }

  const triggered: string[] = [];
  const failed: { unit: string; error: string }[] = [];
  for (const unit of units) {
    try {
      // --no-block: return immediately; the pretip pipeline runs async and
      // posts to Discord on its own. The HTTP request must not block on it.
      await execFileP("systemctl", ["start", "--no-block", unit], {
        timeout: 10_000,
      });
      triggered.push(unit);
    } catch (e: unknown) {
      failed.push({
        unit,
        error: e instanceof Error ? e.message : "exec failed",
      });
    }
  }

  const ok = failed.length === 0;
  return NextResponse.json(
    { ok, triggered, failed, at: new Date().toISOString() },
    { status: ok ? 200 : 207 },
  );
}
