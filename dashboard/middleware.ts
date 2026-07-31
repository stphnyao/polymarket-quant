import { NextRequest, NextResponse } from "next/server";

// Basic-auth gate for the public-port dashboard. Set DASHBOARD_USER
// and DASHBOARD_PASS in the systemd unit's EnvironmentFile.
// No creds set ⇒ deny by default (fail closed).
export function middleware(req: NextRequest) {
  const user = process.env.DASHBOARD_USER;
  const pass = process.env.DASHBOARD_PASS;

  if (!user || !pass) {
    return new NextResponse(
      "Dashboard auth not configured. Set DASHBOARD_USER + DASHBOARD_PASS.",
      { status: 503 },
    );
  }

  const auth = req.headers.get("authorization") ?? "";
  if (!auth.startsWith("Basic ")) {
    return new NextResponse("Authentication required", {
      status: 401,
      headers: { "WWW-Authenticate": 'Basic realm="paper-dashboard"' },
    });
  }
  const decoded = atob(auth.slice("Basic ".length));
  const [givenUser, ...rest] = decoded.split(":");
  const givenPass = rest.join(":");
  if (givenUser !== user || givenPass !== pass) {
    return new NextResponse("Invalid credentials", {
      status: 401,
      headers: { "WWW-Authenticate": 'Basic realm="paper-dashboard"' },
    });
  }
  return NextResponse.next();
}

export const config = {
  // Match every path except Next.js's internal assets.
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
