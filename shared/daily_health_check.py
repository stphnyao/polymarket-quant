#!/usr/bin/env python3
"""Daily cross-sport health check — runs the regime monitor on all
configured sports + posts a single Discord summary if ANY sport
shows a regime warning.

Designed to be called by each sport's daily refresh.sh after the
artifact retrain step. Posts to MLB_LIVE_DISCORD_WEBHOOK by default
(operator already monitors that channel); override with
HEALTH_ALERT_WEBHOOK if desired.

Exit code 0 = all healthy or only soft warnings.
Exit code 1 = at least one HARD failure (artifact pathology).

Usage:
    python3 shared/daily_health_check.py
    python3 shared/daily_health_check.py --sport tennis-atp
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regime_monitor import check_regime, check_all, SPORTS


WEBHOOK = (os.environ.get("HEALTH_ALERT_WEBHOOK")
                  or os.environ.get("MLB_LIVE_DISCORD_WEBHOOK", ""))


def post_discord(title: str, description: str, color: int) -> None:
    if not WEBHOOK:
        return
    try:
        import requests
        body = {"embeds": [{"title": title[:256],
                                       "description": description[:4000],
                                       "color": color}]}
        r = requests.post(WEBHOOK, json=body, timeout=10)
        if not r.ok:
            print(f"  discord post {r.status_code}: {r.text[:120]}",
                      file=sys.stderr)
    except Exception as exc:
        print(f"  discord post failed: {exc}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sport", choices=list(SPORTS),
                            help="check only one sport")
    ap.add_argument("--silent", action="store_true",
                            help="skip Discord post (still prints + returns code)")
    args = ap.parse_args()

    if args.sport:
        results = {args.sport: check_regime(args.sport)}
    else:
        results = check_all()

    print("=" * 70)
    print("daily health check")
    print("=" * 70)
    warnings = []
    hard_failures = []
    for k, r in results.items():
        badge = "✓ OK" if r["ok"] else "⚠ WARN"
        print(f"\n{badge}  {k}")
        print(f"  summary: {r['summary']}")
        if not r["ok"]:
            # Distinguish hard (artifact pathology) from soft (recent
            # PnL or ECE warnings). Hard = production model is broken.
            art_probes = r["probes"].get("artifact_health", {})
            art_bad = [lbl for lbl, p in art_probes.items() if not p.get("ok")]
            if art_bad:
                hard_failures.append((k, r["summary"]))
            else:
                warnings.append((k, r["summary"]))
        # Print probe details
        for probe_name, probe in r.get("probes", {}).items():
            if isinstance(probe, dict) and "ok" not in probe:
                for sub_label, sub in probe.items():
                    b = "  ✓" if sub.get("ok") else "  ⚠"
                    print(f"  {b} {probe_name}/{sub_label}: {sub.get('reason')}")
            elif isinstance(probe, dict):
                b = "  ✓" if probe.get("ok") else "  ⚠"
                print(f"  {b} {probe_name}: {probe.get('reason')}")

    if not args.silent:
        if hard_failures:
            desc = "\n".join(f"**{k}** — {r}" for k, r in hard_failures)
            post_discord(
                title=f"🚨 HARD failure: {len(hard_failures)} sport(s) "
                          f"with broken production artifact(s)",
                description=desc + "\n\nAuto-trade should be paused for "
                                "these sports until artifact is fixed.",
                color=0xe74c3c)
        elif warnings:
            desc = "\n".join(f"**{k}** — {r}" for k, r in warnings)
            post_discord(
                title=f"⚠ {len(warnings)} sport(s) with regime warning(s)",
                description=desc + "\n\nProduction artifacts are healthy "
                                "but recent live behavior diverges from "
                                "training. Investigate before next pretip.",
                color=0xf1c40f)
        else:
            # Optional success post; can be silenced via SILENCE_HEALTHY=1
            if os.environ.get("SILENCE_HEALTHY", "0") != "1":
                post_discord(
                    title="🟢 daily health check: all green",
                    description=f"all {len(results)} sport(s) passed "
                                       "regime monitor",
                    color=0x2ecc71)
    return 1 if hard_failures else 0


if __name__ == "__main__":
    sys.exit(main())
