"use client";

import { useRef, useState } from "react";

type State = "idle" | "armed" | "firing" | "triggered" | "error";

const STYLE: Record<State, string> = {
  idle: "border-neutral-700 text-neutral-300 hover:border-neutral-500 hover:text-neutral-100",
  armed: "border-amber-500 text-amber-300 bg-amber-950/30",
  firing: "border-neutral-700 text-neutral-500 cursor-wait",
  triggered: "border-emerald-600/50 text-emerald-300 bg-emerald-950/20",
  error: "border-rose-600/50 text-rose-300 bg-rose-950/20",
};

// Click-to-confirm: 1st click arms (3s window), 2nd click fires the pretip
// pipeline — which posts to Discord, hence the guard.
export function TriggerButton({
  sport,
  label,
}: {
  sport: string;
  label?: string;
}) {
  const [state, setState] = useState<State>("idle");
  const [msg, setMsg] = useState("");
  const armTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const baseLabel =
    label ?? (sport === "all" ? "Run all predictions" : "Run predictions");

  function disarm() {
    if (armTimer.current) {
      clearTimeout(armTimer.current);
      armTimer.current = null;
    }
  }

  async function onClick() {
    if (state === "firing") return;

    if (state === "armed") {
      disarm();
      setState("firing");
      try {
        const res = await fetch("/api/trigger", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ sport }),
        });
        const data = await res.json();
        if (data.ok) {
          const t = new Date().toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          });
          const n = data.triggered?.length ?? 0;
          setMsg(`triggered ${n} unit${n === 1 ? "" : "s"} · ${t}`);
          setState("triggered");
        } else {
          setMsg(data.error ?? `${data.failed?.length ?? "?"} unit(s) failed`);
          setState("error");
        }
      } catch (e: unknown) {
        setMsg(e instanceof Error ? e.message : "request failed");
        setState("error");
      }
      return;
    }

    // idle / triggered / error → arm
    setState("armed");
    disarm();
    armTimer.current = setTimeout(() => setState("idle"), 3000);
  }

  const TEXT: Record<State, string> = {
    idle: `▶ ${baseLabel}`,
    armed: "⚠ Confirm? — posts to Discord",
    firing: "… triggering",
    triggered: `✓ ${msg}`,
    error: `✗ ${msg}`,
  };

  return (
    <button
      type="button"
      onClick={onClick}
      disabled={state === "firing"}
      className={`text-xs rounded-md border px-3 py-1.5 transition-colors whitespace-nowrap ${STYLE[state]}`}
      title={
        sport === "all"
          ? "Fires every sport's pretip pipeline"
          : `Fires the ${sport} pretip pipeline`
      }
    >
      {TEXT[state]}
    </button>
  );
}
