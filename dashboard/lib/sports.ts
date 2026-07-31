// Canonical sport list. Order here = sidebar order.
export type SportMeta = {
  id: string;
  name: string;
  // Tailwind text-color class for sidebar accent + sport-specific UI hints.
  accent: string;
};

export const SPORTS: SportMeta[] = [
  { id: "mlb",  name: "MLB",  accent: "text-blue-300"   },
  { id: "nba",  name: "NBA",  accent: "text-orange-300" },
  { id: "wnba", name: "WNBA", accent: "text-pink-300"   },
  { id: "atp",  name: "ATP",  accent: "text-yellow-300" },
  { id: "wta",  name: "WTA",  accent: "text-amber-300"  },
  { id: "lol",  name: "LoL",  accent: "text-purple-300" },
  { id: "sc2",  name: "SC2",  accent: "text-cyan-300"   },
];

export const SPORT_IDS = SPORTS.map((s) => s.id);

export function findSport(id: string): SportMeta | null {
  return SPORTS.find((s) => s.id === id) ?? null;
}
