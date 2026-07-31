# polymarket-quant

Infrastructure and models from roughly six months of building automated trading
systems on [Polymarket](https://polymarket.com) — prediction markets on sports,
weather, and crypto price bins.

This is working code pulled off a live production host, not a tidied-up
demo. Some of it made money, most of it did not, and one part of it silently
did nothing at all for eleven weeks. The write-ups in [`docs/`](docs/) are as
interested in the failures as the successes, because the failures turned out to
be the more transferable lessons.

## What's here

| Directory | What it is | Language |
|---|---|---|
| [`weather/`](weather/) | Crypto price-bin and weather markets. Rust CLOB client with EIP-712 order signing, WebSocket book listener, several strategies. The most reusable code in the repo. | Rust + Python |
| [`tennis/`](tennis/) | ATP/WTA match model — Elo, serve stats, fatigue, isotonic calibration, walk-forward eval, live execution. | Python |
| [`mlb/`](mlb/) | Baseball first-inning and per-game models. The largest single codebase here. | Python |
| [`lol/`](lol/), [`cs2/`](cs2/), [`sc2/`](sc2/) | Esports models. LoL includes two-stage cross-fitting. | Python |
| [`wnba/`](wnba/), [`rapm/`](rapm/) | Basketball models and a RAPM implementation. | Python |
| [`wx/`](wx/) | Weather paper-trading harness. | Python |
| [`shared/`](shared/) | Cross-sport plumbing: CSV schema enforcement, calibration gates, outcome verification, resolution, health checks. | Python |
| [`dashboard/`](dashboard/) | Next.js P&L dashboard. | TypeScript |

## Measured execution latency

Order round-trip, measured in the Rust client — the timer starts immediately
before order construction and stops when the CLOB acknowledges. It covers
EIP-712 signing, the HTTP POST, and the response:

| Log | n | p50 | p90 | p99 | max |
|---|--:|--:|--:|--:|--:|
| `postres_sweep` | 80 | **22 ms** | 30 ms | 55 ms | 55 ms |
| `penny_log` | 208 | **22 ms** | 53 ms | 956 ms | 1490 ms |

For comparison, the design target in [`weather/docs/arb_bot_spec.md`](weather/docs/arb_bot_spec.md)
budgeted 40–100 ms for signing plus POST. Measured p50 comes in at roughly a
quarter of that. The p99 on `penny_log` is a different story — a 956 ms tail
against a 22 ms median means something intermittent (connection reestablishment
is the likely culprit) that was never chased down.

Two honest caveats. These samples are small, tens to low hundreds of orders.
And latency is not the binding constraint on any strategy here — a 22 ms
round-trip does not rescue a model with no edge, which is most of what
[`docs/03-clv-not-roi.md`](docs/03-clv-not-roi.md) is about.

## Model performance

The tennis model is the only one with a meaningful settled sample. Over 251
settled paper bets:

- **CLV +0.0269, t = 3.28** against a zero-edge null of −0.0048 — the model
  genuinely beats the closing line
- **ROI −8.7%** over the same bets, win rate 49.4% (124W–127L)
- Real-money execution was worse still: **−21.7%** across 13 settled orders

Positive CLV alongside negative ROI is the interesting result, and it is the
subject of [`docs/03-clv-not-roi.md`](docs/03-clv-not-roi.md). Short version:
beating the close is necessary but nowhere near sufficient, and on samples this
small ROI is mostly noise while CLV is not.

CLV also concentrates sharply by entry price — strongly positive in the 0.30–0.45
band, negative at both extremes. That effect was found by testing five bands on
the same 244 bets that suggested it, so it is reported here as a hypothesis
awaiting out-of-sample confirmation, not a finding. See
[`tennis/ENTRY_BAND.md`](tennis/ENTRY_BAND.md).

## Write-ups

1. [The `+00` that rejected 100% of signals for 81 days](docs/01-the-timestamp-bug.md) —
   a timestamp format that parses on Python 3.11 and raises on 3.10, and what
   it costs to have dev and prod on different minor versions.
2. [When your data source disappears](docs/02-when-your-data-source-disappears.md) —
   the upstream dataset was deleted from GitHub; the pipeline reported success
   for 44 consecutive days afterward.
3. [CLV, not ROI](docs/03-clv-not-roi.md) — why closing-line value is the metric
   that stabilises first, and how to avoid fooling yourself with in-sample bands.
4. [Execution latency on Polymarket](docs/04-execution-latency.md) — what the
   order round-trip actually costs, and why it mattered less than expected.

## Running any of this

Every credential is read from the environment. Copy `.env.example` to `.env`
and fill it in:

```bash
cp .env.example .env
python -m venv .venv && .venv/bin/pip install -r <subproject>/requirements.txt
cd weather && cargo build --release   # Rust components
```

Most subprojects were driven by systemd timers; the unit files are included
where they existed. Paths are frequently hardcoded to `/opt/<project>` and will
need adjusting.

## Caveats

This is research code from a live system, with the rough edges that implies:
hardcoded paths, uneven test coverage, and several strategies that were tried
and abandoned. It is published because the infrastructure is genuinely reusable
and the failure modes are worth reading, not as a recommendation to trade any of
it. Prediction markets are risky and most of what is here did not turn a profit.

MIT licensed. No warranty, expressed or implied, and emphatically none as to
profitability.
