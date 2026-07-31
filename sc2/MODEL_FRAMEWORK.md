# StarCraft 2 model framework — rebuild reference

Comprehensive specification for the pro-SC2 Polymarket Benter-framework
model. Cross-references `tennis/MODEL_FRAMEWORK.md` (closest existing
analog — individual-rated, irregular tournament schedule, per-event
markets) and `lol/MODEL_FRAMEWORK.md` (most recent esports addition,
similar PM-coverage shape). Single source of truth for "how this works"
and "how would I rebuild it from scratch."

**Status (2026-05-17): scaffolding phase.** No code yet. Target live:
**end of July 2026** (~10 weeks). Match-winner markets only for v0.

---

## 1. Why SC2, why now

- **Polymarket SC2 coverage is real but modest.** Sample probed
  2026-05-17 via Gamma API `tag_slug=starcraft-2`:
  - ~100 closed events Jan–Feb 2026: cumulative $268k, median $1k,
    p90 $7k, max $24k (Clem vs Lambo IEM final)
  - 4 active events 2026-05-23/24 (RSL Revival), single-digit volume
    so far (early-week)
- **Volume is one tier below tennis 250s and LoL regional events.**
  Mix of $1k–$25k events. Compounding-friendly but no $1M+ marquee
  bets — model has to be cheap to run and accurate on small slates.
- **Race matchup is the dominant micro-structural fact.** Same player
  has materially different win rates as Terran-vs-Protoss vs Terran-
  vs-Zerg. Aligulac publishes a **per-matchup** rating with CIs;
  consuming those instead of an aggregate rating is the obvious
  single-feature win.
- **Era stable post-2016 LotV.** Legacy of the Void launched
  Nov 2015; balance has been incremental since. No regime breaks
  comparable to WCS-region splits or HotS→LotV. **Cutoff: 2016.**
- **Individual sport** like tennis — no team identity problems. Most
  player careers span 5+ years; rating stability is much better than
  LoL roster instability.
- **Aligulac is the canonical data source.** Open API, free with
  registration (`http://aligulac.com/about/api/`), serves match
  results + their TPA-style rating ("Aligulac rating", with per-race
  variance + matchup-specific deltas) back to ~2010.

---

## 2. Theoretical framework — Benter (1994)

Identical spine to NBA / MLB / WNBA / tennis / LoL. Two-stage:

```
p_blend = expit( α · logit(p_solo) + γ · logit(p_market) )
```

- `p_solo` = isotonic-calibrated fundamental output
- `p_market` = Polymarket mid at decision time
- α, γ fit on the **calibration panel** via Nelder-Mead on log-loss

### 2.1 Δρ² as primary metric

`Δρ² = ρ²(blend) − ρ²(market)` where `ρ²` is McFadden pseudo-R²
against the chance model. Positive = blend beats market. Same gate
threshold as tennis: bulk Δρ² must be ≥ 0 OR a structurally-justified
sub-slice (matchup type / tournament tier / region) must be clearly
positive.

### 2.2 Structural gate

Three-way partition (train / cal / forward), no overlap:
- **train**: 2016-01 → cal_start − 1 day
- **cal**: cal_start → forward_start − 1 day
- **forward**: forward_start → now (live paper-trade window)

α/γ fit happens ONLY on `cal`. `forward` is the eval slice; live
PnL is the post-deploy validator. See § 4 for date locks.

### 2.3 γ < 0 leak detector

If γ < 0 on the calibration panel, the blend would be **subtracting**
market info — a leak. Lock criterion: γ ≥ +0.10 on `cal` to deploy.

---

## 3. SC2-specific invariants (NEW vs other sports)

- **Race matchup is a first-class feature.** Six matchup classes
  (TvP, TvZ, PvT, PvZ, ZvT, ZvP). Player ratings differ by matchup
  by up to 200 ELO points. Aligulac surfaces this directly.
- **Random race is rare but exists.** Some players ("R") choose race
  per game. Treat as a categorical with no per-matchup rating;
  fall back to overall rating.
- **Match formats vary**: Bo3 (group stages), Bo5 (knockouts),
  Bo7 (finals). Higher Bo formats compress underdog probability —
  raw ELO assumes Bo1; **format adjustment is mandatory**.
- **Tournament tiers compress variance**: Premier events (GSL, IEM,
  ESL Open Cup) have stable top-8; weeklies/dailies (RSL, Show
  Matches) have wider variance. Aligulac classifies events by tier.
- **Region clusters matter**: KR > EU > NA in raw skill, with CN/RU
  in the middle. Cross-region matchups (intl events) need a region
  prior; intra-region matchups don't.
- **Career length is long but in-form-window is short**. Players
  active 5+ years; meta-relevant form is typically last 30-90 days.
  Aligulac's "form" panel is built on this assumption.

---

## 4. Data partition (strict 3-way + forward)

Locked dates (revise once aligulac fetch lands):

- **train**: 2016-01-01 → 2025-08-31 (~9.5 years of LotV)
- **cal**: 2025-09-01 → 2026-01-31 (PM coverage starts denser here)
- **forward**: 2026-02-01 → 2026-06-30 (eval / unseen)
- **paper-trade-live**: 2026-07-01 onward (target deploy)

PM SC2 coverage data: closed events span 2026-01-07 → 2026-02-14 in
the probe. May need to widen `cal` once we ingest the full active +
closed PM event set.

### 4.1 Why 2016 not 2018

LotV launched Nov 2015. By 2016-Q1 the meta was settled enough to
treat as stable. Tennis used 2018+ (post-shot-clock); SC2 doesn't
have a comparable rule break post-2016.

---

## 5. Walk-forward calibration panel (mandatory)

Same shape as tennis: monthly walk-forward OOF folds on `cal`. For
each cal month M:
- Train fundamental on (train ∪ cal[< M])
- Apply isotonic on the training cal slice
- Score cal[M]
- Concatenate all month-M predictions → panel
- α/γ fit on the panel

This is what `cal` lives for. **`forward` never touches α/γ fit.**

---

## 6. Architecture: CatBoost or LightGBM (TBD)

Small tabular dataset (~10k–30k labeled matches in train period,
~500–2k in cal). Same family as LoL v8. **Default: CatBoost
50/3/0.05** (matches MLB-D HPs which were robust across multiple
sports). Validate against LightGBM in eval before lock.

Per-race-matchup-conditioned ensembling **NOT v0** — adds complexity
and the matchup signal is already in features. Re-evaluate v1.

---

## 7. Features v0 (target ~20–25)

### 7.1 Aligulac rating (5)
- `rating_p1`, `rating_p2`  (overall aligulac TPA rating)
- `rating_diff`             (p1 − p2)
- `rating_p1_matchup`,
  `rating_p2_matchup`       (per-current-matchup rating)

### 7.2 Race + matchup (4)
- `race_p1` (T/P/Z/R, one-hot)
- `race_p2` (T/P/Z/R, one-hot)
- `matchup` (6 classes one-hot: TvP, TvZ, PvT, PvZ, ZvT, ZvP)
- `mirror` (1 if same-race, else 0)

### 7.3 Recent form (4)
- `winrate_l30_p1`, `winrate_l30_p2`
- `winrate_l90_matchup_p1`, `winrate_l90_matchup_p2`

### 7.4 H2H (2)
- `h2h_p1_wins`, `h2h_total_matches`

### 7.5 Tournament context (4)
- `format_bo` (3/5/7)
- `tier` (premier/major/minor/weekly, one-hot or ordinal)
- `prize_pool_log` (log USD)
- `is_intl` (1 if cross-region)

### 7.6 Region (2)
- `region_p1`, `region_p2` (KR/EU/NA/CN/Other)

### 7.7 Activity / fatigue (3)
- `days_since_last_match_p1`, `days_since_last_match_p2`
- `matches_in_last_7d_diff` (busy schedule penalty)

### 7.8 Deliberately excluded for v0
- Map pool / map-specific features (match-winner only)
- Build-order trend features (no clean data source)
- Stream-time / time-of-day (small N, regional skew)

**Total: 5 + 4 + 4 + 2 + 4 + 2 + 3 = 24 features.**

---

## 8. Betting policy

### 8.1 Decision rule
```
edge = p_blend − p_market_fill
if abs(edge) ≥ threshold:
    side = (p_my_side > fill)
    stake = bankroll × kelly_frac × kelly_fraction(p_my, fill)
    BET if stake ≥ $0.50 else PASS
```

### 8.2 Defaults (subject to monotonicity sweep)
- `threshold`: 0.02 (tennis prior; sweep 0.02 → 0.15 in eval)
- `kelly_frac`: 0.10 (¼-Kelly's half — same as all other sports)
- `bankroll_start`: $100 paper

### 8.3 Trap-band watch
MLB found a non-monotonic edge band at |edge| ∈ [0.06, 0.08).
First eval pass on SC2 panel MUST run the same threshold sweep
to detect any analogous band. Add donut filter if found.

---

## 9. Eval criteria for deploy

Same gates as tennis / LoL:
1. `forward`-slice bulk Δρ² ≥ 0 (or ≥ +0.005 on a defensible sub-slice)
2. `cal` α ∈ [+0.3, +1.5] and γ ∈ [+0.1, +0.9]
3. Threshold sweep monotonic (no PnL/$ drop as threshold rises)
4. Multi-seed sanity: 5/5 seeds agree on Δρ² sign in bulk

---

## 10. Data flow

```
[aligulac.com API] ──┐
                       ├──→ matches.parquet ──┐
[Polymarket Gamma] ─┘                          ├──→ benter_seasonal_eval
                                                │
                                                └──→ train_artifact.py
                                                     └──→ artifact.pkl
                                                          └──→ predict_today.py
                                                               └──→ paper_trades.csv
                                                                    └──→ settle_paper.py
                                                                         (aligulac + PM resolution fallback)
```

---

## 11. Daily ops (target)

- 22:00 UTC — `predict_today.py` snapshot pretip + Discord post
- 13:00 UTC — `settle_paper.py` (next day) — settle yesterday's
  matches, refit α/γ + iso on freshly-settled rows
- 14:00 UTC — `refresh_local.sh` — pull aligulac, rebuild features,
  retrain artifact

systemd timers + WorkingDirectory=/opt/paper-sc2 (mirror tennis layout).

---

## 12. Open questions

- **Does aligulac's per-matchup rating use the same scale as the
  overall rating?** Need to verify on first ingestion. If different
  scales, will need normalization.
- **How are random-race ("R") players represented in aligulac?**
  Either a 4th "race" category or matchup-aware ratings will be
  partial.
- **Map pool data — is it in aligulac's API?** v0 skips it; v1
  evaluation may want to enrich.
- **PM market resolution fallback** — same approach as tennis
  (use `outcomePrices` when match-winner market closes) likely
  works directly. Test on first paper trade settlement.
