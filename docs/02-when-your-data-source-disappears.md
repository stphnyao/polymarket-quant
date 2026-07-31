# When your data source disappears and nothing tells you

The tennis model's daily refresh job ran at 14:00 UTC every day for forty-four
consecutive days. Every run exited `0/SUCCESS`. Every feature parquet was
rewritten with a fresh mtime. systemd was satisfied. The dashboards were green.

The newest match in the data was nine weeks old.

## What happened upstream

The model is built on [Jeff Sackmann's tennis datasets](https://github.com/JeffSackmann) —
`tennis_atp` and `tennis_wta`, the standard open dataset for this. They are
cloned to the host and `git pull`ed daily.

Around mid-June 2026, both repositories stopped being publicly accessible:

```
$ curl -s -o /dev/null -w "%{http_code}" https://api.github.com/repos/JeffSackmann/tennis_atp
404

$ curl -s -o /dev/null -w "%{http_code}" https://api.github.com/repos/torvalds/linux
200
```

Not rate limiting — the control request succeeds from the same host with 55/60
API calls remaining. The account still exists and now reports `public_repos: 1`.

Whatever the reason, from the pipeline's perspective the input simply ceased to
exist. That is a normal thing for an upstream dependency to do, and a pipeline
should survive it loudly.

## Why it took 44 days to notice

The pull is wrapped like this:

```python
res = subprocess.run(["git", "-C", str(dest), "pull", "--ff-only"],
                     capture_output=True, text=True)
if res.returncode != 0:
    log(f"WARN: pull failed for {dest.name}: {res.stderr.strip()}")
return          # <-- no raise
```

The failure is logged and swallowed. `fetch_historical.py` exits 0. The wrapper
script has `set -euo pipefail`, which never trips because nothing returned
non-zero. The remaining nine pipeline stages then run happily, rebuilding every
feature parquet **from the frozen checkout**.

That last part is what made it invisible. The pipeline's most obvious health
signal — recently modified output files — kept looking perfect:

```
2026-07-29_23:01  atp_matches.parquet
2026-07-29_14:00  elo.parquet
2026-07-29_14:00  rolling_form.parquet
```

Fresh mtimes, stale content. Every downstream artifact was faithfully
recomputed from data that stopped moving on May 25.

The evidence was in the log the whole time:

```
$ grep -c "pull failed" logs/refresh.log
88                                   # 44 days x 2 repositories

first: 2026-06-16T14:01:57  WARN: pull failed for _sackmann_atp
last:  2026-07-29T14:00:25  WARN: pull failed for _sackmann_wta
```

Eighty-eight warnings nobody read, because the exit code said everything was
fine and nothing was watching the log.

## How it showed up in the model

Not as an error. As plausible-looking predictions that were quietly wrong.

Player features are computed relative to the last match in the dataset. With the
data frozen at May 25, every player looked progressively more inactive. By late
July the gate reasons were full of entries like:

```
gate_reason: soft_stale:66d,thin_history:n=0,unranked:250/250
days_idle_p1: 60.0    days_idle_p2: 66.0
```

Sixty-six days idle for players who were, in reality, competing that week. The
staleness gate — designed to catch genuinely inactive players — began firing on
everyone, because from the data's point of view the entire tour had stopped
playing on May 25.

Bet volume decayed accordingly:

| Month | BET rows |
|---|--:|
| May | 264 |
| June | 154 |
| July | 78 |

A smooth, unalarming decline that looks like a model getting more selective. It
was a model going blind.

The uncomfortable part: this fed a **live** trader placing real orders. It kept
trading through the grass season and into the hard-court swing on Elo ratings
and form features that predated both.

## Fixes

**Fail loudly on a failed fetch.** A data pipeline that cannot fetch its data has
not succeeded:

```python
if res.returncode != 0:
    raise RuntimeError(f"pull failed for {dest.name}: {res.stderr.strip()}")
```

If a transient network blip should be tolerated, tolerate it explicitly — retry,
then fail — rather than by ignoring the return code forever.

**Assert on data recency, not file recency.** The check that would have caught
this on day one:

```python
max_date = matches.tourney_date.max()
age_days = (today - max_date).days
if age_days > EXPECTED_MAX_STALENESS_DAYS:
    raise RuntimeError(f"match data is {age_days}d stale (newest: {max_date})")
```

mtime measures whether your pipeline ran. It says nothing about whether your
data moved. Only the second question matters.

**Distinguish "no signal" from "no data."** The staleness gate did its job
perfectly and was still useless, because it could not tell "this player has not
competed in 66 days" from "this dataset has not moved in 66 days." A single
dataset-level freshness check upstream of the per-player gate separates them.

**Treat single-source upstreams as a risk to be planned for.** One GitHub account
going quiet took out the entire feature layer. The settlement path happened to
survive — 214 of 218 settled bets resolve via Polymarket's own resolution rather
than Sackmann — which is the only reason outcomes kept arriving. That resilience
was accidental, not designed.

## The general shape

The most expensive failures are not the ones that crash. They are the ones that
return `0`, write fresh files, and keep serving confident answers from data that
stopped updating nine weeks ago.

Green builds measure whether your code ran. They do not measure whether it was
right, and nothing about "exit 0" distinguishes a healthy system from one that
has been staring at the same snapshot since May.
