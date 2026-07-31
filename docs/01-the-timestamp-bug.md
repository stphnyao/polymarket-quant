# The `+00` that rejected 100% of signals for 81 days

A copy-trading bot ran in production for eighty-one days. It polled correctly,
classified correctly, logged correctly, and was reported healthy by systemd the
entire time. It placed zero orders.

Not "few". Zero. Out of 170 observed fills, 170 were rejected.

## The symptom

The bot watches one Polymarket wallet, filters its fills against a profile
derived from historical analysis, and copies the ones that qualify. Every
observed fill is written to an audit CSV with a `passed_filters` flag and, when
false, the reasons.

Tallying those reasons across the whole book:

```
passed_filters tally: {'False': 170}

top reject reasons:
   170  no gameStartTime
   153  not an NBA per-game event
   116  bet_type=other
    60  side=SELL
```

`no gameStartTime` on 170 of 170 rows. A filter that rejects every single input
is not filtering — it is an outage wearing a filter's clothes.

## The cause

The timing gate needs the match start time to compute minutes-to-tip. That value
comes from Polymarket's Gamma API, which returns it like this:

```
'2026-04-17 23:30:00+00'
```

A Postgres-style timestamp with a **bare two-digit UTC offset**. The parser:

```python
def _parse_ts(s):
    if isinstance(s, str):
        s2 = s.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(s2)
            ...
        except ValueError:
            return None          # <-- swallowed
```

On Python 3.11 and later, `fromisoformat` accepts `+00`. On 3.10 and earlier it
does not:

```
Python 3.10.12
>>> datetime.fromisoformat('2026-04-17 23:30:00+00')
ValueError: Invalid isoformat string: '2026-04-17 23:30:00+00'

>>> datetime.fromisoformat('2026-04-17 23:30:00+00:00')
datetime.datetime(2026, 4, 17, 23, 30, tzinfo=datetime.timezone.utc)
```

Production ran **3.10.12**. Local development ran **3.12.7**.

So the function returned `None` for every event, forever. `min_to_tip` stayed
`None`, the gate appended `no gameStartTime`, and nothing ever qualified. The
`except ValueError: return None` meant no traceback, no log line, no metric —
the failure was indistinguishable from "no signal today."

## Three things made this survivable for 81 days

**The version gap put the bug where nobody was looking.** Any local test of the
parser passed, because 3.12 accepts the string. The bug existed only in
production, and only on the one interpreter nobody ran tests against.

**The silent `except` erased the evidence.** A parse failure is an event worth
knowing about. Returning `None` turned a hard error into a quiet negative.

**A rejection filter has no natural alarm.** "Zero signals qualified" and "the
system is broken" produce identical output. Without a floor on expected signal
rate, they are the same observation.

## The fix

Widen the offset before parsing:

```python
_BARE_TZ_OFFSET = re.compile(
    r"(?P<time>\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?)(?P<sign>[+-])(?P<hours>\d{2})$"
)

def _normalize_tz_offset(s: str) -> str:
    """Widen a bare ``+HH`` UTC offset to ``+HH:00``."""
    return _BARE_TZ_OFFSET.sub(r"\g<time>\g<sign>\g<hours>:00", s)
```

Note the leading `time` group. The obvious version of this regex is
`r'([+-]\d{2})$'`, and it is wrong: a bare date like `2026-04-17` ends in `-17`,
so the naive pattern rewrites it to `2026-04-17:00`. Requiring a preceding
`HH:MM` prevents that. There is a test for exactly this case, and it was written
because the first attempt at the fix had the bug.

The parser now also logs what it could not parse instead of silently returning
`None`.

## Testing a version-dependent bug

The natural test is worthless:

```python
def test_parses_gamma_format(self):
    assert _parse_ts("2026-04-17 23:30:00+00") == datetime(...)
```

On 3.12 this passes against the *unfixed* code. It asserts nothing about the
environment where the bug lives.

Two things fix that. First, test the pure string transform rather than the
parse, so the assertion is version-independent:

```python
def test_expands_bare_utc_offset(self):
    assert _normalize_tz_offset("2026-04-17 23:30:00+00") == "2026-04-17 23:30:00+00:00"
```

Second, actually run the suite on the production interpreter. `uv` makes this
about thirty seconds of work:

```bash
uv venv --python 3.10 /tmp/venv310
/tmp/venv310/bin/python -m unittest discover -s tests
```

Results against the unfixed parser, same tests, two interpreters:

| | patched | unpatched |
|---|---|---|
| 3.12.7 (dev) | 28/28 pass | 10 errors |
| **3.10.18 (prod parity)** | **28/28 pass** | **15 failures** |

That right-hand column is the whole point. The bug was only ever visible in one
of those two environments, and it was not the one anybody ran tests in.

## What it was actually worth

Replaying all 170 archived fills through the fixed filter: **4 would have
qualified.**

Not the seventeen suggested by a first pass over the recorded reject reasons.
Seventeen rows listed `no gameStartTime` as their *only* blocker — but while
`gst` was `None`, the 5–60 minute timing gate could not be evaluated at all, so
it never got recorded as a blocker either. Once the timestamp parses, that gate
runs for the first time, and thirteen of the seventeen fail it: most were bought
many hours before tip-off, two were bought *after* the match started.

Which is its own small lesson. "This was the only recorded reason for
rejection" is not the same as "it would otherwise have passed," when the failure
suppressed downstream checks. The only trustworthy answer came from replaying
the archived inputs through the corrected code.

Eighty-one days of downtime, and the strategy's true fire rate turns out to be
four signals across two months. The bug cost far less than it appeared to —
which is worth knowing too, and could only be established by measuring rather
than assuming.

## Takeaways

- Pin the interpreter version between dev and prod, or test against both. A
  minor-version difference in a stdlib parser is enough.
- `except ValueError: return None` on external data is a decision to be blind.
  Log it.
- Alert on the *absence* of expected activity. A filter that passes nothing looks
  exactly like a quiet market.
- Test the pure transform, not just the end-to-end behaviour, when the behaviour
  is environment-dependent.
- Replay archived inputs to size a bug's impact. Reasoning from the logs the
  broken code produced will mislead you.
