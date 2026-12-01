# edge-check

**Does this prediction-market strategy have a real edge, or did it get lucky?**

Leaderboards on agentic trading platforms show P&L, return, record and win rate. None of
those answer the question that matters: *did the strategy beat the odds the market had already
priced in, by more than luck explains?* `edge-check` takes a trade log and answers it with a
grade (A–F), the two or three reasons behind it, and a report a non-quant can read.

It is **read-only**: it never places orders, never authenticates to an exchange, and never
touches credentials.

## The problem in one example

A strategy tops a public NBA moneyline leaderboard: +7.2% return, 70–93 record, 42.9% win
rate. It bets mostly underdogs at decimal odds of about 2.3–2.9, which means the market gave
those teams roughly a 34–43% chance. **A 42.9% win rate on bets the market prices at ~39% is
about what the market already expected.** Its equity curve also peaked near mid-season and
then gave most of it back. The leaderboard rank most likely reflects an early lucky
streak, not an edge.

`examples/motivating_case.csv` is a **synthetic** log with that shape (no real user's
data; teams are "Team A", "Team B", ...):

```bash
uv run edge-check analyze examples/motivating_case.csv --html report.html --md report.md
```

```text
Grade F: Whatever edge it had is gone: results have decayed below the market's odds.
  - Edge decayed: first half +21.1pp, second half -12.6pp (halves p < 0.001, trend p < 0.001)
  - Recent edge (second half) is negative (-12.6pp)
  - Overall: Won 70 of 163 (42.9%); the prices implied 63.2 wins, an edge of +4.2pp
Edge +4.2pp (p=0.151, n=163) | ROI +7.3% | max drawdown 3,374.00 | decay: YES
```

![Report screenshot](docs/report.png)

Full example reports:
[`examples/motivating_case_report.md`](examples/motivating_case_report.md) and
`examples/motivating_case_report.html` (open it in a browser; it works offline).

## Install and run (30 seconds)

```bash
git clone https://github.com/Joyen09/edge-check && cd edge-check
```

```bash
uv sync
```

```bash
uv run edge-check analyze examples/template.csv
```

Your own log is a CSV with these columns (one row per bet; see `examples/template.csv`):

| column | required | meaning |
|---|---|---|
| `trade_id` | yes | unique id |
| `placed_at` | yes | when the bet was placed, ISO 8601 (no timezone = UTC) |
| `settled_at` | no | when it settled |
| `market` | yes | e.g. `NBA: Team A vs Team B` |
| `side` | yes | outcome bought, e.g. `Team B` or `YES` |
| `stake` | yes | amount risked |
| `price` | one of | contract price in (0, 1) |
| `decimal_odds` | these two | decimal odds (> 1); price = 1 / odds |
| `fee` | no | fees paid on the trade (default 0) |
| `won` | no | `true`/`false` (also `W`/`L`, `1`/`0`); blank = unsettled, excluded |
| `segment` | no | `live` (default) or `backtest` |

Bad rows are reported with the line and column, e.g.
`line 14, column 'price': Input should be less than 1 (got '1.2')`.

Options: `--html`, `--md`, `--json` (all metrics), `--title`, `--rolling-k`, `--seed`.

## How the statistics work

Everything starts from one idea: **the entry price is the market's probability**. A contract
bought at 0.39 (or decimal odds 2.56) is a bet the market thinks wins 39% of the time.

**Edge vs market.** Add up the prices: that is how many wins a strategy with zero skill,
making the same bets at the same prices, expects. Compare with the actual wins.
`edge = (actual − expected) / n`, in percentage points. Under "no edge" the number of wins is
Poisson-binomial with variance `Σ p(1−p)`, giving a z-score and a one-sided p-value. Below
200 trades the p-value comes from 10,000 seeded Monte-Carlo simulations instead of the normal
approximation.

**Returns.** Net ROI after fees, with a 95% bootstrap range (10,000 seeded resamples). Buying
at a fair price has zero expected profit, so the no-edge ROI is exactly `−fees / staked`; the
report shows it so the ROI range has something to be compared against.

**Drawdown.** Equity curve (cumulative P&L), max drawdown in money and as a share of the
profit peak at the time, and how much of the best result has been given back.

**Decay.** Is the strategy getting worse? Three views of the per-trade excess `won − p`:

* *Halves*: first-half vs second-half edge, one-sided z-test.
* *Trend*: weighted least-squares slope of excess on trade number (weights `1/p(1−p)`),
  one-sided.
* *CUSUM change point*: the split where the standardised drop is sharpest, with a
  Monte-Carlo p-value from re-simulating that max-statistic under a constant edge. Reported
  to locate where the edge broke.

The **decay flag** is set when the second half is worse *and* the halves or trend test is
significant at 0.05. Under a constant edge this fires about **7%** of the time (two
correlated 5% tests). "Minor decay" is the same at 0.10.

**Sample size.** Under 30 trades is a hard warning, under 100 a soft one. The report gives
the minimum detectable edge at this `n` (`1.645 · σ / √n`) and, for a positive edge, how many
trades it would take to confirm it with 80% power if it is real.

**Backtest vs live.** When both segments exist: edge and ROI for each, and a flag if the live
edge falls below the backtest's 95% range.

### Grade rubric

Evaluated top to bottom, first match wins (`src/edge_check/grade.py`, unit-tested):

| Grade | Rule |
|---|---|
| **F** | edge negative and significant; or decay flag on and the *current* edge < 0 (live segment if there is one, else the second half) |
| **A** | edge significant, n ≥ 100, no decay or minor decay, live not below the backtest range |
| **B** | edge significant with 30 ≤ n < 100, or minor decay, or live below the backtest range |
| **C** | edge significant but n < 30 or decayed (current edge ≥ 0); or edge positive, not significant (z ≥ 1) |
| **D** | \|z\| < 1, or negative but not significant: consistent with luck |

### What the tests check, and why some are about *typical* outcomes

A single random log can be unlucky, so the synthetic acceptance tests sweep many seeds and
assert on the typical outcome instead of cherry-picking a seed:

* No edge, 10,000 trades: edge ≈ 0; p-values uniform across 200 seeds (KS test); modal grade D.
  Inherently a zero-edge log lands at |z| ≥ 1 about a third of the time.
* True +5pp edge, n = 500: modal grade A. The edge is only significant ~73% of the time at
  this n, so about 58% of runs grade A. A deterministic run with exactly +5pp realised is A.
* Lucky start (40 trades at +20pp) then 120 trades at −3pp: decay flagged in the typical run
  (~64%), D or F typical. No test can flag this reliably: at the true break, the drop
  is ~2.6 standard errors.
* A hand-computed 5-trade fixture matches every metric exactly, and the Markdown report for
  it is a golden file.

## Kalshi demo with backtest hygiene

```bash
uv run edge-check kalshi-demo --series KXNBAGAME --from 2026-11-01 --to 2026-11-30 --html kalshi.html
```

It pulls settled markets, hourly candlesticks and trades from Kalshi's **public**
market-data API (no key), runs a deliberately naive example strategy (*buy the underdog
when its ask is 0.30–0.45, 6 hours before the game's scheduled close*), grades it, and
reports hygiene checks:

* **Live/historical split**: routes each request via `GET /historical/cutoff` to the live
  or `/historical/...` endpoints, as described in
  [Kalshi's historical-data docs](https://docs.kalshi.com/getting_started/historical_data).
* **Reproducible**: raw responses are cached gzipped under `data/`; `--offline` runs only
  from the cache, and a second run gives identical output.
* **Look-ahead**: the strategy only sees a point-in-time view with data stamped strictly
  before its decision time; every timestamp it reads is re-checked, and a leak raises
  `LookAheadError` (tested with a leaking fixture). Decisions are anchored on the
  *scheduled* close, because game markets close early once a winner is known.
* **Fill realism**: buys fill at the ask, never at mid or last.
* **Fees**: configurable model following Kalshi's
  [fee-rounding rules](https://docs.kalshi.com/getting_started/fee_rounding) and the series'
  `fee_type` / `fee_multiplier`. **The coefficient of the General Trading Fees Table is not
  hard-coded**: read the current [fee schedule](https://kalshi.com/docs/kalshi-fee-schedule.pdf)
  and pass `--fee-coefficient`. Without it the report says, prominently, that fees were not
  applied.
* **Liquidity**: each order is capped at `--participation` (default 10%) of the contracts
  traded in the hour before the decision; the report shows the share of intended size that
  could fill.
* **Out-of-sample**: trades are split by time (default 70/30) and graded separately.

## Limitations

* **The price is treated as the true probability.** With sportsbook odds, `1/odds` includes
  the bookmaker's margin, so the "market-implied" probability is slightly too high and the
  measured edge is conservative. On exchanges the ask is used, which also includes the spread.
* **Trades are treated as independent.** Correlated bets (same game, same night, parlays)
  make results look more significant than they are.
* **Edge is measured in hit rate, not money.** A strategy can have a positive edge and still
  lose money after fees, or the reverse with uneven stakes; the ROI section covers that.
* **Decay detection has limited power** on short logs (see the tests above). "No decay flag"
  is not proof the edge is stable.
* **The grade is a summary, not advice.** Read the reasons.
* **Kalshi demo**: hourly candles are coarse; the liquidity cap is a heuristic; the fee
  coefficient must be supplied; the example strategy is intentionally naive.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run pytest -q
```

Network access is disabled in tests (`pytest-socket`); Kalshi data comes from recorded
responses in `tests/fixtures/kalshi/`. Regenerate the golden report with
`UPDATE_GOLDEN=1 uv run pytest tests/test_report.py`, and the example log with
`uv run python examples/make_motivating_case.py`.

## Licence

MIT. See [LICENSE](LICENSE).
