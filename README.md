# Beating the AAPS glucose forecast

AAPS (AndroidAPS) is an open-source automated insulin delivery app. Every 5 minutes it forecasts blood glucose with the OpenAPS oref algorithm and doses insulin from that forecast. This project asks whether a learned model can predict glucose more accurately than oref, using one person's real AAPS data (Omnipod Dash and Dexcom G7).

oref is a hand-built physiological model. It projects four curves (IOB, COB, UAM and ZT) from insulin on board, carbs on board and the recent deviation from expected BG, with fixed decay shapes. It never learns from past data, which leaves room for a model that does. See [NOTES.md](NOTES.md) for how the algorithm works.

The same data answers two further questions: which AAPS settings the data says should change (`aapsml settings`), and how the learned forecast would dose if it made the decisions instead of oref (`aapsml shadow`). The shadow controller only replays past loop runs. Nothing in this project can send a command to a pump.

## Data flow

```
AAPS (phone) --NSClientV3--> Nightscout (Google Cloud VM) --v3 API--> data/raw/*.jsonl --> data/processed/*.parquet
```

- **entries**: CGM readings every 5 minutes.
- **treatments**: boluses, SMBs, carbs, temp basals, profile switches.
- **devicestatus**: one document per loop run. It holds AAPS's forecast in `openaps.suggested.predBGs`, which is the baseline to beat.

## Setup

```bash
uv sync --extra sequence  # Python, the environment and every dependency, pinned in uv.lock; without
                          # --extra sequence it leaves out PyTorch, which only `aapsml sequence` needs
cp .env.example .env    # then add a Nightscout token with the "readable" role
```

## Usage

Everything runs through one command, `aapsml`:

```bash
uv run aapsml download      # mirror new Nightscout data; incremental and resumable
uv run aapsml tables        # rebuild the tables from the mirror and print their coverage
uv run aapsml models        # compare forecasting models on a chronological split
uv run aapsml baseline      # score AAPS and naive forecasts over every loop run
uv run aapsml lows          # low-glucose classifier and (conformal) quantile forecasts
uv run aapsml walkforward   # retrain and test week by week (--episode-features for the ablation)
uv run aapsml carbs         # forecast errors after carb episodes (needs walkforward)
uv run aapsml importance    # which inputs the learned model relies on
uv run aapsml sequence      # GRU and TCN on the raw 5-minute series (needs models)
uv run aapsml settings      # proposed profile and preference changes, in reports/settings_proposals.md
uv run aapsml shadow        # replay every test-period loop run with the learned controller (needs nothing else)
uv run aapsml site --serve  # the tuning website on http://127.0.0.1:8000 (built into site/, never committed)
uv run aapsml export-model  # the controller's models and golden test vectors as JSON, in data/model/
uv run aapsml live          # check the phone's shadow-mode inputs against ours, input by input
uv run aapsml figures       # every figure, light in docs/figures/ and dark in docs/figures/dark/
uv run aapsml retrain       # all of the above, plus a dated row in reports/history.csv
```

Checks, as for every commit:

```bash
uv run ruff format .
uv run ruff check .
uv run mypy src
uv run pytest
```

### How the code is laid out

Code, config and tests share one folder structure, and a file keeps its name in each:

```text
src/aapsml/
|-- cli.py                  the aapsml command: reads the command line and hands over
|-- lib/
|   |-- shared/             config loading, paths, units, time-series matching
|   |-- data/               Nightscout client, download, tables, basal and profile
|   |-- forecasting/        features, oref's forecast, models, lows, walk-forward, carbs, sequence, importance
|   |-- settings/           proposed AAPS profile and preference changes
|   |-- dosing/             the shadow controller (learned decisions with fallback to oref) and its JSON export
|   |-- site/               the local tuning website: page data, Jinja2 templates, charts drawn in the browser
|   |-- reporting/          figure style and the three sets of figures
|   `-- automation/         scheduled sync and retraining
`-- config/                 the values you can change, one YAML per module, same subfolders
tests/                      one test file per module, same subfolders
```

So `lib/forecasting/models.py` reads `config/forecasting/models.yaml` and is tested in `tests/forecasting/test_models.py`. Each module's last function is the one that reads its inputs and writes its reports; everything above it is a pure function.

### Keeping the data current

`uv run aapsml sync --min-days 7` downloads new data and rebuilds the tables if the last successful sync is at least 7 days old. It logs to `data/sync.log` and warns when the newest reading is more than 6 hours old, which usually means AAPS has stopped uploading. To run it automatically on Windows:

```bash
powershell -ExecutionPolicy Bypass -File scripts/register_sync_task.ps1
```

The task starts daily and at every logon, so a sync missed while the PC was off, or one that failed offline, happens at the next opportunity. After each successful sync it runs `aapsml retrain`, which reruns every analysis on all data so far, refreshes the figures and appends the headline metrics to `reports/history.csv`.

## Results

The data covers 10 weeks of one person's AAPS loop (Omnipod Dash, Dexcom G7, Fiasp): 20,294 CGM readings, 9,000+ treatments and 19,217 loop runs with oref forecasts. All glucose values are in mmol/L. Nightscout stores mg/dL, and the tables convert it once (÷ 18.0, as AAPS does). Readings below the sensor's 39 mg/dL floor (63 values, 0.3%) are dropped as artifacts. Over the 10 weeks: mean 6.8 mmol/L, 84.7% time in range (3.9–10.0), 5.8% below 3.9.

Figures are regenerated with `uv run aapsml figures`.

![A day in the data](docs/figures/01_day_in_the_data.png)

### The data

![Glucose profile by time of day](docs/figures/08_glucose_profile.png)

![Time in range per week](docs/figures/09_time_in_range.png)

![Every day and hour as a heatmap](docs/figures/10_glucose_heatmap.png)

Highs cluster in the afternoon and evening: 81% of readings above 10 come after noon. Mornings are the steadiest part of the day.

![Rate of change](docs/figures/11_rate_of_change.png)

![Insulin delivery](docs/figures/12_insulin_delivery.png)

AAPS doses only through temp basals here (no SMBs). On average it delivers 8.1 U more basal a day than the profile schedules, with the largest increase around breakfast. Total insulin is about 44 U a day.

![Carb entries by time and size](docs/figures/13_carb_entries.png)

### Forecast accuracy

The main evaluation is **walk-forward**: before each of 7 consecutive test weeks (26 September – 14 November), the model is retrained on all data before that week, so every forecast is out-of-sample. Every method is scored on the same AAPS loop runs and targets.

![Error by horizon](docs/figures/02_error_by_horizon.png)

| Horizon | AAPS (oref) | Learned model | Weeks the model wins |
|---|---|---|---|
| 30 min | 1.08 | **0.83** | 7 of 7 |
| 60 min | 1.88 | **1.30** | 7 of 7 |
| 90 min | 2.25 | **1.52** | 7 of 7 |
| 120 min | 2.45 | **1.60** | 7 of 7 |

*MAE in mmol/L, mean over the 7 weeks. The learned model is gradient boosting on CGM history, bolus, delivered and net basal, carbs, and AAPS's IOB/COB/autosens state.*

![Weekly walk-forward](docs/figures/03_weekly_walkforward.png)

AAPS's forecast is, on average, no better than assuming glucose stays flat, and it runs low:

![Forecast vs actual](docs/figures/04_forecast_vs_actual.png)

A single train/test split (train 5 Sep – 24 Oct, test 24 Oct – 14 Nov) compares more model types:

| Horizon | Persistence | AAPS | Ridge, CGM only | GBM, CGM only | GBM full | GBM + AAPS forecast | GRU | TCN |
|---|---|---|---|---|---|---|---|---|
| 30 min | 1.15 | 1.19 | 0.91 | 0.93 | 0.88 | **0.87** | 0.92 | 0.90 |
| 60 min | 1.87 | 2.04 | 1.45 | 1.50 | 1.38 | 1.39 | 1.36 | **1.35** |
| 90 min | 2.24 | 2.42 | 1.65 | 1.74 | 1.58 | 1.59 | **1.51** | 1.52 |
| 120 min | 2.42 | 2.65 | 1.69 | 1.79 | 1.68 | 1.67 | **1.60** | 1.61 |

CGM history alone gets most of the gain. Insulin, carbs and AAPS state add a little, and AAPS's own forecast adds nothing on top.

![Feature importance](docs/figures/14_feature_importance.png)

![Error by glucose level and time of day](docs/figures/15_error_by_level_and_hour.png) The sequence models (GRU, TCN over 3 h of 5-minute steps) edge out gradient boosting at 60–120 min, but with 10 weeks of data the difference is small.

### Where the two disagree most

![Biggest disagreements](docs/figures/07_biggest_disagreements.png)

The model's biggest wins come when glucose has just risen fast. oref's UAM curve extrapolates the rise until it hits its 22.3 mmol/L (401 mg/dL) cap, while glucose actually turns. AAPS's biggest wins come after carbs, when glucose keeps rising: its carb model sees that coming, while the learned model, trained to be right on average, predicts a turn too early.

### Low glucose (below 3.9 mmol/L)

As point forecasts, neither approach warns well. At 60 min, AAPS catches 62% of lows, but only 14% of its warnings are real. The learned model is nearly unbiased but almost never forecasts a low (4% caught). So lows get their own model: a classifier for P(any reading below 3.9 within 30 or 60 min).

![Low warnings](docs/figures/06_low_warnings.png)

| Window | Moments | AAPS (oref) PR AUC | Classifier PR AUC | Weeks the classifier wins |
|---|---|---|---|---|
| 30 min | all | 0.69 | **0.84** | 7 of 7 |
| 30 min | not low now | 0.46 | **0.53** (onset classifier) | 6 of 7 |
| 60 min | all | 0.58 | **0.73** | 7 of 7 |
| 60 min | not low now | 0.41 | **0.45** (onset classifier) | 4 of 7 |

*Walk-forward means. "Not low now" means predicting the start of a low; the onset classifier is trained only on such moments.*

![Calibration of the low classifier](docs/figures/16_low_classifier_calibration.png)

The classifier is clearly better overall, mostly by recognising lows already under way. For the *start* of a low, it is a little better at 30 minutes and level at 60, so AAPS's built-in caution is a strong baseline there.

**Quantile forecasts:** a 10th–90th percentile range from quantile gradient boosting covers only 57% of outcomes at 60 min, against the 80% target. Conformal calibration on the most recent training weeks lifts this to 74% (width 3.6 mmol/L). Its lower bound as a low warning catches 52% of lows at 14% precision, close to AAPS (62% at 14%) without any hand-built safety logic.

### After carb entries

Carb entries here are not a clean record of meals. They are also used to cover fat and protein (carbs entered in steps over hours, because a fatty or protein-heavy meal raises the insulin need long after eating), to treat lows, and as top-ups. AAPS's labels don't help: it calls every entry under 12 g a "Carb Correction" and every larger one a "Meal Bolus". So episodes (entries less than 90 minutes apart) are grouped by how they were entered:

![Bias after carbs](docs/figures/05_bias_after_carbs.png)

| Context (episode started in the last 6 h) | Episodes | Typical episode | AAPS 60-min MAE | AAPS bias | Model MAE | Model bias |
|---|---|---|---|---|---|---|
| No carbs | – | – | 1.34 | −0.29 | 0.88 | +0.02 |
| Small, unbolused | 28 | 10 g | 1.57 | −0.41 | 1.06 | −0.01 |
| Single entry, bolused | 92 | 32 g with 3 U | 1.95 | −0.92 | 1.27 | +0.26 |
| **Series of 3+ entries** | **70** | **148 g in 4 entries over 2.2 h, 12 U** | **2.70** | **−1.75** | **1.99** | **−0.12** |
| Other (2 entries, or larger unbolused) | 50 | 57 g | 2.15 | −1.09 | 1.55 | +0.29 |

The series episodes, where stepwise fat/protein coverage shows up, are oref's weakest point. For 1–4 hours after the series starts, AAPS forecasts about 2 mmol/L too low: it expects the carbs to be absorbed and the insulin to bring glucose down, while glucose actually stays up. The learned model is almost unbiased there, but still makes its largest errors.

Features describing the current episode so far (entries, grams, bolus, time since start and since the last entry, using only entries made before the forecast) did **not** help. Walk-forward 60-minute error went from 1.297 to 1.309 mmol/L, worse in 5 of 7 weeks. The likely reason is that what drives these long rises, how much fat and protein was eaten, isn't recorded. The features are kept as an opt-in ablation (`uv run aapsml walkforward --episode-features`; results in `reports/ablation_episode_features.csv`).

### Proposed settings changes

`aapsml settings` compares the active profile with what AAPS actually did, and writes [reports/settings_proposals.md](reports/settings_proposals.md). Each proposal moves at most 20% per round, so it is a direction to try, one setting at a time, with a diabetes care team, not a final value.

- **Basal: up 11 to 20% in every block.** Each block goes up as far as the 20% cap allows in the Omnipod Dash's 0.05 U/h steps. In fasting hours (no carbs for 4 h, no bolus for 3 h, no carbs on board), AAPS delivered 1.7–3.0 times the scheduled basal, and autosens sat at a median ratio of 1.45. AAPS has been making up for a schedule that is too low.
- **ISF: no change.** A regression of carb-free glucose changes on AAPS's insulin activity says 3.10 mmol/L per U, autosens implies 1.72; they point in opposite directions. In closed-loop data AAPS doses because glucose is high, and high glucose often falls on its own, so the regression can credit natural falls to insulin. A change is proposed only when the two agree.
- **Carb ratio: stronger from 08:00 (10 → 9.3 g/U), unchanged from 12:00.** From clean single meals, counting bolus, extra basal above the fasting level, the change in insulin on board and the glucose left over, the 12:00 block also needed more insulin (8.8 g/U). But 7 of its 22 meals ended more than 1.7 mmol/L below where they started and only 3 above, so a stronger ratio would add to the lows; it is held until the lows are dealt with. The night blocks have too few meals to judge.
- **Low target: 5.8 → 6.3 mmol/L.** 5.8% of readings are below 3.9, above the 4% consensus limit, worst at 21:00 and 01:00–02:00.
- **SMBs never ran.** Every loop logged `SMB disabled (!microBolusAllowed)`. Fast rises are where AAPS loses most, so enabling SMB with UAM is worth reviewing.

![Profile against need](docs/figures/17_profile_against_need.png)

### The tuning website

`aapsml site --serve` builds a local website with one page per setting: the current and recommended value, the published rule behind it with its sources (the international consensus on time in range, the AAPS documentation, Walsh's dose guide), how sure the recommendation is, and real cases from the data with interactive charts of glucose, basal, boluses and carbs. The cases are the closed-loop versions of the classic tests:

- **Basal:** fasting stretches of 6 hours or more that start in range, stay within 1.7 mmol/L and never go low. In all 18 of them AAPS delivered more basal than the schedule to hold glucose there.
- **Carb ratio:** clean meals, judged by where glucose is 4 hours later.
- **ISF:** boluses at 8 mmol/L or higher with no carbs 3 hours before or 4 hours after. There are only 5, so ISF stays as it is until a few clean corrections can test it.
- **Targets:** each low, with what came before it. Of 178 lows, 88 came within 2 hours of a meal and its bolus.

The site also covers the loop settings the profile proposals don't: autosens limits (set to 0.1 to 3, against the default 0.7 to 1.2), SMB and UAM, max IOB, max basal and extended carbs. The order of the pages is the order to try the changes in: lows first, then basal, then the rest. The site is built into `site/`, which is git-ignored because it holds health data, and served on localhost only.

To run it on the latest data:

```bash
uv run aapsml download      # fetch new data from Nightscout
uv run aapsml tables        # rebuild the tables
uv run aapsml site --serve  # build the site and serve it; Ctrl+C stops the server
```

Then open http://127.0.0.1:8000. `uv run aapsml site` without `--serve` only rebuilds the pages, into `site/`.

The site judges the settings active now only against the data since the last settings change, because data collected under other settings describes a different setup. Until the newest period has 2 days of data, the site keeps showing the period before it, with the profile active then, and says so on the overview. AAPS uploads every profile switch with the whole profile, so the site finds profile changes by itself. Preferences come from three places: AAPS's configuration snapshot (algorithm, autosens limits, smoothing), each loop run's log (whether SMBs were allowed), and the AAPS fork's `PREFS` line (max IOB, max basal, the SMB and UAM switches, SMB minutes), since stock AAPS uploads none of the latter. A new preference value counts once it has held for an hour, and edits within an hour of each other count as one change. A setting whose blocks lack evidence since the change shows "wait for data" instead of a recommendation, and a target judged "within the limit" waits for the 14 days the time-in-range consensus asks for. Proposed values are multiples of the pump's step (0.05 U/h for basal), since the pod rounds anything else.

The History tab has one row per period between changes, with what changed and that period's time in range, below and above range and mean glucose, and below it the details of each change: the values before, what the rules recommend from the data before it, and what they were set to. Each setting's tab lists the changes to that setting the same way. The Statistics tab shows the whole data set for any date range (presets from the last week to all time, or from and to dates): headline figures against the consensus targets (time in each range, mean, GMI, CV, lows per day, insulin and carbs per day), time in ranges, daily time in range, insulin, carbs and autosens over time with settings changes marked, the ambulatory glucose profile, a weekday-by-hour map of lows and highs, what the loop did against the schedule hour by hour, and the average glucose curve after meals by mealtime. The page embeds every reading compactly and the browser works out each chart for the selected range. Every change also links to the site as it was just before it, so the pages a decision was made from can be read again: each build saves the data behind its pages as a small gzipped snapshot in `data/site_snapshots/`, only the last one before each change and the newest are kept, and `past/<change>/` is rendered from them with the same templates. A change from before snapshots existed gets a reconstruction, built once from the data available before it with the current rules, and the archived pages say so.

Each build also writes `review.json` for the AAPS app: whether a review is due (a setting to change now, and the current settings have at least 2 days of data), every setting with its status and reason, and for a profile setting to change now the complete new schedule in the profile's units, for AAPS's own profile-switch screen to show and the user to confirm.

#### On the Nightscout VM

The review also runs every 6 hours on the Nightscout VM, so the app can read it with the PC off. It fits the free-tier e2-micro: without the optional PyTorch the environment is about 380 MB, the job needs about 550 MB at its peak, and it runs at the lowest priority with a memory ceiling, so Nightscout and MongoDB keep priority. To install or update it:

```bash
bash deploy/package.sh   # build/aapsreview/: the source, requirements pinned from uv.lock, the units and nginx snippet
```

Copy `build/aapsreview/` to the VM (`gcloud compute scp --recurse build/aapsreview gcns-vm:/home/<user>/`) and run `sudo bash /home/<user>/aapsreview/install.sh` there, with the same `<user>` as the copy: the browser SSH may sign in as a different user. It creates the `aapsreview` user, reuses the connector's read-only Nightscout token, installs a systemd timer that runs it every 6 hours and serves the site at `/review/` behind a password, which the first install creates and prints once. Each run also writes the query tables (below) to `/var/lib/aapsquery`, which only the Claude connector can read.

### Querying the data

`aapsml query-tables` writes the data as tables to query, into `data/query/`, with a `schema.json` that describes every column:

| Table | One row per |
|---|---|
| `meals` | sitting (carb entries less than 30 minutes apart), with every bolus timed against the first carbs (negative minutes are a pre-bolus), the bolus pattern ("pre-bolus", "at the meal", "after the meal", "+ later bolus"), AAPS's extra insulin, glucose over the next 4 hours, and the profile in force |
| `lows`, `corrections`, `fasting` | the cases the tuning site judges settings by |
| `days` | local day: glucose figures, insulin by kind, carbs |
| `settings` | period between settings changes, with the profile in force; other tables refer to it by `settings_period` |
| `glucose`, `treatments`, `loops`, `basal` | reading, treatment, loop run, minute |

`uv run aapsml query "SELECT bolus_timing, count(*), avg(change_4h) FROM meals WHERE carbs_g > 120 GROUP BY 1"` answers questions locally with DuckDB. The tables are loaded into memory and DuckDB's access to files, the network and its own settings is switched off, so a query can only read them.

On the VM the review writes them every 6 hours, and the Claude connector (`aaps_connector`) offers three read-only tools on them: `describe_data` (the tables and columns), `query_data` (one SELECT, at most 500 rows, 20 seconds) and `get_meal_outcomes` (meals filtered by size, grouped by bolus timing, with each meal). Claude can then answer questions over all the data, such as how meals over 120 g went with each bolus timing.

### The learned model as a controller, in shadow

`aapsml shadow` asks what the learned model would have done in each of the 5,696 test-period loop runs. It applies oref's own rules to the learned forecast instead of oref's curves: a zero temp when the 10th-percentile forecast within 60 minutes falls below oref's safety threshold, otherwise insulin required from the 120-minute forecast and the effective ISF, as a 30-minute temp basal within a 4 U/h maximum and no basal above the schedule beyond 8 U of IOB (both AAPS's own limits).

A fallback layer hands each decision back to oref, and records why, when the latest reading is over 10 minutes old, the CGM history has gaps, a forecast is outside 2.2–22.2 mmol/L, or the model's own 30-minute forecasts were off by more than 2 mmol/L on average over the last 6 hours. Setting `controller: oref` in `config/dosing/shadow.yaml` hands back every decision.

- The learned controller decided 97.9% of the loop runs; 1.9% fell back because recent forecasts were too inaccurate, 0.2% because there were too few to judge.
- It set the same temp basal as oref (within 0.25 U/h) 28% of the time, and more insulin on average (0.82 vs 0.59 U/h).
- In the 60 minutes before a low it lowered basal about as often as oref (67% vs 69% of moments). In the 2 hours before a high it raised basal more than twice as often (51% vs 21%).

![Shadow dosing](docs/figures/18_shadow_dosing.png)

The controller also suggests SMBs by oref's own sizing rules: half the insulin the learned forecast says is needed, at most 30 minutes of scheduled basal, never past max IOB, rounded down to the pod's 0.05 U step. An SMB adds insulin faster than a temp basal can take it back, so it is guarded more strictly. With the low guard alone, the controller would have given an SMB in 22% of the moments in the hour before a real low. Requiring the cautious 30- and 60-minute forecasts to stay at least 0.5 mmol/L above target removed all of those, and it still suggests an SMB in 10% of decisions (0.18 U on average).

This is a comparison, not evidence of safety. The model learned from closed-loop data, so it predicts glucose given that AAPS keeps dosing as it did; it cannot say what glucose would do under different doses.

`aapsml export-model` writes the controller's models, trained on all the data, as plain JSON trees (`data/model/learned_model.json`), with 200 real rows and their expected forecasts and decisions (`golden_vectors.json`). A tree walk over the JSON reproduces scikit-learn's predictions exactly. These files are the contract for running the same controller inside AAPS, in shadow first, so its decisions can be judged on data it has not seen.

The AAPS side is a fork of AAPS 3.4.2.6 with one extra component, `LearnedShadow`, behind a preference that is off by default. On every SMB loop run, after oref has decided, it rebuilds the model's inputs from the phone's own data, runs the exported models and the same controller, and adds one line to oref's reason text, for example `LEARNED v1 model=… forecast_30=7.20 … rate=1.20 oref=0.80 used=learned fb=none mae=0.85 n=24`. It never changes oref's rate, duration or SMB. Kotlin tests check the port against the golden vectors: the forecasts and decisions for 200 real loop runs and the inputs for 50 of them match Python to within 1e-9. AAPS uploads the reason text with each loop run, and `aapsml tables` reads the line into `learned_*` columns of the loop table. The phone also writes every model input, at full precision, into the loop's console log, which is uploaded too; `aapsml live` builds the same inputs from Nightscout and lists any input that differs, so a difference in how the phone reads its data shows up by name. A third line, `PREFS v1 …`, records the preferences oref ran with: the max IOB and max basal set in the preferences (`max_iob_setting`, `max_basal_setting`) next to the limits after AAPS's constraints, which follow the scheduled basal through the day, and the SMB and UAM switches. The tuning site tracks preference changes from it.

The fork also shows the settings review. Under OpenAPS SMB → Settings review it takes the review site's address, user and password. Once a day it reads `review.json`; when a change is due, and at most every two weeks, a notification opens the review screen: every setting with its status, value now, recommendation and reason, and a link to its page of the site. For a profile setting to change now, "Review and apply" copies the active profile into a new local profile with the review's values, lists every block that changes and switches to it only after confirmation. It refuses when the profile no longer holds the values the review was made for, when a value is not a positive number, or when a block would move more than the site's 20% cap. Profile switches made this way carry a note beginning "Settings review:", which the History tab lists; "Not now" only closes the review and records nothing, since nothing changed.

### What this shows

1. **oref is a dosing model, not a forecaster.** Its forecast is no better than "glucose stays where it is", it runs about 0.8 mmol/L low on average, and its curves are clipped at 2.2 and 22.3 mmol/L. That is by design: it errs towards predicting lows so it doses safely.
2. **A learned model cuts forecast error by 23–35%, and does so in every test week.** Most of the gain comes from CGM history alone.
3. **Lows need their own model.** A dedicated classifier warns more precisely than AAPS overall, but predicting the *start* of a low is still hard, and AAPS's caution is a strong baseline there.
4. **Carb entries used for fat/protein coverage are where oref fails hardest**, staying about 2 mmol/L too low for hours. Recording fat and protein is the most likely way to fix it.
5. **The profile is too weak for the need, and AAPS has been compensating.** Basal and autosens point the same way, and SMBs have been off the whole time. Lows come first, though: the target goes up before anything adds insulin, and carb ratios only get stronger where meals did not end low.
6. **A learned controller would act earlier on rises but not differently before lows**, in shadow. Whether that would help can't be read from closed-loop data.

Reproduce everything with `uv run aapsml retrain`. Summary results are in `reports/`.

## Rights and use

Copyright © 2026 Anders Henriksen. All rights reserved. The code is published to show my work, not as open source: no licence is granted to copy, modify, distribute or sell it. Get in touch if you would like to use part of it.

This is a personal research project, not a medical device. Nothing in it is advice on insulin dosing or diabetes treatment, and none of it should be used to make treatment decisions.
