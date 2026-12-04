# AAPS glucose prediction: background notes

Setup: AAPS (AndroidAPS) with Omnipod Dash and Dexcom G7.

## How AAPS predicts BG

AAPS runs the OpenAPS oref algorithm (`determine-basal`) about every 5 minutes, on each new CGM reading. It does not train a model. It projects BG forward with a physiological model built from your profile (ISF, carb ratio, basal, insulin curve/DIA) and the current insulin and carbs on board.

Inputs:
- **delta / short_avgdelta / long_avgdelta**: BG rate of change over roughly 5, 15 and 40 minutes.
- **BGI**: the BG change insulin activity alone should cause right now (insulin activity × ISF).
- **deviation**: observed change minus BGI. Positive deviations are read as carb absorption or other unexplained rises.

Four prediction curves, in 5-minute steps up to about 4 hours:

| Curve | Assumption |
|---|---|
| IOB | Insulin only. The current deviation decays linearly to 0 over 60 min. |
| COB | IOB plus a triangular carb-impact curve that absorbs the remaining COB. Initial absorption is about 3 h for ≤60 g, and COB is capped at 90 g. |
| UAM | Unannounced meal. Deviations continue their recent trend down to 0, or peak now and decline at 1/3 the rise rate if still rising. |
| ZT | Zero temp from now on, insulin only, no deviations. This is the worst-case guard. |

Dosing: minPredBG blends these curves (IOB, UAM/ZT, and COB weighted by the fraction of carbs left). Then insulinReq = (minPredBG − target)/ISF, and SMB delivers about half of it per loop. A safety threshold of min_bg − 0.5·(min_bg − 2.2) mmol/L (oref works internally in mg/dL: min_bg − 0.5·(min_bg − 40)) forces a zero temp if any curve drops below it.

What this means for the project:
- The baseline to beat is the per-loop `predBGs` arrays (IOB/COB/UAM/ZT), plus `eventualBG`. AAPS uploads these to Nightscout in `devicestatus` (`openaps.suggested.predBGs`), so the baseline comes alongside the CGM data.
- The baseline is a hand-tuned linear model with fixed decay shapes. It has no learned patterns (time of day, exercise, sensor noise, individual carb absorption). That is where ML could win, most likely at 30–60 min horizons.
- Fair comparison: predict at the same timestamps from the same information (CGM history, IOB/COB, boluses, carbs, temp basals). Score RMSE/MAE at 30/60/90 min, plus a clinically weighted metric such as the Clarke/Parkes error grid. Low-BG errors matter most.

## Data (synced 2026-11-14)

| Table | Rows | Range (UTC) |
|---|---|---|
| CGM (Dexcom G7 via AAPS) | 20,352 | 2026-09-04 → 11-14 |
| Treatments | 9,012 | 2026-08-28 → 11-14 |
| AAPS loop runs with `predBGs` | 19,213 | 2026-09-05 → 11-14 |
| Profiles | 2 | |

- **The full forecast history was backfilled.** The current AAPS source keeps only 2 days of device status (`DEVICE_STATUS_KEEP_DAYS = 2`), but the installed version evidently kept it all, so every loop since 2026-09-05 is in Nightscout. The phone's `APSResult` table, which has no export, isn't needed.
- **Treatments:** 7,235 temp basals (covering 93% of the time), 459 boluses, 520 carb entries, 280 temporary targets. There are no SMBs: AAPS doses only through temp basals.
- **Profile:** "Fiasp" at 100% throughout, re-applied on 2026-10-25, with DIA 5 h and a scheduled basal of 0.4–0.5 U/h (10.4 U/day). Delivered basal averages 18.5 U/day.
- **Time zones:** the profile timezone is Africa/Cairo until 2026-10-25, then Europe/Brussels. devicestatus `utcOffset` is always 0, so local time for features comes from the profile timezone. *Open question:* was the phone really on Egypt time (UTC+3) in Sep–Oct, or set wrong?
- **Upload hiccup:** NSClientV3 stalled once ("RUN already running") and resumed after restarting the sync. If uploads stop, restart NSClientV3 and set AAPS battery use to Unrestricted.
- **Loop curves:** IOB and ZT are always present; UAM appears in 2/3 of loops and COB in 1/3. Curves are cut short when they stop being informative, so fewer forecasts exist at 90–120 min.

All glucose values in this project are in mmol/L (Nightscout's mg/dL ÷ 18.0, converted in `lib/data/tables.py`). Low means below 3.9 mmol/L, high means above 10.0.

**Glucose over the 10 weeks:** mean 6.8 mmol/L, 84.4% in range (3.9–10.0), 6.1% below 3.9, 1.3% below 3.0, 9.5% above 10.0.

## Findings (test period 2026-10-24 → 11-14, models trained 09-05 → 10-24)

- **AAPS's forecast is not accurate as a forecast.** Over all loops, the selected oref curve has about the same MAE as persistence at 30 min and worse at 60–120 min. It is biased low by 0.6–1.0 mmol/L, which is consistent with oref's design: it errs towards predicting lows so it doses safely.
- **Learned models cut MAE by about 30% compared with AAPS** at every horizon (60 min: 1.39 vs 2.06 mmol/L). CGM history alone gets most of the gain (ridge 1.46). Insulin, carbs and AAPS state add a little more (gbm_full 1.39). Adding AAPS's own forecast as a feature (gbm_hybrid) adds nothing.
- **Lows are where every method fails.** The learned models are nearly unbiased, but they almost never forecast a low beyond 30 min. AAPS catches 64% of lows at 60 min, but 84% of its low warnings are false. Up-weighting low targets in training helps only slightly (60-min MAE below 3.9 mmol/L: about 2.6 → 2.5).
- **Low-glucose classifier** (`aapsml lows`): ROC AUC matches AAPS's own warning, and PR AUC is clearly higher (0.78 vs 0.63 at 30 min). The gain comes mostly from lows already under way. For new lows ("not low now"), the classifier is a little better at 30 min and level at 60 min.
- **Quantile forecasts:** raw quantile GBM under-covers badly (10–90 range holds about 57% of outcomes). Conformal calibration on the last 20% of the training period lifts this to 73–77%. The rest of the gap is drift between the training and test weeks.
- **Sequence models** (`aapsml sequence`, GRU and TCN over 3 h of 5-min steps): about level with gradient boosting, slightly better at 60–120 min (1.38 vs 1.40 mmol/L at 60 min) and slightly worse at 30 min and in lows. More data is the most likely way to separate them.
- **Walk-forward** (`aapsml walkforward`, 7 weekly folds with an expanding training window): gbm_full beats AAPS in 7/7 weeks at every horizon (60 min: 1.30 vs 1.88 mmol/L). The single split's test weeks (24 Oct – 14 Nov) were harder than average.
- **Onset classifier** (trained only where lag_0 >= 3.9): about the same average PR AUC as the all-origins classifier for new lows (0.53 vs 0.46 for AAPS at 30 min, 0.45 vs 0.41 at 60 min). It beats AAPS in 6/7 weeks at 30 min and 4/7 at 60 min.
- **Carb episodes** (`aapsml carbs`): AAPS labels carbs only by size (< 12 g = "Carb Correction"). Episodes grouped by entry pattern show that series of 3+ entries (median 148 g over 2.2 h with 12 U), which include fat/protein coverage, are where AAPS is most biased: about −2 mmol/L at 60 min for 1–4 h after the start. After small unbolused entries, glucose rises faster in the first hour than AAPS and persistence expect.
- **Sensor artifacts:** 63 CGM values (0.3%) were below the G7's 39 mg/dL reporting floor, in flat runs followed by impossible jumps (e.g. 25 mg/dL for 45 min, then 150 within 35 min). `lib/data/tables.py` drops them. That shifted results slightly (walk-forward 60-min MAE 1.305 → 1.297), and the onset classifier now beats AAPS in 6/7 weeks at 30 min and 4/7 at 60 min. *Open question:* what caused them (compression lows, warm-up, or AAPS's G7 source)?
- **Figures:** `aapsml figures` writes 18 figures, light to docs/figures/ and dark to docs/figures/dark/, from the latest reports. Titles are computed from the data, so they stay true after each retrain.
- **Automation:** the weekly scheduled sync now also runs `aapsml retrain`, refreshes the figures and appends headline metrics to `reports/history.csv`.
- **Carb-episode features (ablation):** episode-so-far features (entries, grams, bolus, hours since start and since last entry, all causal) did not help. Walk-forward 60-min MAE went 1.305 → 1.324 (worse in 5/7 weeks), 120-min 1.618 → 1.608, onset PR AUC at 60 min 0.455 → 0.467, and error after series episodes was unchanged (1.99). They are off by default (`episodes=False`; `aapsml walkforward --episode-features` reruns the ablation).
- **Settings review** (`aapsml settings`): fasting delivered basal is 1.7–3.0× the schedule in every block and autosens' median is 1.45, so basal +11 to 20% (the per-round cap, rounded down to the pump's 0.05 U/h steps). ISF: the carb-free regression (3.10) and autosens (1.72) disagree in direction, which is closed-loop confounding (AAPS doses when high, and highs often fall on their own), so no change. Carb ratio from clean meals, counting extra basal against the fasting delivered rate rather than the schedule: 08–12 10 → 9.3; 12–23 estimate 8.8 but held, because 7 of 22 meals ended low against 3 high. Low target 5.8 → 6.3 (5.8% below 3.9). SMBs were blocked (`!microBolusAllowed`) in every loop.
- **Shadow dosing** (`aapsml shadow`): oref's rules applied to the learned forecast (p10 guard at 30/60 min, insulin required from the 120-min forecast, 30-min temps, max basal 4 U/h, max IOB 8 U) with fallback to oref's own decision. Over 5,696 test loops: learned decides 97.9%, agrees with oref within 0.25 U/h 28%, before lows lowers basal as often as oref (67% vs 69%), before highs raises it twice as often (51% vs 21%). Forecasts are conditional on AAPS's dosing, so this is a comparison, not a policy.
- **Tuning website** (`aapsml site --serve`): one page per setting with rule, sources, confidence and cases. AAPS 3.4.2.6; autosens limits 0.1–3 (default 0.7–1.2), maxSafeBasal 4, max IOB 8, DIA 7 h in the profile. Basal tests: 18 steady fasting stretches ≥ 6 h, all needed more than the schedule. 178 lows, 88 within 2 h of a meal bolus; autosens at low starts 1.07 (overall 1.45), so autosens is not what drives the lows. Only 5 clean corrections, so ISF stays.
- **Model export** (`aapsml export-model`): JSON trees plus 200 golden rows; the reference tree walk matches `predict` exactly. Next: an AAPS 3.4.2.x fork with a shadow plugin that runs the same controller on the phone and writes its decision into the loop's reason text.
- **Next ideas:** record fat and protein (or a simple high-fat flag) when entering carbs, since that is what the models are missing for the long rises; a GRU/TCN walk-forward when there is more data; a check of whether oref's errors after series episodes depend on episode size or time of day; and rerunning the episode ablation once months of data exist.

## Data sources

- **Nightscout** (best): REST API for `entries` (CGM, 5 min), `treatments` (boluses, SMBs, carbs, temp basals, profile switches) and `devicestatus` (IOB, COB, predictions). AAPS uploads with NSClientV3 and needs Nightscout ≥ 15. Read access needs a `readable` token, never the admin API_SECRET.
- **AAPS on the phone**: Maintenance offers an encrypted settings export and "Export User Entries to Excel (csv)" (last 90 days of user actions). There is no database export. Never use "Reset APS results" or "Reset Databases".
- **Dexcom Clarity**: CSV export of CGM only. Useful if Nightscout has gaps.

Docs: https://androidaps.readthedocs.io/en/latest/ and https://openaps.readthedocs.io/en/latest/docs/While%20You%20Wait%20For%20Gear/Understand-determine-basal.html

## Nightscout hosting

Nightscout 15 runs on a Google Cloud free-tier e2-micro VM, set up with the [Google Cloud Nightscout guide](https://google-cloud-nightscout.github.io/), with a FreeDNS hostname and a Let's Encrypt certificate. AAPS uploads with NSClientV3 using an `admin` token. Analysis uses a separate `readable` token stored in `.env`. Server specifics (address, VM, project) are kept in the git-ignored `HOSTING.local.md`.
