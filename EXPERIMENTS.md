# Physics-redesign experiments

Branch `physics-redesign`. Goal: 10-day differential forecasts that are as
accurate as possible (MAE by horizon) and physically realistic by
construction, not by clamps applied afterwards. The live September 2026 model
is the baseline; nothing here touches `main`, `docs/`, `.github/` or the live
model files.

## Summary

**Recommendation: replace the September model with the physics hybrid
(`hybrid_c1_ps`, five seeds averaged).** Not deployed; see Deployment notes.

On the frozen test window (weekly starts, Nov 2024 – Jan 2026, observed
rain), against the live September model:

- **MAE falls by 36–44%:** 0.048 → 0.031 m (Isis), 0.066 → 0.040 m (Godstow),
  0.107 → 0.060 m (Wallingford).
- **Winter MAE falls by 39–46%.**
- **Right flag colour:** 83% → 89% of forecast hours at Isis, 87% → 92% at
  Godstow. Two or more colours wrong: 4.9% → 2.4% at Isis.
- **The two problems asked about are gone by construction:**
  - Dry-weather climbs of > 1 cm: 16–44% of forecasts → 0–2%. The 2% is one
    Godstow forecast draining rain from earlier in the week.
  - Kinks: the sharpest falls from 13–14 to 0.6–1.3 mm/h², and direction
    reversals from 5–7 to under 1 per forecast.
- **More rain never lowers the forecast** (live: 5–7% of hours at Isis and
  Godstow).
- **Recessions now fall as fast as the real river does,** instead of being
  clamped to 3 in/day.

Where it doesn't win: the first 24 h at Wallingford (0.0267 vs 0.0256 m).

The fixed LSTM (candidate A) is more accurate than the live model and has the
best first-day MAE. But without structural constraints it still climbs in dry
weather and wiggles, and every attempt to train realism into it with
penalties collapsed it to a flat forecast.

## How to reproduce

```bash
python evaluate_candidates.py all --window val  --candidates persistence,sept_full,sept_raw
python evaluate_candidates.py all --window test --candidates sept_full,redesign:<name>
python train_physics_models.py hybrid all --name <name> [--cfg '{"epochs": 25}']
```

Per-start rows and trajectories land in `figures/eval/`; the summary table
for each window is `figures/eval/summary_{window}.csv`.

## Evaluation (step 1)

`src/flag_predictor/evaluation.py`, driven by `evaluate_candidates.py`.

- **Windows.** `test`: weekly starts 2024-11-01 → 2026-01-05 (the frozen May/June/Sept
  window, 57 Isis / 58 Godstow / 58 Wallingford starts with >200 observed hours).
  `val`: weekly starts through 2023 (validation year). Model choices are
  made on `val`; `test` is reported at the end.
- **Accuracy.** MAE over hours 1–240, 1–24, 25–72, 73–240, bias, winter-only MAE.
- **Production-like inputs.** Rain is the observed rain ("clairvoyant"), as in all
  earlier backtests, but stage 2 of the September model gets stage-1
  *predicted* Farmoor flow, never observed future flow.
- **Realism, on each candidate's raw output:**
  - `dry_climb_cm`: total climb (cm) during forecast hours with < 2 mm
    mean-station rain in the preceding 72 h (observed past + forecast).
    `dry_climb_any` is the share of forecasts climbing > 1 cm while dry.
    The 72 h / 2 mm rule comes from the data: the rain → dD/dt cross-correlation
    peaks at 6 h and stays above a quarter of its peak out to 48–60 h at all
    three locations.
  - `roughness_mm` (mean |second difference|, mm/h²), `max_kink_mm`,
    `reversals` (direction changes per forecast).
  - `recession_viol_frac`: share of hours whose next-24 h fall beats
    3 in/day by > 10%, next to `obs_recession_frac` for the observed river over
    the same windows.
- **Rain-scaling test.** Rerun each start with future rain × 0, 0.5, 1, 1.5.
  `mono_viol_frac`: share of hours where more rain gives a forecast > 5 mm
  lower. `zero_rain_late_climb_cm`: with no future rain, the largest climb
  after hour 72 (water already in transit should have arrived by then).
- **Robustness.** Four perturbed-rain runs per start (±12/24 h timing shifts
  and 6-hourly lognormal noise, σ = 0.6), reported as `mae_perturbed`.

## Data findings

These affect every earlier model, not only the September one.

1. **Rain vanishes during differential gaps.** The merged frame is built by an
   inner join on the differential, so hours without a differential reading have
   no rain or flow either. That's 14% of hours at Isis and 67% of 2019. The
   September trainer then splices across these gaps as if the hours were
   contiguous, so some 10-day targets are misaligned.
2. **Rain is undercounted where the differential is hourly.** The differential
   is recorded hourly in 2017–2018 (Isis) and 2017–2019 (Godstow), and
   15-minutely afterwards. The inner join keeps only the rain reading that
   lands on the hour, so those years train on about a quarter of the real rain.
   Over the common hours, the old frame has 16–23% less rain than the gauges.
3. **The differential is a staircase.** At Isis it moves in abrupt
   5–10 cm steps with flat stretches between, while Farmoor flow is smooth
   (sluice/weir operation). Hour-to-hour noise is about 3 mm median, and 1% of
   hours move more than 4.5 cm. Some "kinks" and "rises without rain" in the
   observations are these steps, which no model can time. A realistic
   forecast is a smooth curve through them.
4. **The 3 in/day recession rule is not a hard physical limit for these
   gauges.** The observed differential falls faster than 7.6 cm in 24 h in
   4.4% (Isis), 5.4% (Godstow) and 11.5% (Wallingford) of all hours, and in
   18–30% of hours when D > 0.4 m. A hard clamp holds recessions up.
5. **Differential tracks Farmoor flow closely** (Pearson 0.955 / 0.980 / 0.974,
   Spearman 0.91 / 0.95 / 0.98 for Isis / Godstow / Wallingford). This is the
   basis for the rating-curve redesign.
6. **About 3% of sizeable rises (> 10 cm / 24 h) have < 2 mm of catchment rain
   in the previous 10 days.** They are almost certainly weir operations or
   gauge artefacts, and they teach a model that dry-weather rises happen.

Fixes in the new data path (`load_merged`, `physics_data.py`):

- Rain and flow come from the full gauge records on a continuous hourly grid.
- A station that isn't reporting stays missing rather than zero.
- The differential keeps its gaps.
- Gaps of up to 24 h are interpolated for the encoder only, never beyond t0.
- Missing target hours are masked in the loss.

## Step 2: diagnosis of the September model

The September model was run four ways on the test window, all with stage-1
predicted flow:

- `sept_full`: live (clamps plus flow hold).
- `sept_recession`: recession clamp only.
- `sept_off_blend`: no clamps, but Farmoor flow still held at its last value
  until 2 mm of rain.
- `sept_raw`: no clamps and no flow hold.

Table: `figures/eval/summary_test.csv`.

| test window | Isis full / raw | Godstow full / raw | Wallingford full / raw |
|---|---|---|---|
| MAE (m) | 0.0484 / 0.0459 | 0.0662 / 0.0589 | 0.1068 / 0.1075 |
| MAE 1–24 h | 0.0174 / 0.0193 | 0.0210 / 0.0258 | 0.0256 / 0.0268 |
| bias (m) | +0.017 / +0.010 | +0.010 / −0.007 | +0.030 / +0.010 |
| climbs > 1 cm while dry | 44% / 54% | 22% / 32% | 16% / 52% |
| max kink (mm/h²) | 13.2 / 19.5 | 12.8 / 19.6 | 14.3 / 23.2 |
| reversals per forecast | 7.2 / 7.9 | 5.3 / 6.7 | 5.8 / 7.7 |
| more rain → lower forecast | 5.3% / 0.1% | 6.6% / 0.0% | 0.4% / 0.0% |
| 24 h falls > 3 in/day (observed: 5.3 / 6.0 / 11.4%) | 0% / 2.3% | 0% / 3.0% | 0% / 4.5% |

Where the problems come from:

1. **Kinks and jitter mostly come from the LSTM itself; the clamps only trim
   them.** With clamps off, the kinks are sharper and more frequent.
   - Two-thirds to three-quarters of kinks over 5 mm/h² fall after hour 27,
     spread over the forecast: the free-running decoder wiggling as it
     follows hourly rain.
   - The next-biggest group is in hours 1–3. The raw model jumps 7–13 mm
     (median) in its first hour. In the live forecast that first step sits
     at exactly 3.2 mm, the recession clamp's hourly limit, so the clamp is
     hiding a start jump rather than fixing it.
   - The 24 h plateau-pin release adds a few kinks at hours 23–26.
2. **Dry-weather climbs are learned, not a clamp artefact.** The raw model
   climbs more than 1 cm in dry weather in 32–54% of forecasts. The clamps
   reduce this but don't remove it. Contributing causes:
   - Stage 2 is trained on the observed future Farmoor flow, so it learns to
     follow flow. At forecast time it gets stage 1's prediction instead.
   - The dry-weather loss terms look only at rain in the same hour. So they
     also penalise water still arriving days after a storm, blurring the
     link between rain and rises.
   - The training data undercounts rain in 2017–2019 and loses it during
     gaps (see Data findings), and contains weir-operation rises with no rain.
3. **Rain non-monotonicity is caused by the Farmoor flow hold.** With no rain,
   forecast flow is frozen at its last value. A little rain blends it toward
   stage 1's (usually receding) forecast, so a little rain lowers the forecast.
   Without the hold (`sept_raw`) it essentially never happens (0–0.1%); with
   the hold it happens in 5–11% of hours.
4. **The clamps cost accuracy after day one.**
   - Good: they help the first 24 h, by capping the start jump.
   - Bad: they raise overall MAE at Isis and Godstow, raise winter MAE, and
     add an upward bias. The recession clamp allows 0% fast falls; the real
     river has them in 5–11% of hours, 18–30% at high water.
5. **Train/inference feature mismatch.** At forecast time the live code builds
   features from only the last 720 rows. The 720 h rolling rain feature can
   therefore only be computed for the final hour, and it's back-filled across
   the whole 100 h encoder window, which training never saw.
   `sept_raw_longhist` measures the effect (below).

## Other checks

- **History truncation (finding 5 in step 2) is minor.** Giving the September
  model 1,100 h of history instead of 720 h (`sept_raw_longhist`) changes test
  MAE by < 1 mm (Isis 0.0462 vs 0.0459; Godstow 0.0594 vs 0.0589).
- **September without Farmoor flow is worse at Wallingford.** The saved
  no-flow variant scores test MAE 0.139 raw, against 0.108 with flow.
- **A second test window (Feb–Sep 2026) isn't feasible.**
  - The historical differentials come from the flags.jamesonlee.com
    archive, which ends 2026-01-20.
  - The EA flood-monitoring API keeps only about four weeks of level readings
    (earliest available 2026-08-29).
  - The EA Hydrology API has one relative level series per lock, not the
    upstream and downstream stage the differential formulas use.
  - That leaves at most two forecast starts (5–17 September, dry late
    summer), too few to be worth it.

## Step 3: candidates

Model selection uses the 2023 validation year: the trainer's validation MAE
over about 1,300–1,700 windows per location (stride 4 h), plus the harness on
weekly 2023 starts for realism. The test window is only scored for the final
comparison.

### Candidate A: the two-stage LSTM, fixed properly (`lstm_v2*`)

Same September encoder features and hourly LSTM decoder, but:

- no clamps
- trained on the corrected hourly data
- mean-station rain and season as decoder inputs
- realism taught through the loss instead of clamps: dry-climb penalty on
  the 72 h / 2 mm rule, curvature penalty, paired "more rain must not lower
  the forecast" penalty

Variants:

- **`lstm_v2`** (rain only; penalty weights 2 / 0.5 / 5 plus a recession
  penalty). Collapsed to a near-flat forecast: validation MAE stuck at 0.114.
  The penalties are easiest to satisfy by predicting no change. Stopped.
- **`lstm_v2a`** (rain only, no penalties, batch 32). Learns slowly: best
  validation MAE 0.0725 at epoch 23 (Isis). Without future Farmoor flow the
  decoder has to learn the whole rain response itself.
- **`lstm_v2f` / `lstm_v2fp`.** Stage-2 decoder also gets stage-1 *predicted*
  Farmoor flow, precomputed for every training window with the September
  Farmoor model, flow hold off. `stage1_flow.py`'s batch forecast matches
  `predict_flow_hourly` exactly. This removes the train/forecast mismatch.
  `fp` adds gentle penalties (dry climb 0.5, curvature 0.05, rain
  monotonicity 1.0, no recession penalty).

### Candidate B: physically structured hybrid (`hybrid_*`)

`src/flag_predictor/models/physics_models.py`. An LSTM encoder reads the same
100 h of past features but only sets the *initial state* of a small
differentiable rainfall-runoff model:

- soil wetness
- quick / medium (3-store cascade) / slow (groundwater) stores
- a channel store

Future rain drives that model hour by hour. A learned monotonic rating curve
maps channel outflow Q to the differential, and is initialised from the
observed Farmoor-flow → D quantile map. Guaranteed by construction, with no
clamps:

- The forecast starts exactly at the observed D(t0).
- The quick/medium stores can hold at most the last 24 h / 168 h of rain, and
  groundwater starts at or below the current outflow. So with no recent and
  no future rain, Q and D can only hold or fall.
- More rain never lowers the forecast.
- Trajectories are reservoir-smooth.

Variants (validation MAE from the trainer, Isis / Godstow / Wallingford):

| name | change | Isis | Godstow | Wallingford |
|---|---|---|---|---|
| `hybrid_v1` | baseline structure | 0.0524 | 0.0533 | 0.0758 |
| `hybrid_ema` | + EMA of weights (0.995) | 0.0542 | 0.0530 | 0.0761 |
| `hybrid_ps` | + EMA, encoder also modulates k_quick, k_medium, β and the runoff split per forecast | 0.0527 | 0.0499 | 0.0724 |
| `hybrid_aux` | + EMA, latent Q pulled toward observed Farmoor flow (weight 0.02) | 0.0579 | 0.0538 | 0.0742 |
| `hybrid_h128` | + EMA, encoder 128 hidden, dropout 0.3 | 0.0540 | 0.0519 | 0.0743 |
| `hybrid_c1` | C1 (smooth) rating curve | 0.0508 | 0.0513 | 0.0748 |
| `hybrid_c1_st` | + learned rain-gauge weights | 0.0516 | 0.0547 | 0.0715 |
| `hybrid_c1_ps` | C1 curve + per-forecast parameters (no EMA) | **0.0506** | 0.0506 | **0.0719** |
| `hybrid_c1_ps_st` | + gauge weights | 0.0521 | **0.0505** | **0.0719** |
| `hybrid_w` | v1 with first-day loss weights 5 / 2.5 / 1 | 0.0557 | 0.0520 | 0.0767 |
| `hybrid_v1_s1`, `_s2` | v1, seeds 1 and 2 | 0.0519, 0.0508 | 0.0547, 0.0548 | 0.0735, 0.0789 |

**Seed noise.** Three seeds of the same v1 setup span 0.0508–0.0524 (Isis),
0.0533–0.0548 (Godstow) and 0.0735–0.0789 (Wallingford). That's as large as
most differences between variants. So the final model averages several seeds,
and single-run gaps under about 2 mm (Wallingford: 5 mm) aren't read as real.

**Chosen setup: `hybrid_c1_ps`.** Best or joint best at all three locations.
Gauge weights and first-day weighting didn't give a consistent gain, so they
were left out.

**Final model: five seeds of `hybrid_c1_ps`, averaged** (`ensemble:hybrid_c1_ps+…_s4`).
Averaging keeps every structural guarantee: a mean of trajectories that start
at D(t0), never climb without water and rise with rain has the same
properties. Validation MAE of the individual seeds:

| seed | Isis | Godstow | Wallingford |
|---|---|---|---|
| 0 | 0.0506 | 0.0506 | 0.0719 |
| 1 | 0.0491 | 0.0529 | 0.0755 |
| 2 | 0.0518 | 0.0530 | 0.0724 |
| 3 | 0.0497 | 0.0501 | 0.0735 |
| 4 | 0.0503 | 0.0508 | 0.0724 |

**Training on imperfect rain** (`hybrid_c1_ps_rn`). In operation the future
rain is a forecast. This variant trains with the future rain perturbed:
6-hourly lognormal noise σ = 0.5, plus a random ±18 h timing shift.
Validation MAE with the observed rain gets worse (0.0540 / 0.0569 / 0.0747),
as expected. As a five-seed ensemble, compared with the plain five-seed
ensemble on the weekly 2023 starts (Isis / Godstow / Wallingford):

| | MAE, observed rain | MAE, perturbed rain |
|---|---|---|
| plain ensemble | **0.0423 / 0.0432 / 0.0617** | 0.0569 / **0.0619** / 0.1067 |
| noisy-rain ensemble | 0.0427 / 0.0499 / 0.0634 | **0.0543** / 0.0627 / **0.0999** |

It trades accuracy with good rain for robustness to bad rain at Isis and
Wallingford only. Kept as an option (`hybrid_c1_ps_rn*`). The right choice
depends on how wrong real rain forecasts are, which needs an archive of past
forecasts to backtest against.

Notes:

- **Piecewise-linear rating curve (v1).** A recession that sweeps log Q past a
  knot shows a visible corner, e.g. hours 80–100 and ~165 in
  `figures/eval/examples_val_isis.png`. The C1 curve (slope linear between
  knots, exact quadratic inverse) removes them. It's also more accurate at
  all three locations, so it becomes the base.
- **EMA** doesn't help on its own. **Per-forecast parameters** help relative
  to their EMA base at all three locations. **The Farmoor-flow auxiliary
  loss** helps Wallingford a little and hurts Isis. **Gauge weights** help
  Wallingford (tributaries below Farmoor) and hurt Godstow.
- **LSTM with predicted flow** (`lstm_v2f`): validation MAE 0.0543 / 0.0540 /
  0.0843 (Isis / Godstow / Wallingford), much closer to the hybrid. With the
  gentle penalties trained from scratch (`lstm_v2fp`) it collapses to the flat
  solution again (0.1143).
- **Curriculum** (`lstm_v2fc`): start from the trained `lstm_v2f`, then
  fine-tune with the gentle penalties at lr 3e-4. It still collapses to flat
  (0.1141) within the first epoch. With these loss terms the flat forecast is
  a strong attractor.
- **Candidate A on the weekly 2023 starts (Isis).**
  - Accuracy: `lstm_v2f` MAE 0.048, and the best first-day MAE of any model
    (0.0138, level with persistence).
  - Realism: still unrealistic without constraints. It climbs > 1 cm in dry
    weather in 13% of forecasts, max kink 8.3 mm/h², 8.6 reversals per
    forecast, rain non-monotonic in 0.6% of hours, and a late climb after
    removing all rain.
  - It's better than the September model on every realism measure, but far
    from the hybrid.

### What the hybrid learned

Global parameters of `hybrid_c1_ps`, seed 0. The encoder also nudges the
quick/medium time constants, β and the split per forecast.

| | Isis | Godstow | Wallingford |
|---|---|---|---|
| quick store time constant (h) | 9.0 | 10.3 | 9.0 |
| medium store time constant, ×3 in cascade (h) | 18.5 | 19.5 | 18.7 |
| groundwater time constant (h) | 475 | 448 | 335 |
| channel time constant (h) | 22 | 29 | 19 |
| runoff exponent β | 2.15 | 2.11 | 2.05 |
| soil capacity (mm) | 76 | 77 | 103 |
| evapotranspiration, winter base / midsummer extra (mm/h) | 0.012 / 0.106 | 0.007 / 0.157 | 0.012 / 0.117 |
| runoff split quick / medium / groundwater | 18 / 58 / 24% | 18 / 58 / 25% | 17 / 59 / 25% |

The three locations were trained independently yet agree closely, which
suggests the parameters are physically identifiable rather than curve-fitting.

- **Travel times.** About 2.3 days mean travel on the medium path; groundwater
  recession over 14–20 days (Farmoor flow halved over about three weeks in the
  Dec 2024 recession).
- **Evapotranspiration.** It peaks at roughly 2.6–3.8 mm/day in midsummer and
  sits around 0.2–0.3 mm/day in winter, plausible values for southern England
  that came out of rain and river data alone.

## Final results (step 3, test window)

Frozen window: weekly starts 2024-11-01 → 2026-01-05, observed rain, all
clamps off except in `sept_full`. 57 / 60 / 61 starts at Isis / Godstow /
Wallingford. `figures/eval/summary_test.csv` has every column.

### Accuracy (MAE, m)

| | Isis | Godstow | Wallingford |
|---|---|---|---|
| Persistence | 0.0863 | 0.1125 | 0.1847 |
| September, live (clamped) | 0.0484 | 0.0662 | 0.1068 |
| September, raw output | 0.0459 | 0.0589 | 0.1075 |
| A: LSTM + predicted flow (`lstm_v2f`) | 0.0420 | 0.0423 | 0.0664 |
| B: hybrid, first version (`hybrid_v1`) | 0.0358 | 0.0416 | 0.0651 |
| B: hybrid, final setup, one seed (`hybrid_c1_ps`) | 0.0310 | 0.0431 | 0.0635 |
| **B: hybrid, final setup, 5 seeds averaged** | **0.0312** | **0.0404** | **0.0599** |

MAE by lead time, live September vs final hybrid:

| | Isis | Godstow | Wallingford |
|---|---|---|---|
| 1–24 h | 0.0174 → **0.0146** | 0.0210 → **0.0170** | **0.0256** → 0.0267 |
| 25–72 h | 0.0303 → **0.0261** | 0.0429 → **0.0253** | 0.0612 → **0.0449** |
| 73–240 h | 0.0582 → **0.0351** | 0.0794 → **0.0481** | 0.1313 → **0.0690** |
| winter only | 0.0936 → **0.0575** | 0.1154 → **0.0624** | 0.1883 → **0.1063** |
| with perturbed rain | 0.0569 → **0.0401** | 0.0778 → **0.0558** | 0.1266 → **0.0799** |
| bias | +0.017 → +0.008 | +0.010 → +0.005 | +0.030 → +0.017 |

On the first day, the LSTM (0.0117 / 0.0183 / 0.0202) and persistence (0.0146
at Isis) are the ones to beat. The hybrid matches persistence at Isis and
beats it at Godstow and Wallingford.

### Realism (on each model's raw output)

| | live September | final hybrid | LSTM (A) |
|---|---|---|---|
| forecasts climbing > 1 cm in dry weather (I / G / W) | 44 / 22 / 16% | **0 / 2 / 0%** | 16 / 17 / 28% |
| sharpest kink (mm/h²) | 13.2 / 12.8 / 14.3 | **0.6 / 0.6 / 1.3** | 6.8 / 6.0 / 9.4 |
| direction reversals per forecast | 7.2 / 5.3 / 5.8 | **0.6 / 0.8 / 0.8** | 4.5 / 6.9 / 7.9 |
| hours where more rain gives a lower forecast | 5.3 / 6.6 / 0.4% | **0 / 0 / 0%** | 0.2 / 0 / 0.2% |
| with no future rain, climb after hour 72 (cm) | 0 / 0 / 0 (clamped) | **0 / 0 / 0** | 0.16 / 0.22 / 0.34 |
| 24 h falls > 3 in/day (observed: 5.3 / 6.0 / 11.4%) | 0 / 0 / 0% | 2.7 / 5.6 / 9.9% | 2.4 / 3.5 / 9.7% |

The hybrid's single "dry climb" at Godstow is water from rain 3–7 days before
t0 draining through the medium stores. That's physically legitimate, and the
72 h rule counts it as dry.

### Flag colour (Isis and Godstow)

Share of observed forecast hours with the right flag colour
(`flag_accuracy.py`, `figures/eval/flag_accuracy_test.csv`).

| | Isis | Isis, first day | Isis, ≥ 2 colours wrong | Godstow | Godstow, first day |
|---|---|---|---|---|---|
| Persistence | 80.0% | 95.5% | 12.7% | 80.4% | 96.6% |
| September, live | 83.3% | 93.3% | 4.9% | 87.3% | 95.1% |
| A: LSTM | 86.7% | 96.7% | 4.0% | 91.7% | 95.6% |
| **Final hybrid** | **89.0%** | **97.3%** | **2.4%** | **92.4%** | **96.6%** |

The 2023 validation year shows the same ordering (Isis 88.1% vs 79.3%;
Godstow 93.2% vs 89.0%).

### Plots

`figures/eval/examples_{test,val}_{isis,godstow,wallingford}.png`. Each shows
the three biggest storms and three driest spells in the window. Under each, the
same start is rerun with all future rain removed. The live model shows its
hour-24 plateau-release jumps (e.g. Isis 2025-01-24: 0.22 → 0.30 m with no
rain) and flatlines on its floors (Wallingford 2025-02-28 stuck at 0.92 m
while the river fell to 0.4 m). The LSTM drifts upward in dry spells. The
hybrid only recedes.

### Known weaknesses of the hybrid

- **First-day MAE at Wallingford** is 1 mm worse than the live model. The
  LSTM is better still on the first day everywhere. The staircase makes "no
  change for a few hours" hard to beat, and the hybrid always moves
  smoothly.
- **The biggest flood peaks are under-predicted** (Wallingford Jan 2025:
  1.6 vs 1.9 m), though by less than the other models.
- **More sensitive to rain-forecast error than the raw September model** in
  relative terms. With perturbed rain its MAE rises 29–38%, against 18–19%
  for September. It's still lower in absolute terms at every location.
  Training on perturbed rain (`hybrid_c1_ps_rn`) helps with bad rain at Isis
  and Wallingford but costs accuracy with good rain (Candidate B above).
- **All testing uses observed rain,** with synthetic perturbations as a proxy.
  There's no archive of past forecast rain to backtest against, beyond one
  10-day window in February 2026 that has no observed differential.

## Deployment notes (not done)

Swapping the hybrid into `generate_all_location_figures.py` needs more than
loading different weights:

1. **A continuous hourly history.** The live script builds history with the
   September merge (differential rows only), so there's a hole between the
   end of the differential archive (2026-01-20) and the start of the EA API's
   ~4-week window. The hybrid's encoder needs about 820 h of continuous rain
   (its 720 h rolling rain feature) and about 270 h of differential.
   - Rain: CI already downloads the qualified EA rain CSVs up to near-present
     (see the workflow). Building rain and flow from those plus the API, as
     `evaluation.load_merged` does, closes the gap.
   - Differential: the API's 4 weeks are enough.
2. **Ensemble prediction.** Per member, call
   `candidates.ensemble_predictor([...5 seeds...], location)` with that
   member's station rain. The past-only encoder inputs are computed once per
   start and shared across members and seeds, so 50 members × 5 seeds takes a
   few seconds per location.
3. **Weights to commit:** `models/redesign_hybrid_c1_ps*_{location}.{pt,pkl}`
   (15 weight files of about 300 kB, plus their small configs).
4. **Drop the clamps.** None of `apply_hourly_physics` / `apply_recession_limit`
   / the flow blend applies; the model doesn't use stage-1 flow at all.

---

# October 2026: continuous state, flow pre-training, model-error spread

Branch `forecast-improvements`. Three ideas from the review of the September
hybrid: (1) archive the live forecasts, (2) track the catchment state
continuously instead of inferring it from 100 h of features, (3) pre-train the
hydrology on the long Farmoor flow record. Plus a model-error spread for the
forecast band.

## Hydrology pre-trained on Farmoor flow (idea 3)

`train_continuous_models.py pretrain`. The reservoir model of the hybrid
(soil bucket → quick / 3-cascade medium / groundwater → channel), plus a small
direct-runoff share `f_direct` that ignores soil wetness, driven only by
mean-station gauge rain from 2000 and fitted to Farmoor flow (mm/h over the
1609 km² catchment) by multiple shooting (12-week chunks simulated in parallel,
each starting where the previous one ended on the previous epoch). Train:
2001 – Nov 2022 and Jan – Oct 2024; validation 2023; test from Nov 2024.

| core | ET | train NSE / log-NSE | 2023 NSE / log-NSE | test NSE / log-NSE | bias (test) |
|---|---|---|---|---|---|
| `cs_cos` | seasonal cosine | 0.90 / 0.88 | **0.92 / 0.96** | 0.91 / 0.91 | +1 % |
| `cs_pet` | k_et × ERA5 ET0 | 0.88 / 0.88 | 0.87 / 0.92 | 0.92 / 0.89 | −8 % |

A rain-only simulation reproduces Farmoor flow well, including the first
rises after the dry summer of 2025 (`figures/core_cs_cos_flow.csv.gz`). Real
ET0 (ERA5 via Open-Meteo, fetched by the one-off workflow on the
`data/era5-et` branch) did not help: the learned crop factor is ≈ 1.0 and the
fit is no better than with the seasonal cosine, so it was not used further.

Learned parameters (`cs_cos`): quick 24 h, medium 25 h ×3, groundwater 480 h,
channel 35 h, β 4.4, soil capacity 259 mm, f_direct 2 %, runoff split
quick / medium / groundwater 8 / 10 / 82 %. Fitted to *flow volume* the
catchment is groundwater-dominated (consistent with the high baseflow of the
Cotswold limestone tributaries); fitted to the *differential* the September hybrid put only
24 % through groundwater: the differential is far more sensitive to the quick
response than the volume is.

## Continuous state (idea 2)

Three ways of using the continuous simulation in the forecast, all with the
same windows, encoder features and loss as the September hybrid
(validation MAE, 2023, seed 0; September hybrid seed 0: 0.0506 / 0.0506 / 0.0719,
its five seeds span 0.0491–0.0518 / 0.0501–0.0530 / 0.0719–0.0755):

| variant | what | Isis | Godstow | Wallingford |
|---|---|---|---|---|
| `hybrid_cs_cos` | forecast starts from the simulated state (encoder only nudges it); flow-trained hydrology frozen | 0.0533 | 0.0573 | 0.0849 |
| `hybrid_cs_ft` | same, hydrology fine-tuned on the differential (re-simulated every epoch) | 0.0485 | 0.0525 | 0.0806 |
| `hybrid_cs_cap` | + quick/medium stores capped by 72 h / 336 h rain instead of 24 h / 168 h | 0.0515 | 0.0542 | – |
| `hybrid_cs_old` | starts from the simulated state, hydrology = the September hybrid's | 0.0504 | 0.0597 | 0.0845 |
| `hybrid_simfeat` | September hybrid unchanged, simulated soil wetness, flow, groundwater outflow, fast-store water and sim/observed flow ratio added as encoder inputs | **0.0476** | **0.0502** | **0.0686** |

Test window, every 6 h (MAE, m, seed 0, observed rain; `compare_batch.py`):

| | Isis | Godstow | Wallingford | autumn 2025 Isis / Godstow / Wallingford |
|---|---|---|---|---|
| September hybrid | 0.0299 | 0.0472 | 0.0659 | 0.046 / 0.073 / 0.110 |
| `hybrid_cs_ft` | 0.0379 | 0.0462 | 0.0713 | 0.080 / 0.085 / 0.098 |
| `hybrid_cs_old` | 0.0352 | 0.0498 | 0.0772 | 0.064 / 0.084 / 0.164 |
| `hybrid_simfeat` | 0.0293 | 0.0477 | 0.0629 | 0.053 / 0.078 / 0.104 |

Starting the forecast *from* the simulated state is worse than letting the
encoder infer the state, at every location on the test window. The river
itself integrates the catchment's memory: the current differential, its
recession and Farmoor flow already tell the encoder most of what the soil and
groundwater stores hold, and pinning the start to a rain-only simulation
imports the simulation's own errors (e.g. wherever gauge rain under- or
over-catches). Giving the simulation to the encoder as extra information
(`hybrid_simfeat`) is the variant that can only help, and it is level with or
slightly better than the September hybrid for seed 0.

### Five seeds of `hybrid_simfeat` against the deployed five-seed hybrid

Validation MAE of the extra seeds (Isis / Godstow / Wallingford): s1 0.0530 /
0.0555 / 0.0724, s2 0.0478 / 0.0519 / –, s3 0.0491 / 0.0536 / 0.0761,
s4 0.0507 / 0.0538 / 0.0701; seed 0 was a lucky draw. Ensembles of five,
every 6 h (`compare_batch.py`), with 95 % intervals from a paired block
bootstrap over whole weeks:

| | 2023 (validation) | Nov 2024 – Jan 2026 (test) |
|---|---|---|
| Isis | 0.0468 → 0.0456 (−2.8 %, CI −6.0 to +0.3) | 0.0298 → 0.0277 (**−7.0 %, CI −13.4 to −0.4**) |
| Godstow | 0.0481 → 0.0503 (+4.4 %, CI −3.0 to +12.5) | 0.0432 → 0.0426 (−1.3 %, CI −6.0 to +4.2) |
| Wallingford | 0.0661 → 0.0658 (−0.4 %, CI −6.5 to +6.6) | 0.0585 → 0.0588 (+0.5 %, CI −4.5 to +7.5) |

First storms after the 2025 drought (starts 20 Oct – 15 Dec 2025): Isis
0.049 → 0.042, Godstow 0.069 → 0.065, Wallingford 0.107 → 0.103.

The weekly-start harness at Isis (`evaluate_candidates.py`, realism included):

| Isis | MAE | 1–24 h | winter | perturbed rain | right flag | ≥ 2 colours off | max kink (mm/h²) |
|---|---|---|---|---|---|---|---|
| 2023: hybrid ×5 | 0.0423 | 0.0169 | 0.0486 | 0.0569 | 88.1 % | 1.8 % | 0.80 |
| 2023: simfeat ×5 | **0.0388** | **0.0155** | **0.0430** | **0.0544** | 87.7 % | **1.3 %** | 0.69 |
| test: hybrid ×5 | 0.0312 | 0.0146 | 0.0575 | 0.0401 | 89.0 % | 2.4 % | 0.61 |
| test: simfeat ×5 | **0.0281** | **0.0132** | **0.0514** | **0.0378** | **90.3 %** | **1.7 %** | 0.54 |

Same architecture, so the same structural guarantees (no dry climbs, rain
monotonicity 0 %, no late climb without rain).

**Decision (17 Oct): `hybrid_simfeat` for the Isis only** (chosen on 2023,
confirmed on the test window). **Revised 18 Oct: one model for all three
locations, so the plain hybrid runs everywhere; `hybrid_simfeat` is kept but
switched off (`SIMFEAT_MODELS = {}`).** The original reasoning, for reference: Godstow is worse on 2023 and level on test; Wallingford is
level on both, so both keep the simpler plain hybrid. Live, the Isis
simulation needs ~760 days of gauge rain; CI keeps the long EA rain CSVs and
refreshes them weekly when stale; with < 90 % coverage the Isis falls back to
the plain hybrid. Model-error library for it: `models/error_library_hybrid_simfeat_isis.npz`
(CRPS 0.0270 vs point MAE 0.0341 in cross-validation).

## Model-error spread

`build_error_library.py`. For each location, the deployed ensemble is re-run
every 6 h over 2023 and the test window (≈ 2,400–2,800 starts) with observed
rain. Each start's 240 h error trajectory is stored with six descriptors
(level, 24 h trend, log rain over the next 3 and 10 days, log rain over the
past week, season). A forecast member borrows 10 trajectories from its k
nearest past starts (weighted standardised distance; level counts double).
Whole trajectories are borrowed, so errors keep their persistence.

Cross-validation between the two periods (errors from one build bands for
the other), hybrid ×5:

| k | Isis CRPS raw / calibrated | Godstow | Wallingford | raw share in 10–90 % band |
|---|---|---|---|---|
| 40 | 0.0303 / 0.0436 | 0.0371 / 0.0460 | 0.0504 / 0.0620 | 64–67 % |
| 100 | 0.0288 / 0.0318 | 0.0351 / 0.0368 | 0.0477 / 0.0502 | 69–71 % |
| 200 | **0.0280 / 0.0288** | **0.0343 / 0.0349** | **0.0471 / 0.0479** | 72–74 % |
| 500 (Isis) | 0.0285 / 0.0288 | | | 77 % |
| 1100 (Isis) | 0.0304 / 0.0313 | | | 76 % |

Point MAE of the same starts: 0.0359 / 0.0449 / 0.0614. Conditioning helps a
little (k = 200 beats near-unconditional sampling) and the raw bands are a
little too narrow across periods, because each period alone has seen fewer
kinds of weather; a per-lead factor (1.15–1.2 at 24 h, 1.25–1.4 at 240 h),
fitted so 80 % of held-out observations fall in the 10–90 % band, is stored
with each library.

Why it matters: in the 81 archived operational forecasts (27 Sep – 17 Oct
2026, a dry spell) the observation was inside the rain-only 10–90 % spread
in 0–21 % of hours over the first three days (Isis 0–1 %), because the rain
members barely disagree in dry weather while the river still moves by a
centimetre or two (weirs, model error).

## Lock-keeper step layer (flag-change box)

Question from the site's user: if the flag is green, the river is heading up
and the forecast takes it into amber soon, the forecast should show the
*jump* (keepers move the gates mostly 08:00–16:00) instead of a smooth ramp
that crosses the line overnight.

What the 15-minute record says (steps ≥ 3 cm in 15 min, 4 cm at Wallingford,
held 2 h): 56–79 % of steps fall 08:00–14:00 UK time; their direction follows
the 24 h trend (Isis 73 % up when rising / 89 % down when falling;
Wallingford 95 % / 95 %); stretches jump within about an hour of each other.
At hourly resolution (as the live site sees it) about half of the *up*
moves at Isis and Godstow are 08:00–14:00 but only 34–40 % of observed
up-*flag-changes* fall 10:00–16:00 (rain-driven rises cross a line at any
hour), against 65–70 % of down-changes.

### Versions

1. **Rules by hand** (mockups): jump towards the smooth curve in keeper hours.
   Helped dry falls, made rises worse.
2. **Hazard given the true future** (v1): logistic hazard fitted on the
   observed record, conditioned on where the river *really* was 24 h later,
   then driven by forecast outcomes. Wrong in principle: the hazard learned
   "if the river will be 25 cm higher tomorrow, move now", and the smooth
   outcome rises early, so jumps came up to a day early. Brier worse than the
   smooth outcomes; even with the true future as input it was poor.
3. **Hazard given the forecast** (deployed): rows are (forecast start, hour
   1–72) on the training years with the hybrid's own forecasts (rain that
   fell), starting each hour from where the river really was (teacher
   forcing). Inputs: pending move to the forecast at +0/6/12/24 h, time of
   day, weekend, past 24 h trend, rain over the past day, hours since the last
   jump, forecast hour, and jumps by this / a neighbouring stretch in the 3 h
   before the start. Jump size: fitted on the pending moves plus a factor drawn
   from past jumps (median 0.8, 10–90 % 0.4–1.7: keepers often overshoot).
   Drift between jumps: ridge regression on the pending moves. Outcomes keep
   their borrowed model error smoothed over 25 h as the target, and the
   error's hour-scale wobble (minus a 5 h running median) is added back after
   stepping: without the wobble the stepped outcomes never brush a flag line
   the way the real hourly readings do, and same-day changes came out too low.

Hazard check (log loss, 2023 / test; constant rate in brackets): Isis up
0.046 (0.055) / 0.021 (0.032), Godstow up 0.089 (0.103) / 0.052 (0.069),
Wallingford up 0.040 (0.057) / 0.029 (0.043); down similar.

### Backtest (2023 and Nov 2024 – Jan 2026, starts every 3 h, rain that fell)

Out of sample for the hybrid, the step layer and the error library (errors
borrowed from the other period). A flag change counts when the new flag holds
for 3 hours.

First 48 h, cm (smooth outcomes → stepped):

| | CRPS | median MAE |
|---|---|---|
| Isis | 1.63 → **1.52** | 2.14 → **2.03** |
| Godstow | 1.97 → **1.91** | 2.62 → **2.56** |
| Wallingford | 2.54 → **2.48** | 3.31 → **3.25** |

Flag change held 3 h, Brier (smooth → stepped; none of the differences is
outside a weekly block-bootstrap 95 % interval on its own):

| | up today | down today | up by end of tomorrow | down by end of tomorrow |
|---|---|---|---|---|
| Isis | 0.0173 → 0.0160 | 0.0214 → 0.0201 | 0.0440 → 0.0428 | 0.0310 → 0.0299 |
| Godstow | 0.0109 → 0.0112 | 0.0100 → 0.0099 | 0.0324 → 0.0323 | 0.0220 → 0.0225 |

When the smooth outcomes said a rise was ≥ 30 % likely by the end of tomorrow
(Isis, 417 starts), they gave 47 % for *today* against 31 % observed; stepped
36 % (Brier 0.163 → 0.147). By the end of tomorrow: 84 % smooth, 74 % stepped,
68 % observed (0.180 → 0.160). Pooled over Isis and Godstow, both windows and
both directions, the stepped probabilities are better calibrated:

| forecast | 0.35–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|
| smooth: observed share | 0.37 | 0.52 | 0.84 |
| stepped: observed share | 0.42 | 0.65 | 0.89 |

Timing of the first change by the end of tomorrow (share of outcomes within
3 h of the real change): falls Isis 31 % → 41 %, Godstow 29 % → 40 %; rises
Isis 28 % → 31 %, Godstow 24 % → 25 %.

Neighbour / own jump in the 3 h before the start: once the forecast says the
river is moving, it adds almost nothing (hazard log loss over the first 6 h
0.0185 → 0.0184 Isis up, 0.0210 → 0.0207 Isis down, similar at Godstow; the
fitted coefficients are slightly negative). Raw counts make it look strong
(daytime: own up-jump in the next 3 h 13 % after a neighbour jumped vs 2 %
otherwise) but given a forecast rise of ≥ 5 cm it is 39 % vs 27 %, and the
forecast already carries most of that. Kept, since it costs nothing. Farmoor
flow is not used: its live feed (EA hydrology API) could not be checked for
delay from here.

What it does not fix: where the river ends up. In the two big February 2025
rises the hybrid (with the rain that fell) stopped 10–25 cm short; the step
layer puts the jump on the right morning (Isis 10 Feb: smooth crossing
08:00, stepped 11:00, real 11:30; Godstow 24 Feb: 14:00 / 11:00 / 11:15) but
jumps to the level the outcomes say.

## Official OURCs flag vs the bands (preview page)

Data: the OURCs flag history pages (every change since Dec 2018, UK time; saved
without names as `data/flags/history_<river>.csv`), the 15-minute differential
(extended to Oct 2026 from flags.jamesonlee.com, identical on the overlap) and
the Iffley Lock upstream stage since 2017 (EA hydrology API, station 1501TH).
The Isis flag is set by counting bucks at Iffley weir; Godstow's from this
differential only since Sep 2024.

Agreement (share of monitored time the flag equals the band): Isis 81 % (since
Nov 2021, when Light/Dark Blue started), Godstow 87 % (since 2019).

Flag changes (single steps), differential at the change, median:

| Isis | going up | coming down |
|---|---|---|
| Green ↔ Light Blue (line 0.215) | 0.231 | 0.165 |
| Light ↔ Dark Blue (0.33) | 0.332 | 0.267 |
| Dark Blue ↔ Amber (0.44) | 0.422 | 0.381 |
| Amber ↔ Red (0.535) | 0.597 (0.563 over 2019–2026) | 0.499 |

Godstow: Green → Amber 0.49, Amber → Red 0.82; Red → Amber 0.61, Amber → Green
0.38. Going up the flag usually follows the band within an hour or two (median
0.5 h Isis, 1.5 h Godstow); coming down it lags (median 3.8 h / 5.8 h after the
band, 5–8 cm below the line). 93 % of changes are between 08:00 and 20:00.

Bands kept as they are: the Isis Amber/Red line at 0.535 matches the flag best
over 2019–2026 (92 % of Amber/Red time; 0.56: 89 %, 0.60: 85 %).

**Black (Isis)** is not a differential band: the differential saturates near
0.95 (Black-flag hours: 10–90 % range 0.81–0.99, overlapping Red). On the
Iffley upstream stage the flag went Black at 0.36–0.47 m and back to Red at
0.03–0.25 m. Rule: Black once Iffley ≥ 0.42 m, Red again below 0.22 m —
matches the flag in 97.8 % of Red/Black hours since 2019 (92 % of Black hours
caught, 1.4 % false Black). No single threshold does as well (≥ 0.45 m: never
wrong but catches only 37 % of Black hours).

**Official-flag model** (`official_flag.py`, `fit_official_flag.py`): hourly
logistic hazard of a change up / down, pooled over both rivers with a river
term. Inputs: how far past the next line (up) or below the flag's own line
(down) the river is, hours it has been there, daylight (08–20) and 10–17,
weekend, hours since the flag was set, 6 h trend. A change up goes to the band
the river is in; a change down one flag. Leave-one-season-out log loss vs a
constant rate: Isis up 0.0189 (0.0216), down 0.0309 (0.0427); Godstow up
0.0089 (0.0173), down 0.0204 (0.0300).

Backtest of the official-flag box (starts every 3 h; Isis 2023 + Nov 2024 – Jan
2026, Godstow Nov 2024 – Jan 2026; flag model refitted without the period it is
tested on; rain that fell). Event: the official flag has changed by the end of
today / tomorrow (UK). Brier, flag model vs the flag-band outlook used as a
forecast of the official flag (climatology in brackets):

| | up today | down today | up by tomorrow | down by tomorrow |
|---|---|---|---|---|
| Isis | **0.024** vs 0.036 (0.038) | 0.037 vs 0.042 (0.052) | **0.040** vs 0.051 (0.081) | 0.065 vs 0.068 (0.114) |
| Godstow | **0.013** vs 0.021 (0.030) | **0.022** vs 0.032 (0.037) | **0.021** vs 0.032 (0.064) | **0.033** vs 0.049 (0.084) |

Bold: weekly block-bootstrap 95 % interval of the difference excludes zero. The
gain is mostly when the flag and band disagree at the start (Isis down by
tomorrow 0.146 vs 0.282; Godstow 0.173 vs 0.666). Going up the flag model is
well calibrated (Isis: forecast 0.6–0.8 → 69 %, > 0.8 → 87 %); coming down it
is too cautious (Isis forecast 0.2–0.35 → 46 % happened, 0.35–0.6 → 69 %), so
a recalibration of the "down" hazard is the obvious next step.

## Gauge outages (Isis gauges offline from 13 Oct 2026)

When a gauge stops, the stretch's forecast freezes at its last reading and the
page says so ("Stale forecast — sensor offline"). On `/preview` the flag-change
box is replaced by a note, and no sync note or official-flag outlook is worked
out, because both would compare an old differential with the flag flying now.
A Black note needs an Iffley reading less than 4 h old.

When the gauge comes back, the production history has a hole of several days.
The hybrid's encoder (100 h window) only bridges holes of up to a day, so the
rest is NaN. Test: 40 random starts Nov 2024 – Jan 2026, Isis, rain that fell,
with a 3–12-day hole ending 1–24 h before the start. Mean absolute error (m)
over the first 48 h / 10 days. No hole: 0.0186 / 0.0349.

| hole, back for | left as NaN | straight line | shaped by Godstow |
|---|---|---|---|
| 7 days, 1 h | 0.0298 / 0.0429 | 0.0210 / 0.0446 | **0.0196** / 0.0437 |
| 12 days, 1 h | 0.0333 / 0.0502 | 0.0224 / 0.0508 | **0.0207** / 0.0486 |
| 7 days, 24 h | **0.0185** / **0.0327** | 0.0205 / 0.0400 | 0.0198 / 0.0388 |
| 12 days, 24 h | **0.0188** / **0.0328** | 0.0201 / 0.0387 | 0.0197 / 0.0392 |

"Shaped by Godstow" means: during the hole, the Isis differential = b × the
Godstow differential, plus a residual drawn straight between the readings
either side. b is the 2019–2026 slope of 24 h changes (0.67), pulled towards
the slope fitted on the two weeks before the hole when Godstow moved enough
then to show it. It reconstructs the hole about twice as well as a straight
line for 7–12-day holes: mean error 2.2 vs 3.8 cm and 3.1 vs 6.5 cm at the
Isis, with similar gains at Godstow (from the Isis) and Wallingford (from the
Isis).

So `hybrid_live.live_frame` bridges an outage of up to 14 days, shaped by the
neighbour, for the first 12 h after the gauge is back. After that the hole is
left to the encoder as before. In one example (Isis, 12 Feb 2025, a 6-day hole
ending 5 h before the start), the chance of Red→Amber by the end of tomorrow
was 96 % unbridged, 85 % bridged and 92 % with no hole.

The page's history line now breaks at missing hours rather than drawing a
straight line across them.

## Official flag coming down: recalibration (issue #4)

The official-flag model was too cautious about flags coming down. Over the box
backtest starts, the chance of coming down by the end of tomorrow came out as
follows:

| River | Forecast | Happened |
|---|---|---|
| Isis | 0.20–0.35 | 46 % |
| Isis | 0.60–0.80 | 77 % |
| Godstow | 0.20–0.35 | 70 % |

Running the flag model along the observed river (no forecast error) gives the
same pattern, so the hazard is the cause, not the forecast paths:

| River | Forecast | Happened |
|---|---|---|
| Isis | 0.20–0.35 | 46 % |
| Isis | 0.60–0.80 | 91 % |
| Godstow | 0.35–0.60 | 91 % |

Structural changes to the hourly "down" hazard barely moved the season-CV log
loss. The changes tried were daylight hours below the line, a hinge 5 cm below
the line, a morning term and river-specific run terms. Log loss went from
0.0309 to 0.0301 at the Isis and from 0.0204 to 0.0195 at Godstow.

So the chance of coming down is recalibrated instead. The recalibration is a
Platt fit on the window probability, logit q = 1.114 + 1.171 logit p, one
function for today and by tomorrow (`DOWN_RECALIBRATION` in `official_flag.py`).
Cross-fitted by 3-month blocks, the Brier score of the flag coming down is:

| | Before | After | 95 % interval of the change (weekly blocks) |
|---|---|---|---|
| Isis, today | 0.0371 | 0.0354 | [−0.0068, +0.0040] |
| Isis, by tomorrow | 0.0652 | 0.0585 | [−0.020, +0.006] |
| Godstow, today | 0.0217 | 0.0194 | [−0.0055, +0.0010] |
| Godstow, by tomorrow | 0.0333 | 0.0242 | [−0.018, −0.001] |

The same recalibration does not help the chance of flags going up, so that is
unchanged.

## Black flag forecast (issue #5)

The target is the Iffley Lock upstream level (EA 1501TH) 1–48 h ahead, with the
hysteresis rule run along it: Black at ≥ 0.42 m, back to Red below 0.22 m. The
OURCs history has only 5 Black periods, so the level is modelled, not the flag.

**What predicts Iffley** (hours with Iffley > 0.15 m, fitted on 2017–2022,
tested on 2023 – Jan 2026). The persistence spread is 6 cm at 24 h. With the
observed future differentials, a regression explains 34 % of the 24 h change.
With the hybrid's forecast differentials it explains nothing (R² −0.03),
because the observed changes are partly Iffley itself, which is in the Isis
formula. Iffley is also fed by the Cherwell, which no differential sees. What
does carry over is the following:
- Iffley now, and its 6 h and 24 h change.
- The Isis and Godstow differentials now.
- The rain of the last 24 h and 72 h, and the rain over the lead.

**Model** (`black_flag.py`): one linear model per lead on those inputs. There is
a variant without the differentials for when a gauge is offline. Each rain
member gives a mean path, plus a random walk with the model's spread at each
lead (2.5 cm at 6 h, 5 cm at 24 h, 6 cm at 48 h).

**Test** (2023 – Jan 2026, starts every 3 h, rain that fell). Brier against the
test-period rate:

| | 24 h | 48 h |
|---|---|---|
| Iffley reaches 0.42 m | 0.0025 vs 0.0046 (40 events) | 0.0068 vs 0.0092 (80) |
| Official flag Red → Black, from Red | 0.0094 vs 0.0148 (21) | 0.0247 vs 0.0345 (50) |
| Official flag Black → Red, from Black | 0.042 vs 0.060 (14) | 0.068 vs 0.140 (37) |

Reliability, Red → Black within 24 h:

| Forecast | Happened | Starts |
|---|---|---|
| 0.05–0.20 | 16 % | 31 |
| 0.20–0.50 | 70 % | 10 |
| > 0.50 | 94 % | 16 |

**Past cases:**
- **12 Feb 2024, 07:00:** Iffley at 0.44 m, so the card shows Black about 6.5 h
  before OURCs raised it.
- **13 Jan 2024, 07:00:** the flag was Black and Iffley 0.32 m and falling. The
  card gave a 58 % chance of Red by the end of tomorrow; the flag came down at
  13:37 the next day.
- **25 Nov 2024 (Storm Bert): missed.** Iffley had been drawn down to 0.01 m (a
  12 cm drop in a day) and then rose to 0.76 m within two days.

**On the page:** a Black card appears only when Black is close. That means the
flag is Black, Iffley is within 6 cm of 0.42 m, or there is at least a 10 %
chance of Black by the end of tomorrow.

**Lone gauge spikes (29 Dec 2026).** One Iffley reading of 1.094 m at 02:45 (river 0.17 m) lifted the
hourly mean to 0.39 m and the Black chance from 0 to 64 %, which sent a false alert. `drop_spikes` now
drops any reading more than 0.30 m from the median of the last five before the hourly mean. On the
readings of 24-29 Dec it removes the seven spikes of about 1.09 m and nothing else (485 of 492 kept). A
real jump that big counts from its third reading, 30 min later.

## Gauges offline: estimate from the neighbouring stretch (Oct 2026)

While a stretch's gauges are offline (last reading more than 4 h old) and its
neighbour's are not, the live forecast no longer freezes at the last reading.
`hybrid_live.outage_nowcast` extends the history hourly to the neighbour's last
reading with d(t) = d_last + b × (n(t) − n(t_last)) (Isis from Godstow, b ≈ 0.67;
Godstow from the Isis, b ≈ 0.96; b pulled towards the slope of the two weeks
before, as in `fill_outage`), carries the gauge rain and Farmoor flow on, and
runs the hybrid from there. Every outcome is shifted by a draw of the estimate's
error, so the likely range and the flag chances carry it. The page marks the
stretch "Gauges offline — estimated from …", draws the estimated part of the
history dotted, and says "about" before the differential. After five days the
estimate is marked low confidence and no "likely" alerts go out for that
stretch; alerts before then say they are estimated. Both offline, or more than
14 days: the stale forecast as before. The rain history on the page carries on
to now from the EA rain gauges either way.

`backtest_outage_nowcast.py` (2019–2026). Part 1, the estimate itself at
≈1,300 random hours per stretch: mean error 0.019 / 0.030 / 0.046 / 0.062 m
after 1 / 3 / 7 / 14 days down (Isis), against 0.029 / 0.069 / 0.120 / 0.170 m
for the last reading held; Godstow similar. Errors are heavy-tailed and about
1.4–1.6 × larger in the middle of the range. The sd model
(`NOWCAST_ERROR`: a √days, × a mid factor) puts 78–88 % of outcomes inside
±1.28 sd (target 80 %).

Part 2, the hybrid forecast with rain that fell, ~35 starts per stretch in
2023 and Nov 2024 – Jan 2026 (mean error, m, first 48 h / 10 days; right band
in the first 48 h):

| | days down | from the true level | from the estimate | stale forecast |
|---|---|---|---|---|
| Isis | 2 | 0.019 / 0.038, 91 % | 0.027 / 0.041, 89 % | 0.030 / 0.048, 87 % |
| Isis | 5 | 0.020 / 0.040, 92 % | 0.039 / 0.047, 88 % | 0.036 / 0.070, 86 % |
| Isis | 10 | 0.017 / 0.038, 92 % | 0.045 / 0.056, 85 % | 0.051 / 0.113, 81 % |
| Godstow | 2 | 0.023 / 0.042, 99 % | 0.039 / 0.052, 98 % | 0.040 / 0.051, 98 % |
| Godstow | 5 | 0.022 / 0.042, 99 % | 0.042 / 0.056, 99 % | 0.043 / 0.075, 95 % |
| Godstow | 10 | 0.022 / 0.039, 99 % | 0.044 / 0.049, 97 % | 0.063 / 0.113, 93 % |

"Stale forecast" is the forecast from the last reading, read off at the same
hours, and is flattered here: it was run with the rain that fell, where the live
one had forecast rain. The estimate costs about 0.01–0.03 m over the first two
days against a working gauge; against the stale forecast it is about as good
over the first two days and much better over ten, and it starts now, so the
flag chances (which need a current start) come back.

## Model soil wetness vs measured soil moisture (COSMOS-UK, Oct 2026)

COSMOS-UK (UKCEH) cosmic-ray soil moisture, daily, from its public API
(`cosmos-api.ceh.ac.uk`, collection `1D`, parameter `cosmos_vwc`). In the
catchment: Chimney Meadows (CHIMN, Thames floodplain near Bampton, live to
yesterday); Wytham Woods (WYTH1) closed in 2016. `data/cosmos/CHIMN_1D_data.csv`
holds 2018 – Oct 2026.

The hybrid's soil store at the start of each forecast (`s`, the fraction full,
mean of the five copies), every day at 12:00 UTC 2019 – Jan 2026, against the
measured volumetric water content:

| | r | r of anomalies from the seasonal cycle |
|---|---|---|
| Godstow model soil | 0.79 (test window 0.86) | 0.47 |
| Isis model soil | 0.82 (test window 0.87) | 0.48 |
| rain-memory index, half-life 20 d | 0.70 | 0.76 |
| rain-memory index, half-life 40 d | 0.78 | 0.78 |

The model's soil store follows the measured seasonal cycle closely (it gets
wet and dry in the right months, and was not tuned to do so), but saturates at
80–90 % once the measured soil passes ~42 %, and follows the wet and dry spells
within a season less well than a simple 40-day rain-memory index.

Does the mismatch matter? Error-library forecasts (rain that fell) started at
12:00 on the same days, mismatch = measured minus the soil the model implies
(linear fit), 72 h error = observed − forecast:

| | starts | corr(mismatch, 72 h error) | mean 72 h error: model wetter / agree / measured wetter |
|---|---|---|---|
| Godstow, all | 636 | +0.08 | −0.005 / −0.011 / +0.001 m |
| Godstow, 15 mm+ rain ahead | 96 | +0.25 | −0.012 / −0.003 / +0.025 m |
| Isis, all | 604 | +0.05 | −0.005 / −0.014 / +0.003 m |
| Isis, 15 mm+ rain ahead | 94 | +0.30 | −0.038 / −0.010 / +0.046 m |

With heavy rain ahead, when the ground is wetter than the model thinks the
river ends up higher than forecast, and the other way round: a 0.04–0.08 m
spread, about the size of the typical error in these cases. A measured soil
moisture input (to the encoder, or to set the soil store's starting value)
looks worth trying; the samples are small (≈ 95 starts, a dozen or so events).

## Extra inputs: measured soil moisture and upstream levels (branch soil-upstream, Oct 2026)

`models/extra_inputs.py`, `train_extra_models.py`, `compare_extra_models.py`. The deployed
set-up (hybrid_c1_ps) with extra encoder inputs, joined after the usual features:

* COSMOS-UK soil moisture at Chimney Meadows (`soil_vwc`, `soil_vwc_d7`), each day's value
  used only from noon the next day (when it is published);
* eight EA level gauges upstream (Windrush at Worsham, Evenlode at Shipton, Coln at Fairford,
  Thames at Cricklade, Cherwell at Heyford Bridge, Ray at Islip, Thame at Wheatley, Ock at
  Abingdon), hydrology API, hourly 2018 – Oct 2026 (`data/upstream/`): level above its 14-day
  minimum (`rise`), and the 6 h and 24 h changes.

Input sets: `all` (26), `soil` (2), `soil_rise` (soil + the 8 rises, 10). Starts every 6 h in
2023 and Nov 2024 – Jan 2026 (not fitted), rain that fell; mean absolute error (m), one
trained copy each against the deployed seed-0 copy:

| | Isis all | Godstow all | Godstow test | Godstow heavy rain ahead | Wallingford all | Wallingford test |
|---|---|---|---|---|---|---|
| deployed (seed 0) | 0.0370 | 0.0484 | 0.0472 | 0.0812 | 0.0681 | 0.0659 |
| retrained, no extras (control) | 0.0379 | 0.0477 | 0.0460 | 0.0774 | | |
| `all` (hybrid_su) | 0.0400 | 0.0479 | 0.0448 | 0.0826 | | |
| `soil` (hybrid_s) | 0.0408 | 0.0484 | 0.0464 | 0.0730 | | |
| `soil_rise` (hybrid_sr) | 0.0400 | **0.0461** | **0.0440** | **0.0707** | **0.0662** | **0.0601** |

The five deployed copies span 0.0370–0.0390 (Isis), 0.0458–0.0488 (Godstow) and
0.0655–0.0681 (Wallingford), so single-copy differences of a few mm are noise. At the Isis
every extra-input version is worse than every deployed copy, while the control is not: the
extras do not help there (the Isis is set by the Iffley weir and the Cherwell, which they add
little to) and the Isis keeps the deployed model. At Godstow `soil_rise` is the best version;
five copies against five:

| Godstow, 5 v 5 | all | test window | heavy rain ahead | mid-range and rising | 1-24 h | right band (test) |
|---|---|---|---|---|---|---|
| deployed | 0.0449 | 0.0432 | 0.0732 | 0.0695 | 0.0190 | 92.4 % |
| hybrid_sr | **0.0443** | **0.0413** | **0.0677** | **0.0663** | 0.0193 | **92.9 %** |

Wallingford, five copies against five (no flags there):

| Wallingford, 5 v 5 | all | test window | heavy rain ahead | rising fast | 1-24 h | 73-240 h |
|---|---|---|---|---|---|---|
| deployed | 0.0614 | 0.0585 | 0.1356 | 0.0961 | 0.0235 | 0.0714 |
| hybrid_sr | **0.0581** | **0.0533** | **0.1230** | **0.0908** | 0.0241 | **0.0670** |

Error libraries (k = 200), calibrated CRPS: Godstow 0.0335 (deployed 0.0349), Wallingford 0.0453
(deployed 0.0479), 80 % of observations inside the 10–90 % band at both. The gain is beyond the
first day and largest with heavy rain ahead; the first 24 h are a fraction of a mm worse.
Shown on the preview page only (`--preview-model hybrid_sr`) for Godstow and Wallingford; the
Isis (no hybrid_sr copies) keeps the deployed model there too.

Live trial archive (8 Nov 2026): the preview page's trial forecasts are archived per slot in
`docs/archive/trial/` (backfilled from the git history of `docs/preview/forecast_data.json` back to
21 Oct: 11 slots hybrid_sr, then hybrid_srh), and `verification_report.py` scores them against the main
model on the same slots (`live.trial`). First 74 issues (21 Oct - 8 Nov, dry, real forecast rain), mean
error trial / main: Godstow 25-72 h 0.021 / 0.020, 73-168 h 0.032 / 0.030 m (trial ~5 % worse);
Wallingford 25-72 h 0.044 / 0.045, 73-168 h 0.067 / 0.068 m (~2-3 % better). Promote only after a wet spell.

## King's Mill offline: the Botanic Gardens gauge stands in (Oct 2026)

The Isis differential is 0.71 (Osney tail - Iffley head - 2.14) + 0.29 (King's Mill tail - Iffley head - 0.73).
King's Mill downstream (1491TH) stopped on 13 Oct 2026; Osney and Iffley kept reporting.

* The Cherwell at the Botanic Gardens (1490TH, a few hundred metres below King's Mill on the same reach)
  tracked King's Mill tail to 2 mm sd over Sep-Oct 2026 (K = C - 3.944, slope 1.01). Low water only:
  the EA publishes no history for either downstream gauge, so this cannot be checked in a flood.
* Osney-only does not work. With the King's Mill term rebuilt from the Botanic Gardens gauge over 2025,
  0.29 x that term averages -0.031 m in Green, +0.005 Light Blue, +0.019 Dark Blue, +0.039 Amber,
  +0.084 m in Red (sd 0.031). Holding it at its last value is off by 0.049 m on average above Green
  after 5 days (90th percentile 0.10 m, max 0.14 m); the low-water fit (Osney term - 0.031) reads
  0.115 m low in Red. No better than the Godstow estimate.
* Live (data/api.py `_kings_mill_stand_in`): while King's Mill is offline and Osney, Iffley and the
  Botanic Gardens are not, King's Mill = Botanic Gardens + the median offset of the last 48 h both
  reported, as long as the Cherwell is within 0.30 m of its level at the last King's Mill reading
  (beyond that the drop between the two gauges could have changed; the Isis is then estimated from
  Godstow as before). The page shows a one-line note; forecasts and alerts are otherwise normal.

## Rain heavier than forecast, lock-keeper steps, first rises, outage estimates (24 Oct 2026)

* Rain surprise (test_rain_surprise.py; held-out starts with 10 mm+ in the next day, that day's
  forecast rain halved): extra error 24-72 h ahead from the start Isis +0.023, Godstow +0.042,
  Wallingford +0.024 m; 6 h in (that rain now measured) +0.011 / +0.027 / +0.012; 12 h in
  +0.003 / +0.014 / -0.006. The model absorbs measured rain within a run or two.
* Lock-keeper steps (test_jumps.py; 3 cm+ in an hour, held 2 h; Isis 149, Godstow 302, Wallingford
  223 on the held-out years): the forecast does not give the step back. 6 h later the river had moved
  on by 0.049 / 0.027 / 0.070 m in the step's direction, the forecast 0.041 / 0.026 / 0.059 m. Errors
  after a step are 2-3x the usual (steps come when the river is moving) but well below persistence.
  Official flag after the differential crosses a line upwards: flag changed a median 3.5 h (Isis) /
  2.2 h (Godstow) later; the first forecast after the crossing put the change by tomorrow at a median
  78% / 97% (60%+ in 86% / 92%).
* First rise of each winter (test_first_rise.py, rain that fell): Godstow's first crossing of Amber
  forecast 1-2 days ahead within about +-10 h and the peak within ~0.15 m every year. The Isis's
  first, small rises (peak 0.25-0.45 m) were under-forecast or missed (2021, 2022; 2025 held out:
  0.31 m forecast a day ahead for 0.43 m); big ones caught. Wallingford's first rises under-forecast
  (2025: 0.39 m a day ahead for 0.88 m). The trial model with measured soil moisture (hybrid_srh) did
  better on these: Isis 2025 0.47 m, Wallingford 2025 0.70 m, Isis 2020 0.84 m for 0.82.
* Outage estimates: holding the last value beats the neighbour estimate for the first hours, the
  estimate after ~8 h. The estimate now fades in over 12 h (NOWCAST_RAMP_H): as good as or better than
  either at every gap length (Isis 1 h 0.0051, 4 h 0.0079, 24 h 0.0186 m mean error). Live check:
  21 Godstow-based estimates of the Isis on 22-23 Oct (Osney downstream late) against the readings that
  arrived later: mean error 0.002-0.011 m, worst 0.019 m.

## Termly outlook: days at each flag and Torpids from the catchment state (24 Oct 2026)

`src/flag_predictor/termly.py`, `verify_termly.py`, `generate_termly.py`; page flagpredictor.com/termly.

**Flags from Farmoor flow.** On the 2-day mean of Farmoor daily flow, the Isis changes flag at 22 / 34.5 /
39.5 m3/s (Green | Blue | Amber | Red; Light and Dark Blue merged, Black counted as Red) and Godstow at
28 / 41.5 m3/s. Fitted on the OURCs noon flags 2019-2026: the right flag on 88% (Isis) / 89% (Godstow) of
days. Per term (0th-8th week), rebuilt and real days per flag mostly agree within ~5 days. The worst
cases are Godstow before Sep 2024 (flag not then set from the differential) and Trinity 2024.

**Torpids.** Every Torpids since 1993 with a Wed-Sat mean above 44 m3/s at Farmoor was cancelled: 2000,
2002, 2007, 2014, 2020, 2024 and 2026. Every one below raced; the highest was 1995 at 42.9. The exception
is 1994: day 1 raced, then a flood. By the dates rule it was at 28 m3/s, but the flood peaked a week
earlier, so its dates may be off. 7 of the 32 years (2021 not held) gives 22%.

**Method.** One member per past year (33): that year's flow from today's date on, conditioned on
today's state. Everything is in normal scores, i.e. the rank of each day's flow among all years within
15 days of that date. The 7-day and 90-day mean scores are regressed per lead day, and each year's
residual path is added back. The result is blended with plain climatology (the same years unconditioned)
by lead: w = 0.9 during a term, 0.8 up to 3 months, 0.5 for 3-4 months, 0.2 beyond (BLEND). The weights
were fitted leave-one-year-out on the pooled hindcasts, where the best weight fell from about 0.9 to 0.
- Log-anomaly regression instead of normal scores: same overall, but worse after dry autumns. A dry
  start reduced the spread and left no route back to a wet winter, so 2-3 month red-day skill in the
  driest third was -5% (normal scores: +1%).
- Predictor sets tried: 7d alone, 7d+90d, 7d+30d+90d, 1d+30d+180d, pooled or not, ridge, and 12 nearest
  analogs. All within a few percent of each other; the analogs were worst.

**Skill (leave-one-year-out, 1993/94-2025/26; CRPS of days at each flag against an average year; Isis):**

| issued | Michaelmas red | Hilary red | Hilary green | Torpids (Brier) |
|---|---|---|---|---|
| during the term (rest of it) | 28% | 26% | 34% | 58% (last week) |
| up to 1 month before | 8% | 18% | 29% | 14% |
| 1-2 months before | 2% | 10% | 19% | 7% |
| 2-3 months before | | 7% | 14% | 8% |
| 3-4 months / 4+ months | | 0% / 0% | 5% / 2% | 2% / 1% |

From the day before 0th week the Isis outlook is 19-20% better than an average year for red days in
Michaelmas and Hilary. Typical error is 5.7 days in Michaelmas (average year 6.4) and 11.2 in Hilary
(14.6). The 8-in-10 ranges held 79-97% of outcomes. Torpids a week before (Wednesday of 6th week): 32%
skill. The main failure is Hilary 2026: after a very dry autumn the outlook said 0 red days (p90 16),
and there were 53. The wettest Jan-Feb on record is not predictable from the catchment state. That is
why the page shows the 7 past years most like now next to each term.

**Operational.** A daily workflow (termly_update.yml) updates Farmoor's daily record, writes
docs/termly/termly.json, and reruns the verification on Sundays and on code changes.

**Next (stage 2).** C3S/ECMWF SEAS5 seasonal hindcasts (download_seasonal.py,
seasonal_download.yml, needs the CDSAPI_KEY secret): test whether the forecast rainfall for the coming
months adds skill on top, for example by weighting the members by how well each year's rainfall matches
the forecast.

**25 Oct update.** Vacations added (Christmas and Easter vac), with the differential's flag band as the flag when
OURCs flies none; lines refitted on every day since 2017 (Isis Blue 22 -> 23 m3/s; 91% / 92% agreement).
Skill for the Christmas vac from the day before it starts: 28% (red days, Isis); Easter vac ~4%. The page
now also shows ECMWF SEAS5 monthly rainfall (Open-Meteo, catchment average) against ERA5 1993-2025, not
yet bias-corrected or used in the outlook; the current run is 8-31% above the ERA5 normal in every month,
which looks partly like model bias, to be checked against the SEAS5 hindcasts (CDS secret CDS_API_KEY).

**Climate change: recent years or a trend? (25 Oct).** Since 1993 every period has got wetter (Isis red days:
Michaelmas +2.4, Christmas vac +1.7, Hilary +3.5 per decade; Hilary 1993-2008 mean 16.8, 2009-2025 22.2;
ERA5 Nov-Feb rain +21 mm/decade, p = 0.11), but no trend is significant (p 0.27-0.35). Forward test,
2008/09-2025/26, each year forecast only from earlier years: weighting members by recency (e-folding 10, 15,
25 years) was 0.3-1.2% worse (CRPS) than equal weights; shifting members by a fitted normal-score trend was
~3% worse (the trend estimate is unstable: 0.038 per year from data to 2008, 0.011 to 2025). Equal weights
kept; Outlook.ensemble(trend=) left in, off.

**ECMWF SEAS5 seasonal forecasts (25 Oct 2026).** All runs 1993-2026 from C3S (hindcasts 1993-2016 SEAS5.1,
forecasts SEAS5 2017-Oct 2022, SEAS5.1 since; 25 members), catchment box, `process_seasonal.py` ->
data/seasonal/seas5_upper_thames.csv. Rain skill (Spearman r, ensemble mean vs ERA5 monthly): first month
0.1-0.6 (Feb start 0.58, Apr 0.60), second month mostly 0-0.45, beyond ~0. Jan+Feb total: r 0.30 from an
Oct start, 0.17 Nov, 0.27 Dec, 0.04 Jan. Model is 4-9% wetter than ERA5 Sep-Feb, 9% drier Apr-Jun.
Weighting the outlook's member years by the forecast (seasonal_weighting_test.py; first 1, 2 or 3 forecast
months): overall 1-2% worse for terms and Vacs; small gains only for Hilary from up to a month before
(+5-6%) and Torpids from 15 Feb (+6%) and 1 Mar (+62%, but 12 years, driven by 2014 and 2026). Not
used in the outlook. The page shows the latest run as rainfall per month, quantile-mapped from the model's
own past forecasts (same start month and lead) onto ERA5.

**Met Office GloSea (system 604 hindcasts 1993-2016) and the two-model average (25 Oct 2026).** Monthly rain
skill over the catchment (Spearman r, mean over start months, months 1/2/3): ECMWF 0.34/0.11/0.07, Met Office
0.25/0.08/0.01, average 0.31/0.11/0.06. Winter totals: DJF from November ECMWF +0.02, Met Office -0.28;
Jan+Feb from December +0.20 / -0.01 / +0.16; Feb from a February start +0.69 / +0.19 / +0.48. Weighting the
outlook's member years (1993/94-2015/16): Met Office -1.0 to -1.8% overall, average -1.9 to -2.3% (ECMWF on the
same years -1.0 to -2.2%); no consistent gain for Hilary or Torpids. GloSea's NAO skill does not show up in
upper-Thames rainfall. Neither model used.

**Feb 2025 with the rain that was actually forecast (25 Oct 2026).** `verify_ifs_feb2025.py`: ECMWF IFS as
issued (Open-Meteo Previous Runs, 1-7 days ahead; `fetch_ifs_previous_runs.py` in Actions), deterministic,
range from the model-error library only; forecasts every 6 h, 20 Jan - 28 Feb 2025. Typical error (m), IFS /
rain that fell / no change: Isis 24 h 0.037/0.037/0.069, 72 h 0.084/0.070/0.195, 168 h 0.103/0.082/0.316;
Godstow 72 h 0.078/0.056/0.228, 168 h 0.117/0.061/0.371; Wallingford 72 h 0.118/0.077/0.349. Right band at
72 h: Isis 39/49/30%, Godstow 74/80/46%. IFS under-forecast the rain more the further ahead (mean rain to
+168 h 14.8 mm forecast vs 17.1 mm fell). The likely range (model error only) held the river 60-74% of the
time (target 80%): rain spread is needed on top, as the live site does with the 51 members.

## Step layer: spikes in quiet water, and all 51 rain members (Nov 2026)

**Rain members.** Open-Meteo's ECMWF AIFS ensemble returns 51 columns (control
+ 50 perturbed); the site took the first 50, dropping `member50`. It now uses
all 51 (510 outcomes with model error).

**The spikes.** On a flat, dry forecast some plotted members jumped 3–12 cm in
one hour and slid back over ~40 h (6 of 50 at the Isis on 3 Nov). On the river,
held jumps of > 4 cm in quiet water are rare (17–22 in the whole record per
stretch) and mostly stay put. Two causes:

* Sizes: fitted on the pending move alone, so the intercept (5–10 cm) is the
  size of jumps in floods where the forecast already follows the river. Quiet
  water got flood-sized jumps (Wallingford down: 8.4 cm median vs 5.4 observed).
* Hazard: in quiet water it fired 2–10× too often at the Isis and Wallingford
  (e.g. Isis up, test: 0.24 %/h vs 0.02 %/h). 2019, the partial first year of
  the 15-minute record, has 6–12× the quiet-water jumps of any later year.

Tried (`fit_step_layer.py`, `backtest_step_layer.py`; size checks are pinball
loss on 2023 / test jumps):

* Overshoot factor binned by fitted size: no change (every quiet jump is in the
  bottom bin).
* Calm-water hazard terms (|trend| and a 0–1 calm index of no pending move,
  trend or rain) and training from 2020: log loss better in all 12
  location/direction/period checks; quiet-water rates close to observed.
* Sizes in log space with trend and rain: best pinball loss, but loses the flood
  jumps' link to the pending move and costs CRPS (Wallingford worse than not
  stepping).
* Sizes linear in the pending move plus trend and rain (`linear_tr`): better
  pinball than the deployed fit in all 12 checks, quiet sizes nearer observed.

Backtest of full outcomes (smooth + model errors borrowed from the other
period, as on the site; `--with-error`), first 48 h, 50 draws:

| | deployed | calm hazard only | calm + linear_tr (v3) |
|---|---|---|---|
| Isis CRPS (smooth 1.67) | 1.55 | 1.56 | 1.58 |
| Godstow CRPS (smooth 2.02) | 1.96 | 1.96 | 1.97 |
| Wallingford CRPS (smooth 2.54) | 2.46 | 2.46 | 2.49 |
| Isis Brier up today / by tomorrow | 0.0160 / 0.0211 | 0.0167 / 0.0217 | 0.0166 / 0.0215 |
| Isis Brier down today / by tomorrow | 0.0229 / 0.0307 | 0.0225 / 0.0303 | 0.0235 / 0.0314 |
| Godstow Brier up today / by tomorrow | 0.0149 / 0.0204 | 0.0150 / 0.0203 | 0.0151 / 0.0201 |
| Quiet starts: outcomes > 10 cm off (Isis / Godstow / Wallingford; river 0.2 / 6.8 / 0.4 %) | 6.6 / 13.6 / 13.6 % | 4.9 / 12.7 / 9.3 % | 4.2 / 11.7 / 7.5 % |

Plotted members alone (no model error), quiet starts > 10 cm off: deployed
4.0 / 4.4 / 9.5 %, log-size version 2.1 / 1.9 / 1.8 %.

Reading: the realistic quiet water costs a little skill. The big quiet-water
jumps were standing in for hour-scale spread the outcomes otherwise lack (the
real river wanders > 5 cm in 28 % of quiet starts at Godstow, 45 % at
Wallingford). Deployed parameters unchanged; the code reads both the old
(`size_kind` 'linear') and new parameter files.

## Long-range page: steadier odds for periods further off, and the odds over time (5 Nov 2026)

**Why it moved.** From 14 Oct to 4 Nov the page's Hilary "lower" went 52 → 35 → 67% and Christmas Vac 41 → 35 → 67%.
Almost none of that came from the EC46 weighting (river-only odds moved the same way). It came from the 7-day
mean flow score. Farmoor was at 0.5 m3/s, rose to 6 m3/s after the late-October rain, then fell back to 0.02–1.3.
At flows that low, a rise like that moves the 7-day score by a whole standard deviation (−1.3 → −0.2 → −1.7). The
90-day score barely moved (−1.13 → −1.12).

**Kalman filter / smoothing the odds.** `stability_termly.py` issues the outlook every day of every
leave-one-year-out year (the other checks issue twice a month). Day-to-day changes in the log-odds are not
negatively correlated from one day to the next (lag-1 correlation: during 0.37, up to 1 month 0.12, 1–3 months 0.01,
3+ months 0.03). So a local-level Kalman filter fitted to them has gain 1: the daily moves are not noise around a
steady value that a filter could average out. Smoothing at a fixed half-life only delays them, and it costs skill
(h = 7 d: during 69.5 → 64.5%, Torpids last 5 weeks 14.4 → 9.5%).

**Steadier inputs instead.** For each period, the 7-day mean is swapped for the 30-day mean as the start gets
further off. The swap ramps across 14–45 days before the start (`SLOW_PREDICTORS`, `SLOW_RAMP`,
`mix(..., slow=True)`). Daily hindcasts (RPS skill vs a usual year / mean daily change in lower + higher, points /
sentence changes per 30 days):

| | during | up to 1 month | 1–3 months | 3+ months |
|---|---|---|---|---|
| 7-day everywhere (before) | 69.5 / 2.6 / 2.1 | 23.8 / 2.1 / 2.2 | 12.5 / 2.1 / 2.5 | 3.8 / 0.9 / 0.5 |
| 30-day everywhere | 66.2 / 2.1 / 1.6 | 22.3 / 1.3 / 1.4 | 13.9 / 1.4 / 1.6 | 3.0 / 0.5 / 0.3 |
| ramp 14–45 d (now on the page) | 69.5 / 2.6 / 2.1 | 24.2 / 2.1 / 2.2 | 13.8 / 1.5 / 1.6 | 3.0 / 0.5 / 0.3 |
| ramp + smoothing h = 7 d beyond 45 d | 69.5 / 2.6 / 2.1 | 24.2 / 2.1 / 2.2 | 13.5 / 1.1 / 1.1 | 2.7 / 0.2 / 0.1 |

- **30-day vs 7-day, year bootstrap (90% range):**
  - 1–3 months: +1.4 (+0.2 to +2.8);
  - 3+ months: −0.8 (−1.3 to −0.4). The page says "no clear signal" there 96% of the time.
- **Flag-day CRPS skill (`verify_termly.py`):** within ±0.7 points everywhere.
- **Unchanged:** Torpids and the weekly flag chances still use the 7-day mean. Its Torpids calibration was fitted
  with it, and Torpids moves only 0.4–0.9 points a day.
- **This autumn, rebuilt:**
  - Hilary: 7-day 0.64 (19 Oct) → 0.35 (28 Oct) → 0.67 (4 Nov); ramp 0.47 → 0.45 → 0.52.
  - Christmas Vac (now about a month off, so mostly 7-day): 0.72 → 0.33 → 0.67 before; 0.53 → 0.42 → 0.57 now.

**Odds over time.** Each run of `generate_termly.py` adds the Isis odds and the Torpids chance it published to
`data/termly/outlook_history.csv` (`source = live`), and writes `docs/termly/history.json` for the page.
`backfill_termly_history.py` filled 1 Sep – 4 Nov 2026 with the new method from the river record as it stood
each day, without EC46 (`source = rebuilt`, labelled on the page).
- **Periods:** a stacked lower/usual/higher area chart, one period at a time.
- **Torpids:** a line of the chance it goes ahead, against the record. It is hidden while the page still says
  "too early to tell".

# November 2026: one shared catchment model for all three stretches (`hybrid_shared`)

**Why.** The deployed hybrid is trained per stretch, and each copy infers its own soil wetness
from its own last 100 h. On 9 Nov 2026 the Isis and Godstow models put the same ground at 26 % and
47 % wet, so with ~35 mm forecast Godstow rose 22 cm over 10 days and the Isis 6 cm, a gap at the
95th percentile of the backtest. On the real river, when Godstow is at 0.15-0.21 the Isis is at or
below 0 only 5 % of the time; on 9 Nov 2025 (almost the same start) the deployed model forecast the
Isis's 7-day rise at +0.19 m against +0.41 m observed.

**Model** (`src/flag_predictor/models/shared_catchment.py`, `train_shared_catchment.py`). One
rainfall-runoff model with three sub-catchments, each with its own gauges and its own soil, quick
and three-cascade medium stores, shared by every stretch:

| sub-catchment | gauges | feeds |
|---|---|---|
| upper | Worsham, Osney, Bourton, St John's, Swindon, Eynsham, Chipping Norton, Rapsgate, Stowell Park, Shorncote | Godstow, Isis, Wallingford |
| cherwell | Grimsbury, Bicester, Byfield | Isis, Wallingford |
| lower | Aylesbury, Abingdon, Stanford, Wheatley, Cleeve, Benson | Wallingford |

Bicester and Byfield (full records, also in the live API and forecast) are new; the deployed models
used Grimsbury only. Fast runoff reaches each stretch through learned non-negative contributions
(started from catchment areas); each stretch keeps its own groundwater store, channel store and
rating curve, and its channel is pinned to its own reading, so every forecast still starts at the
observed differential. Same guarantees as before (no rise without water, more rain never lowers any
stretch, Godstow ignores Cherwell and Ock/Thame rain; `tests/test_shared_catchment.py`). One LSTM
encoder (hidden 96) reads 196 inputs: Godstow's 90 features, the Isis's and Wallingford's 44
differential features each, 15 sub-catchment rain sums, and per-stretch availability flags (a
stretch with no data is masked, not dropped). Joint loss over the three stretches (Wallingford
weighted 0.7), EMA of weights (0.995). Godstow and the Isis peak late in training and Wallingford
early, so two checkpoints are kept from the same run: one picked on Godstow + Isis (so the two
Oxford stretches always share one model and one catchment state), one on Wallingford.

**Backtest** (`compare_shared.py`, `figures/eval/shared_catchment_compare.json`): the deployed
model's own starts (every 6 h, 2023 and Nov 2024 - Jan 2026, the rain that fell; the deployed
forecasts rebuilt from its error libraries), five copies against five. Mean error over 10 days (m):

| | 2023 | test window | autumn 2025 first storms (20 Oct - 15 Dec) |
|---|---|---|---|
| Godstow | 0.0481 → 0.0523 (+9 %) | 0.0432 → 0.0461 (+7 %) | 0.0691 → 0.0672 (−3 %) |
| Isis | 0.0468 → 0.0480 (+3 %) | 0.0298 → 0.0295 (−1 %) | 0.0492 → 0.0388 (−21 %) |
| Wallingford | 0.0661 → 0.0754 (+14 %) | 0.0585 → 0.0621 (+6 %) | 0.1077 → 0.0893 (−17 %) |

* First 24 h: level or better at Godstow and the Isis (Isis test 0.0125 → 0.0119), slightly worse at Wallingford.
* Godstow-minus-Isis rise (consistency between the stretches), mean error of the forecast gap:
  3 days 0.0336 → 0.0290, 7 days 0.0468 → 0.0383, 10 days 0.0552 → 0.0450 m.
* 9-11 Nov 2025 (13 starts), 7-day rise observed / deployed / shared: Godstow 0.58 / 0.39 / 0.60,
  Isis 0.41 / 0.19 / 0.38, Wallingford 0.77 / 0.77 / 0.67 m.
* Rises of 0.12 m+ within 7 days: peak height bias Godstow −3.0 → −5.6 cm, Isis −2.6 → −4.7,
  Wallingford +2.9 → −1.9 cm. Big wet-winter rises from mid-level can come out too low
  (1 Jan 2025: Godstow peak 0.74 vs 1.03 deployed vs 1.10 observed; `figures/eval/shared_catchment_examples.png`).
* 2023 validation of single copies: Oxford checkpoints Godstow 0.052-0.055, Isis 0.049-0.052
  (deployed copies 0.050-0.053 / 0.049-0.052); Wallingford 0.078-0.084 (deployed 0.072-0.076).

**Reading.** Sharing the catchment does what it was meant to: the stretches stop disagreeing about
the ground, and the first rises after a dry spell (where the per-stretch Isis model was most wrong)
are much better at all three stretches. It costs some everyday accuracy at Godstow and especially
Wallingford, mostly beyond 3 days and in wet winters. **On a second trial page, `/preview2`, only**
(`--preview2-dir docs/preview2 --preview2-model hybrid_shared`); `/preview` keeps `hybrid_srh` and the
main page is unchanged. Its live forecasts go to `docs/archive/trial_preview2/` (`/preview`'s stay in
`docs/archive/trial/`), and `verification_report.py` scores both against the main model. Model-error libraries: `models/error_library_hybrid_shared_<loc>.npz` (same
starts and descriptors as the deployed libraries, the deployed per-lead inflation). Open: Wallingford
in the joint fit; whether the soil-moisture / upstream-gauge inputs of `hybrid_srh` help it.

## Faulty rain gauge check (17 Nov 2026)

**Why.** Stanford's funnel blocked (0.4 mm on 17 Nov while St John's had 22 mm and Abingdon 10 mm;
low since 15 Nov). The encoder sums rain over its gauges with gaps as zero, so a blocked or late gauge
reads as a dry patch. The page's rain also averaged a different gauge set (13 for the Isis) from the
model's 17, so its totals didn't show what the model saw.

**Check** (`src/flag_predictor/data/gauge_qc.py`, live in `hybrid_live.checked_rain`). Each gauge against
the median of its 4 nearest gauges (scaled by its long-run ratio to them), over the most recent days
they call wet (>= 1 mm) adding up to 15 mm, counting only hours the gauge reported (so late gauges
aren't faulty). Faulty if it caught < 30 % and 3 of the 4 each had > 3x its total. Faulty days (and the
under-caught wet days just before) are blanked; every blank hour, faulty or not yet reported, is filled
with the mean of the nearest reporting gauges x the ratio. All 19 gauges are checked, so Bicester and
Byfield serve as neighbours.

**Backtest** (`backtest_gauge_qc.py`, EA qualified daily rain 2015-2026): 1.5 % of gauge-days flagged,
92 runs (median 8 days), 41 % of flagged days later marked Suspect/Missing/Estimated by the EA (11 %
of all days). Clear catches: Benson Mar-Jun 2024, Stanford Dec 2023, Oct-Nov and Dec 2024, Bourton
May-Jun 2022, Eynsham Sep-Oct 2022; also Aylesbury 8 Sep - 14 Oct 2026 (not yet QC'd by the EA).
Some short summer flags are probably local showers; a false flag only swaps the gauge for its
neighbours. Over-reading isn't flagged (rare, and mostly summer storms); hourly rain is capped at 50 mm.

**Effect on 17 Nov 10:45.** Model-gauge rain today 16.5 -> 17.8 mm; 10-day peak +0.005 m at each
stretch. Page rain (history, today, 7 days, forecast bars) now averages the model's gauges with the
same check, and names any gauge faulty now.

## Reading noise in the likely-range band (18 Nov 2026, branch `reading-noise`)

The band was far too narrow in the first day on the Isis (80 % band covered 31–38 % of readings at 1–12 h,
13 Oct – 18 Nov 2026 archive) with no bias: the error library is built on hourly means, but the page starts
from and plots single readings, which wobble by 1–2 cm (held steps of a few hours, lock/weir moves, spikes).

`prediction/reading_noise.py`: each band outcome gets `r_h − r_0`, with `r_0` held per outcome (wobble in the
start reading) and `r_h` fresh each hour, both drawn from the stretch's last 28 days of live readings minus their
centred 25 h running median (only residuals known at t0; |r| < 10 cm; needs ≥ 200). On for Isis and Wallingford,
and for Godstow since 18 Nov 2026 (coverage 82 / 87 / 84 / 77 / 83 / 91 / 92 % → 88 / 93 / 86 / 82 / 84 / 92 / 91 %). Band only: flag-band chances and the step layer are unchanged.

`verify_reading_noise.py` (walk-forward on the archive), 80 % coverage at 1 / 3 / 6 / 12 / 24 / 72 / 120 h:

| | Before | After |
|---|---|---|
| Isis | 31 / 31 / 32 / 38 / 55 / 70 / 80 % | 81 / 72 / 73 / 75 / 80 / 84 / 91 % |
| Wallingford | 67 / 53 / 39 / 38 / 34 / 20 / 9 % | 90 / 72 / 63 / 50 / 39 / 20 / 10 % |
| Godstow (off) | 82 / 87 / 84 / 77 / 83 / 91 / 92 % | — |

Shorter windows (5 h, 13 h) catch less of the multi-hour held steps (Isis 3–12 h ≈ 60–70 %); a 14-day pool was too
jumpy. Wallingford's long-lead shortfall is the low-flow high bias, not spread.

**Main page too** (18 Nov 2026): the deployed model's payload (main page and `/preview`) and `/preview`'s trial-model
bands (`hybrid_srh`) use `reading_noise=True`. `/combinedmodel`'s `hybrid_shared` band too (from the same evening).

## Isis flag lines lowered 6 cm (19 Nov 2026)

From spring 2025 the Isis differential reads low. At the same Farmoor daily flow its low-flow level (reference
2023 - Feb 2025) was -3.4 cm in Apr 2025, -4 to -5 cm in summer 2025, -5.7 cm in Nov 2025 and -5 to -7 cm in
2026; the floor fell from +0.02-0.04 to -0.05/-0.08, below the 0 a single pound (Osney tail = Iffley head at
low water) allows. The Iffley upstream stage did not move, so it is Osney or King's Mill downstream (the EA
hydrology archive keeps only upstream stages). The Nov 2025 - Jan 2026 OURCs flags fit the bands best with the
lines ~7.5 cm lower and agree 70% with the deployed lines, against 84-91% in the three winters before. The
offset has wandered before (-5 to -10 cm 2017-19, +-4 cm 2020-22), so it is worth re-checking.

Deployed official-flag model on the Isis from 1 Apr 2025 (8 rises, 6 falls), lines lowered by c; chance of each
change in the 24 h before it, log loss x1e-3:

| c | up p | up ll | down p | down ll |
|---|---|---|---|---|
| 0 | 21% | 6.20 | 51% | 18.1 |
| 4.5 cm | 36% | 5.50 | 42% | 16.3 |
| 6 cm | 38% | 5.60 | 40% | 15.5 |
| 7.5 cm | 43% | 5.72 | 38% | 14.7 |

Deployed: `config.LIVE_LINE_SHIFT = {'isis': -0.06}`, used only for the live page
(`get_live_flag_thresholds`: chart bands, flag-band chances, step-layer outlook; `official_flag_payload` ->
`simulate(..., shift)` and `sync_note(..., shift)`). The differential is shown and modelled as measured. Fits,
backtests and termly keep the historical lines; `official_flag.json` is not refitted. 19 Nov 08:00 run, 51 smooth
members: official flag up by tomorrow 8% -> 20%.

## Isis model input offset (19 Nov 2026)

The hybrid turns the observed D(t0) into a starting flow through its rating curve (`rating.inverse(d0)`),
and fills the channel and groundwater stores from it. With the Isis reading low since spring 2025 (section
above) it started too low: model flow at +1 h / Farmoor at t0 (median) 1.00 in May 2023 - Jan 2024 and 1.08 in
May 2024 - Jan 2025, but 0.65 in May 2025 - Jan 2026 (0.57 below 15 m3/s). On 19 Nov 2026 10:00 it ran from
4.3 m3/s with Farmoor at 16.8. The rating is flattest at low water (5 cm per e-fold of flow at D = 0.02,
8 cm at 0.08, 21 cm at 0.15), so a few cm there is a factor of 2-3 in flow.

Test (`offset_backtest.py`-style, not committed): deployed five copies, rain that fell, starts every 6 h
1 May 2025 - 10 Jan 2026 (937), differential + c from 1 Apr 2025 inside the model (encoder and d0), paths - c.
MAE change against raw (90% range from resampling weeks) and bias:

| c | 6 h | 12 h | 24 h | 48 h | 72 h | 120 h | 168 h | 240 h | bias 24 / 72 / 168 h | flow / Farmoor |
|---|---|---|---|---|---|---|---|---|---|---|
| raw | 0.73 cm | 0.98 | 1.10 | 1.31 | 1.67 | 2.00 | 2.33 | 2.90 | +0.25 / +0.32 / +0.83 cm | 0.65 |
| 3 cm | -2.2% [-4,-1] | -3.4% | -3.8% | -3.5% | -3.1% | -2.5% | -1.0% | -1.5% | +0.11 / -0.01 / +0.11 | 1.07 |
| 4.5 cm | -2.7% [-5,-1] | -4.3% [-7,-2] | -4.6% [-10,-1] | -4.1% | -4.0% | -4.1% | -4.1% | -7.0% | +0.05 / -0.13 / -0.08 | 1.53 |
| 6 cm | -2.8% | -4.1% | -3.4% | -1.4% | +0.3% | +3.3% | +3.6% | -1.4% | -0.01 / -0.29 / -0.45 | 2.11 |
| 7.5 cm | -3.1% | -4.1% | -3.0% | +0.7% | +3.3% | +9.3% | +11.0% | +6.4% | -0.05 / -0.41 / -0.78 | 2.78 |

Rises of 10 cm+ in 72 h (62 starts): observed 25.2 cm, forecast 20.6 raw, 20.8 at 4.5 cm: the offset does not
fix the hybrid stopping short on big rises. Next live line reached within 48 h (deterministic): Amber hits 15
-> 17 of 25, Light Blue false alarms 5 -> 7, others within one. At low flow the offset overshoots Farmoor (1.9x
at 4.5 cm below 15 m3/s; 0.86x above): the shift is not a clean constant in flow terms; 3 cm matches the
flow best, 4.5 cm the forecast best.

Deployed: `config.MODEL_INPUT_OFFSET = {'isis': 0.045}`, first as the preview trial `hybrid_offset`
(update_figures.yml `--preview-model hybrid_srh,hybrid_offset`: the first that runs for each stretch), then on
the main page with `MODEL_INPUT_OFFSET_ON_MAIN = True`. The page, flag lines (`LIVE_LINE_SHIFT`), step layer,
official-flag model and archive stay on the measured scale; the error library is matched on the model's scale.

## Long-range page: rest-of-period odds and the 10-day forecast (24 Nov 2026)

**Rest of period.** For a term or Vac under way, lower / usual / higher is now for the days still to come, against
the same days (from the same day of the period) in other years. Before, it was the whole period, measured days
included, so late in a term it mostly reported what had already happened (Michaelmas 2026 on 23 Nov: 69% lower
whole-term; rest of term 25 / 53 / 22% river only).

**10-day forecast weighting.** Member years are weighted by how well their flow over the 10-day forecast's days fits
the site's Godstow differential forecast (`docs/forecast_data.json`): flow -> differential through the 2017-2026
noon curve (`termly.differential_curve`, monotone, binned medians), offset to today's measured differential;
Gaussian likelihood with sd = forecast spread (total quantiles, floor 0.04 m) and the curve's 10-day scatter;
flattened to at least 15 effective years. EC46 now covers the weeks after the forecast ends (skill 0.3 / 0.15).
Fades for periods 3-10 weeks off as before. Off for `--date` and `--rebuild` runs.

**Check (`test_flow_forecast.py`).** Leave-one-year-out 2016/17-2025/26 (2018/19 has no Godstow record), every
3 days Sep-Jun. Only ~2 months of real archived forecasts exist, so the forecast is the measured 10-day mean
differential plus noise. RPS skill vs a usual year (%):

| | River only | Error 0.05 m | 0.10 m | 0.04 + 0.15 d | Over-confident |
|---|---|---|---|---|---|
| Rest of period, during | 35.7 | 49.0 | 47.4 | 47.6 | 46.5 |
| Rest of period, last 3 weeks | 50.5 | 68.2 | 66.6 | 64.6 | 66.0 |
| Up to 1 month ahead | 25.1 | 30.4 | 30.1 | 30.4 | 29.5 |
| Whole period, during | 63.7 | 70.3 | 70.0 | 69.6 | 69.4 |

Year-resampled 95% intervals of the gain (proportional error): rest of period during +7.5 to +16.3, up to 1 month
+0.6 to +10.0. Real-forecast errors in the archive (Oct-Nov 2026, 115 issues): 10-day mean bias +0.02 m, sd 0.04 m.
To redo on real forecasts once a wet winter is archived.

## hybrid_srh on the main page (30 Nov 2026)

`hybrid_live.MAIN_MODEL`: the main page runs `hybrid_srh` (measured soil moisture + 9 upstream gauges) for the
Isis, Godstow and Wallingford. Main runs keep the main-page input offset (Isis +4.5 cm); if the model or its
extra inputs fail (e.g. COSMOS down) the stretch falls back to `hybrid_c1_ps` with a note. /preview's Isis shows
the main page's forecast (the `hybrid_srh` preview trial stays limited to Godstow and Wallingford).

Evidence at the time:
* Godstow / Wallingford: better in the 5 v 5 backtest overall and with heavy rain ahead (see "Extra inputs");
  live since 21 Oct, Wallingford 2-3% better, Godstow ~5% worse beyond a day in the dry spell; first rise of
  winter 2026 at Godstow (26-29 Nov) about +-3 cm against main's ~+7 cm too high; first rises in 2025 much
  closer (Wallingford 0.70 m forecast for 0.88, main 0.39).
* Isis (branch `isis-shift-test`, `compare_isis_shift.py`, 5 v 5): the Oct "worse at the Isis" was not the
  spring-2025 gauge shift. 2023: +4 to +14% MAE (10-day +14% [+4,+26]); Nov 2024 - Mar 2025 level; May 2025 -
  Jan 2026 with the +4.5 cm offset -2 to -11%; rises since May 2025 (few events) 19-40% better at 1-7 days.
  Promoted on Rob's call; never run live before, so watch its 7-10 day forecasts this winter.
To go back: `MAIN_MODEL = {}`.

# December 2026: start from measured flows (`hybrid_flow`)

Branch `flow-network`. Not on the main page. Code: `models/flow_network.py`, `models/flow_inputs.py`,
`prediction/flow_live.py`, `train_flow_network.py`, `compare_flow_network.py`, `tests/test_flow_network.py`.

## How accurate the live forecasts were (27 Sep – 21 Dec 2026)
Every archived forecast against the river, all ten days (Isis without its gauge outage, 13 Oct – 4 Nov):

| | Forecasts | Mean error | Bias | "No change" error | Forecast rises (10 cm+ in 7 days) that were too high |
|---|---|---|---|---|---|
| Isis | 251 | 5.2 cm | +4.3 | 3.7 | 88% |
| Godstow | 341 | 5.9 cm | +4.7 | 5.1 | 80% |
| Wallingford | 341 | 9.8 cm | +9.2 | 7.3 | 86% |

- Over a mostly low autumn the forecasts did worse than "no change", at every stretch.
- `hybrid_srh` since 30 Nov: error 8.4 / 9.0 / 13.4 cm, bias +8.1 / +9.0 / +13.3 (85 forecasts, two
  rises). On the same starts and rain the model before it, `hybrid_c1_ps`, would have been worse: +19% [−9, +36] / +32% [+13, +45] /
  +8% [−3, +28].
- **It was mostly the river model, not the rain.** Rerun with the rain that fell, `hybrid_srh`'s bias since 18 Oct goes from
  +4.9 / +4.6 / +9.6 to +4.4 / +4.1 / +9.4 cm. The ensemble-mean rain was about right overall (26 mm forecast in ten days,
  28 mm fell); since 30 Nov it was 20–35% too wet for the first week.
- **The rise of 17–21 Dec is the exception: there it was mostly the rain.** Forecasts made 4–9 days before had 28 mm; 22 mm fell.

  | 21 Dec, 18:00 UTC | River | `hybrid_srh`, forecast rain | with the rain that fell | Mix, forecast rain | with the rain that fell |
  |---|---|---|---|---|---|
  | Isis | 12 cm | 46 | 26 | 38 | 21 |
  | Godstow | 30 cm | 66 | 41 | 62 | 39 |
  | Wallingford | 32 cm | 87 | 52 | 82 | 48 |

## Why, and the design
The per-stretch hybrids turn D(t0) into a flow through the rating curve. While the weirs hold the river, D says nothing
about flow, and when a gauge datum moves the starting flow moves with it. The flow network starts from measured flows:

- **Five tributaries** (Thames to Farmoor, Evenlode, Cherwell, Ock, Thame), each with its own gauges and stores, each starting
  at its own flow. A reach store carries them to the stretch. One model for all three stretches; each is fed only by rain upstream.
- **Trained on flow back to 2001** as well as the differential from 2017.
- **The flow-to-differential curve updates itself**: a learned curve mixed with where the river has sat at each flow over the last
  60 days. On the held-out years this cut the error of that step by 4 / 9 / 26% at 7 days (Isis / Godstow / Wallingford); it also follows the Isis datum shift with no offset.
- **Why flows help**: isotonic fit of D on flow, cross-validated: Wallingford 7.2 cm on Farmoor, 3.3 on Sutton Courtenay + Thame;
  Isis 5.4 on Farmoor, 4.5 with the Cherwell.
- **Rules**: starts at the reading; more forecast rain never lowers it (exact, tested). The differential may drift to the curve in dry
  weather. Share of forecasts that climb over 1 cm in dry hours, mix against `hybrid_srh`: held-out years 0.1 / 1.4 / 0.9% against
  0.5 / 1.6 / 0.9%; 2026 0.8 / 0.3 / **27%** against 0.5 / 2.3 / 13%. Wallingford's are mostly 1-3 cm (over 3 cm: 4.1% against 4.3%), May to
  mid-August. The river itself climbs over 1 cm in dry weather there in 61% of the same windows (the weirs).
- `hybrid_flow` = half flow network (5 copies), half `hybrid_srh26`: `hybrid_srh`'s own recipe trained again on starts to 10 Dec 2026
  (5 copies, `train_flow_network.py retrain-main`; the Isis with its +4.5 cm input offset from Apr 2025, as it runs live).

Only gauges with a live feed are inputs: every EA qualified flow stopped on 15 Nov 2026.

## Protocol
Design choices used 2023 and Nov 2024 – Jan 2026 only (about 30 variants, one copy each; trained on 2001 – Oct 2024 without 2023).
Design, five copies and the 50/50 mix were then frozen, trained to 9 Jan 2026, and scored **once** on 2026. Both models got the same
corrected rain, and `hybrid_srh` its live +4.5 cm Isis offset from Apr 2025.

## Results: mix against `hybrid_srh`, mean error over ten days (90% range, resampling weeks)
| | Isis | Godstow | Wallingford |
|---|---|---|---|
| 2023 + Nov 2024 – Jan 2026, rain that fell | 3.72 → 3.07 cm, −18% [−21, −14] | 4.28 → 4.02, −6% [−10, −2] | 5.65 → 4.95, −12% [−16, −9] |
| Nov 2024 – Jan 2026, IFS forecast rain | 3.68 → 3.38, −8% [−12, −5] | 5.51 → 5.13, −7% [−11, −4] | 6.86 → 6.58, −4% [−8, −1] |
| **2026 (unseen), rain that fell** | 2.56 → 2.09, −19% [−23, −14] | 2.86 → 2.36, −18% [−23, −11] | 4.99 → 4.73, −5% [−10, +1] |
| of which 20 Jan – 30 Apr (high water) | −22% [−29, −15] | −17% [−20, −12] | −18% [−27, −8] |
| **18 Oct – 21 Dec 2026 live slots, forecast rain** | 6.0 → 4.8, −20% [−22, −16] | 6.5 → 5.6, −14% [−19, −9] | 10.4 → 8.9, −15% [−18, −11] |

- **Rises of 30 cm+** (held-out years): peak error 10.4 → 8.7 / 10.1 → 9.3 / 13.4 → 13.5 cm. High water (top fifth of levels):
  7.6 → 6.2 / 5.7 → 5.5 / 9.9 → 8.6 cm.
- **This autumn it is still too high**: bias +3.7 / +3.6 / +7.9 cm with forecast rain. Of the 10 cm+ rises it forecast, 79 / 64 / 74%
  were too high, and 3 / 2 / 14% never came (`hybrid_srh`: 90 / 67 / 80% and 12 / 5 / 26%).

## Retraining on the newer data (scored on 2026 after the frozen test above)
`hybrid_srh`'s recipe with starts to 9 Jan 2026 instead of Oct 2024. No options were tried, except that the Isis was run with and without
the live input offset (+3% and +6%); it is kept with it because the live run adds it. One copy for the Isis, two for the others, against the
live five. All 2026, rain that fell:

| | Isis | Godstow | Wallingford |
|---|---|---|---|
| Retrained `hybrid_srh` alone | +3% [−2, +8] | −13% [−21, −3] | −10% [−15, −5] |
| Mix, old `hybrid_srh` half (the frozen test) | −18% [−22, −14] | −18% [−23, −11] | −5% [−10, +1] |
| **Mix, retrained half** | 2.58 → 2.15 cm, −17% [−22, −12] | 2.86 → 2.19, −23% [−32, −12] | 4.99 → 4.47, −11% [−17, −3] |
| Mix, retrained half, 18 Oct – 21 Dec live slots, forecast rain | −15% [−24, −9] | −19% [−28, −11] | −20% [−27, −15] |

- Bias in the live slots goes from +4.9 / +4.6 / +9.6 cm (`hybrid_srh`) to +4.0 / +3.2 / +6.9.
- Rises of 20 cm+ in 2026, error in the 7-day peak: Godstow 10.2 → 10.2 cm (51 starts, 6 weeks), Wallingford 11.3 → 7.4 (97 starts, 9 weeks).
- Godstow's one 30 cm+ rise (peak 4 Dec, 9 starts on 27–29 Nov): over-forecast by 20 cm with the rain that fell, against 9 for `hybrid_srh`.

## Checks
- `flow_live.py`, given 45 days of data and the stored state, gives the study code's forecast to 0.0 cm; a full run on the 21 Dec 18:00 slot's
  archived rain works for all three stretches (likely range, step layer, flag outlook). Not yet run in CI with live rain.
  The retrained half was rechecked the same way after it was added: 0.0 cm.
- The saved copies of both halves are trained on starts to 10 Dec 2026, so no past period can test those exact weights; the tests above are
  of copies trained to 9 Jan 2026.
- Mean errors and the 2026 scores were recomputed from the raw files with separate code. All 135 tests pass.

## Known weaknesses
- **Wallingford at summer low water** is worse: May – Sep 2026 error 3.2 → 3.9 cm (+22%; +20% with the retrained half). The river was moved about 15 cm by the weirs
  in dry weather at the end of July; the network drifts back to its curve over about four days. Not fixed, because the only evidence
  is from the test year.
- **Godstow's one 30 cm+ rise of 2026** was over-forecast by more than `hybrid_srh` did (above). One event, so watch the next.
- **The network alone** beat the mix on the Isis and Godstow through 2026, but not in the held-out years. Kept at 50/50; the archive
  (`docs/archive/trial_flow`) will show.
- The step layer and official-flag model were fitted to the old hybrid's forecasts and are not refitted.

## Data faults found
- **Grimsbury rain** read 627 mm in Nov 2024 and 410 mm in Dec, 6–9x its neighbours. `gauge_qc` only catches gauges that read low.
  `flow_network.drop_over_reading` catches these; the main model does not use it yet.
- **Cassington flow** (Evenlode) is wrong from Dec 2022 to Feb 2024; left out of training.
- **Isis, 29 Apr – 7 May and 28 Nov 2026**: single-reading spikes to 0.36–0.38 m.

## Tried, no gain (one copy each, against the frozen set-up)
Upstream levels and soil moisture as extra inputs (worse by 2–3 points: they start in 2018, so they are blank for most of the training
record); no season input; fewer rain windows; 32, 64 or 256 hidden units instead of 128; more dropout or weight decay; 24 epochs
instead of 14; flow-loss weight 0.01–0.5.

# December 2026: Farmoor flow offline — estimate it from the other river gauges

`prediction/farmoor_fallback.py`, `models/farmoor_fallback.json` (`train_flow_network.py fit-farmoor`). Used by every model, the main
page's included, once Farmoor has been silent for over 6 h. Order: all gauges → four upstream levels (Cricklade, Hannington, Fairford,
Worsham) → three flows (Sutton Courtenay, Cherwell, Thame) → the differentials (as before) → forecast held.

Error of the estimate (RMSE in log flow), fitted to Oct 2024 without 2023, tested Nov 2024 – Dec 2026:

| Gap | Hold the last reading | Differentials (before) | All gauges | Upstream only | Flows only |
|---|---|---|---|---|---|
| 1 day | 0.306 | 0.308 | 0.269 | 0.268 | 0.291 |
| 7 days | 0.628 | 0.506 | 0.304 | 0.319 | 0.320 |
| 30 days | 1.053 | 0.612 | 0.331 | 0.344 | 0.335 |
| 7 days, Farmoor 15 m³/s or more | 0.590 | 0.244 | 0.089 | 0.126 | 0.078 |

Forecasts with Farmoor hidden for the 7 days before the start (80 starts, Nov 2024 – Jan 2026, rain that fell; ten-day error, cm,
Isis / Godstow / Wallingford; "all gauges" was available at every start):

| | Farmoor working | Hold | Differentials | All gauges |
|---|---|---|---|---|
| `hybrid_srh` | 3.18 / 3.82 / 4.91 | 3.33 / 4.08 / 5.00 | 3.09 / 3.82 / 5.04 | 3.08 / 3.85 / 4.84 |
| `hybrid_flow` | 2.72 / 3.44 / 4.43 | 3.50 / 4.07 / 4.86 | 2.85 / 3.65 / 4.59 | 2.71 / 3.49 / 4.44 |

- With the new estimate an outage costs `hybrid_flow` −1% [−4, +3] / +1% [−1, +4] / +0% [−2, +3].
- Against the differentials the gain in the forecast is −5% [−13, +2] / −4% [−11, +2] / −3% [−7, +0]: not clear of noise.
- Weak spot: below 5 m³/s the 7-day error is still 0.43 (differentials 0.63), partly because Farmoor itself is noisy there.
- Does not help if the EA's whole service is down, since every gauge comes from it. Not yet run against the live feeds.

**Speed (21 Dec 2026).** First live run with `hybrid_flow`: 100 s for the Isis trial, over 90 s of it waiting for the EA (levels fetched three
times in the run, flows with 30 s timeouts). Now levels are fetched once per run and shared, the flows are fetched in the background during the
main forecasts (last 3 days only, 12 s timeout, saved flows behind them), all rain members go through each reservoir copy in one pass
(`candidates.batch_paths`), and the network runs once for the three stretches. Computing on 2 cores without network: 25.1 → 3.7 s; members,
outcomes, stepped copies and flag outlook identical on the 21 Dec 18:00 slot.

**`hybrid_flow` on the main page (22 Dec 2026, Rob's call).** `MAIN_MODEL` for all three stretches; `/preview` shows the same forecast. It no
longer needs `hybrid_srh` to run first: the other stretches' differentials come from this run's own level fetch. If it fails, the page falls
back to `hybrid_srh`, then `hybrid_c1_ps`, with a note. Checked with full live runs in a separate copy: same forecast as the `/preview` route
to 0.000 cm; with the network's files removed, all three stretches showed `hybrid_srh`. To go back: `MAIN_MODEL` in `hybrid_live.py`.
`hybrid_srh` is no longer run live, but every archived slot keeps its rain (`data/forecast_archive`), so it can be rerun for comparison.
The "under the hood" panel on `/preview` is hidden: the new model does not fill it.

**Farmoor outages were hidden from every model.** `processing/cleaning.py` carries the last flow reading forward without limit, so `_live_flow`
never saw a gap when the feed still had older readings, and neither stand-in started. `live_frame` now keeps only hours the gauge
reported (`_only_measured_flow`). Full live run with Farmoor cut off for 3 days: estimated 19.8 m³/s (gauge 21.6, last reading carried
forward 17.7); mean forecasts within 0.9 / 1.9 / 0.8 cm of the run with Farmoor.
