# Earthquake magnitude from the first seconds of the P-wave: MLP vs 1D-CNN vs Random Forest

Retrospective single-station magnitude estimation, Türkiye 2012-2024. This is **not** an operational early-warning system: it uses a catalogue origin time to find the P wave, assumes the epicentral distance is known in one variant, and has no telemetry or computation delay.

## 1. What was done

| Item | As proposed | As done |
|---|---|---|
| Waveforms | AFAD TADAS | **Kandilli Observatory (KOERI) open FDSN service**, network KO, 3-component accelerometers, 100 Hz, converted to m/s² (TADAS was not reachable) |
| Events | TADAS metadata | AFAD catalogue export, 6,596 events, M≥3.5, 2012-2024 |
| P arrival | AFAD picks or PhaseNet | own STA/LTA + AIC picker on the vertical channel, searched near the expected P time |
| Models | 2 ANNs + Random Forest + empirical τc-Pd formula + mean | all of these, plus ridge and gradient boosting (gradient boosting dropped, §4) |
| Split | event-grouped, chronological | as proposed |

**Data funnel.** 29,208 event-station pairs within 150 km → 27,914 answered by the server (1,294 never answered, after server timeouts) → 19,145 had a usable record (about 29% returned no data, 2% had gaps) → 14,357 passed quality control (not clipped, SNR ≥ 3, clear P near the expected time).

| Split | Years | Records | Events |
|---|---|---|---|
| Train | 2012-2020 | 8,817 | 2,117 |
| Validation | 2021 | 673 | 184 |
| Test | 2022-2024 (incl. 2023 Kahramanmaraş) | 4,867 | 1,981 |

Magnitude range 3.5-7.7. Test records by magnitude: 3.5-4: 3,383; 4-4.5: 942; 4.5-5: 453; 5-6: 85; 6-7: 2; 7+: 2. Train has 29 records at M6.0-6.8 (7 events) and none above M7. Magnitude types: Mw about 80% in train, 64% in test (the rest ML).

## 2. Methods

- **Features (15)** from 1, 2, 3 or 4 s after the pick: peak displacement Pd, τc, PGA, PGV, CAV, integral of v², three band energies (0.5-2, 2-5, 5-15 Hz), dominant frequency, SNR, vertical/horizontal ratio, horizontal Pd, vertical peak velocity, log epicentral distance. Causal 0.075 Hz high-pass for integration. **τc** uses a 0.5 Hz high-pass with noise subtraction and is clipped to 0.05-5 s (see §6).
- **Scaling:** scalers fitted on training records only. The empirical formulas (M from log τc; M from log Pd and log distance) are refitted on training records only.
- **MLP:** 128-64-32, ReLU, batch norm, dropout 0.2, linear output, Huber loss (δ=0.5), Adam, early stopping on validation MAE (patience 15), 5 seeds.
- **1D-CNN:** raw baseline-removed 3-component window (zeroed after the window length, each channel peak-normalised) → four conv blocks (16-32-64-64 filters, kernel 7, batch norm, ReLU, max-pool after the first three) → global average pooling → concatenated with the log peak amplitude (and log distance in the "with distance" variant) → dense head; same loss/optimiser/early stopping, 5 seeds.
- **Random Forest** (300 trees, min leaf 3), **ridge** (penalty chosen on validation), **gradient boosting** (`HistGradientBoostingRegressor`).
- **With and without distance:** every feature model and the CNN were run both ways, because distance may not be known in the first seconds.
- **Metrics (test):** MAE, RMSE, R², % within ±0.5 units; bias by magnitude bin; MAE against window length. "±" below is the standard deviation across 5 seeds; it measures training randomness only, not data-sampling uncertainty.

## 3. Results

**Test MAE (magnitude units), mean predictor = 0.321 at every window**

Without distance:

| Model | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| τc formula | 0.312 | 0.307 | 0.304 | 0.302 |
| Ridge | 0.262 | 0.247 | 0.241 | 0.236 |
| Random Forest | 0.239 | 0.220 | 0.210 | 0.203 |
| Gradient boosting | 0.241 | 0.222 | 0.211 | 0.203 |
| **MLP** | 0.238 ± 0.002 | 0.220 ± 0.002 | 0.209 ± 0.003 | **0.201 ± 0.002** |
| 1D-CNN | 0.259 ± 0.004 | 0.238 ± 0.003 | 0.231 ± 0.006 | 0.221 ± 0.006 |

With distance:

| Model | 1 s | 2 s | 3 s | 4 s |
|---|---|---|---|---|
| Pd-distance formula | 0.297 | 0.287 | 0.280 | 0.278 |
| Ridge | 0.249 | 0.230 | 0.217 | 0.209 |
| Random Forest | 0.227 | 0.204 | 0.192 | **0.183** |
| Gradient boosting | 0.227 | 0.206 | 0.193 | **0.183** |
| MLP | 0.225 ± 0.002 | 0.204 ± 0.001 | 0.190 ± 0.001 | **0.183 ± 0.002** |
| 1D-CNN | 0.249 ± 0.006 | 0.223 ± 0.005 | 0.204 ± 0.004 | 0.197 ± 0.004 |

At 4 s with distance: RMSE 0.248, R² 0.67, 95% within ±0.5 for Random Forest and MLP (CNN: RMSE 0.274, R² 0.60, 94%). At 4 s without distance: RMSE 0.274, R² 0.60, 93% (MLP).

**Bias (pred - true) by magnitude bin, 4 s, no distance**

| Bin | n (test records) | MLP | Random Forest | CNN | τc formula |
|---|---|---|---|---|---|
| 3.5-4 | 3,383 | +0.04 | +0.05 | +0.03 | +0.16 |
| 4-4.5 | 942 | -0.23 | -0.22 | -0.25 | -0.30 |
| 4.5-5 | 453 | -0.40 | -0.38 | -0.46 | -0.78 |
| 5-6 | 85 | -0.53 | -0.55 | -0.68 | -1.35 |
| 6-7 | 2 | -1.56 | -1.60 | -2.20 | -2.53 |
| 7+ | 2 | -1.28 | -1.74 | -2.28 | -3.60 |

**M≥6 test records (error at 4 s, no distance)**: M6.4 / M6.6 / M7.6 / M7.7 — MLP -0.92 / -2.19 / -1.28 / -1.28; Random Forest -1.02 / -2.19 / -1.40 / -2.07; CNN -1.70 / -2.71 / -2.17 / -2.38. One record per event.

**Random Forest importance (4 s, with distance):** band energy 0.5-2 Hz 0.40, distance 0.15, Pd 0.15, horizontal Pd 0.04, SNR 0.04, τc 0.04, PGV 0.03.

**Mw vs ML (4 s, MLP, no distance):** MAE 0.220 on Mw events vs 0.168 on ML events (Mw events are also larger on average).

## 4. Answers to the proposal's questions

1. **Do learned waveform features beat physics-based ones?** No. The CNN is 0.02 MAE worse than the MLP at 4 s (0.221 vs 0.201 without distance; 0.197 vs 0.183 with), consistently across windows and seeds. It is clearly better than the empirical formulas. Caveats: architecture and input representation differ at once, and the CNN had very little tuning.
2. **Do the ANNs beat the Random Forest and the empirical formula?** They beat the formulas by a wide margin (0.201 vs 0.302 at 4 s, no distance). They do **not** beat the Random Forest: the MLP and Random Forest are tied (differences of 0.002 or less). Resampling the test events 1,000 times (`src/10_report_checks.py`, 4 s) gives these MAE differences to the Random Forest, with 95% intervals:

   | Model - Random Forest | With distance | Without distance |
   |---|---|---|
   | MLP | -0.001 [-0.003, +0.001] | -0.002 [-0.004, +0.001] |
   | 1D-CNN | +0.013 [+0.009, +0.018] | +0.019 [+0.014, +0.025] |

   The MLP intervals include zero (a tie); the CNN intervals do not (the CNN is worse).
3. **Gradient boosting.** Kept only if it beat the Random Forest on validation. It wins 4 of 8 (variant, window) cells, by 0.005 MAE or less. That is a tie, so it is dropped from the conclusions (its numbers are shown above for completeness).
4. **Value of distance.** Adding distance lowers MAE for every feature model, for example Random Forest 0.203 → 0.183 and MLP 0.201 → 0.183 at 4 s (about 10%). Without distance the models still beat the mean predictor (0.201 vs 0.321), so the task is learnable without it, but the best accuracy needs it.
5. **Window length.** MAE falls monotonically from 1 s to 4 s for every model (MLP with distance 0.225 → 0.183). The gain is largest between 1 and 2 s.
6. **Feature importance.** The 0.5-2 Hz band energy dominates (0.40), ahead of distance and Pd. τc is weakly useful here (importance 0.04; its formula is barely better than the mean predictor).
7. **Saturation.** Large events are underestimated and the bias grows with magnitude (table above). Diagnostics (`results/large_events.md`, `results/figs/saturation.png`):
   - distance-corrected Pd and PGA at 4 s rise up to about M5.5-6 and then flatten for M6-7;
   - leave-one-event-out on the training-period M6.0-6.8 events also underestimates (Random Forest -0.15 to -2.4), so it is not only a test-period effect;
   - the error on the M7+ records shrinks with longer windows (MLP, M7.6: -2.6 at 1 s to -1.3 at 4 s); only the M7.6 record supports this cleanly, because the S wave probably arrives inside the M7.7 record's 4 s window (§6);
   - tree models cannot predict above the training maximum (M6.8) by construction.

   These fit saturation in the first seconds plus a small large-event sample, but the two cannot be separated with four test records.

### Mixed magnitude scales (Mw and ML)

The target mixes Mw and ML without conversion (Mw is about 80% of training and 64% of test records). To test whether this matters, `src/13_mw_only.py` trained the MLP and Random Forest (4 s, 5 seeds) on Mw records only and compared them with mixed training on the same 3,096 Mw test records. "Mixed, same size" uses a random mixed training set as small as the Mw one.

| MAE on Mw test records | Mixed (8,817) | Mixed, same size (7,065) | Mw only (7,065) | Mw only - mixed [95% interval] |
|---|---|---|---|---|
| MLP, distance | 0.199 | 0.199 | 0.198 | -0.001 [-0.003, +0.000] |
| Random Forest, distance | 0.196 | 0.198 | 0.194 | -0.002 [-0.003, -0.000] |
| MLP, no distance | 0.220 | 0.224 | 0.218 | -0.002 [-0.003, -0.001] |
| Random Forest, no distance | 0.219 | 0.220 | 0.217 | -0.002 [-0.004, -0.001] |

One scale helps slightly (at most 0.0024 MAE), far less than the gaps between model families, and the MLP and Random Forest stay within 0.004 of each other. So mixing the scales does not drive the conclusions. The CNN was not retrained, and this does not test a conversion of ML to Mw.

### P-picker robustness check (SeisBench PhaseNet)

On 2,000 sampled records (`src/08_phasenet_check.py`), SeisBench's pretrained PhaseNet (INSTANCE weights, searched in the same ±3 s window as my picker) picks a median 0.08 s earlier than my STA/LTA + AIC picker on records that passed QC: 51% agree within 0.1 s, 76% within 0.2 s, 91% within 0.5 s. The gap grows with noise (0.00 s at SNR above 100, 0.16 s at SNR below 5), so my picker is slightly late on weak records. PhaseNet also finds a P arrival in 69% of the low-SNR and 28% of the no-trigger records my QC rejected, so it is more sensitive; the dataset is limited to records with a clear P wave. `src/09_pn_robustness.py` recomputed all features with PhaseNet's pick (used for 14,060 of 14,357 records, mine otherwise) and retrained the Random Forest (one seed, same split):

| Window | With distance: my picks → PhaseNet | Without distance: my picks → PhaseNet |
|---|---|---|
| 1 s | 0.227 → 0.223 | 0.239 → 0.237 |
| 2 s | 0.204 → 0.202 | 0.220 → 0.218 |
| 3 s | 0.192 → 0.190 | 0.210 → 0.209 |
| 4 s | 0.184 → 0.181 | 0.203 → 0.201 |

Test MAE improves by 0.001-0.004 with PhaseNet picks, in every cell. That is small compared with the gaps between model families, so the conclusions do not depend on the picker; the models other than the Random Forest were not rerun. The check shares the catalogue-origin-time search window with my picker, so it says nothing about picking without an origin time, and the PhaseNet weights come from other sensors and regions, so it is a second opinion, not ground truth.

## 5. Related work (indicative only: datasets, windows and magnitude ranges differ, nothing was re-run)

| Study | Data, window | Reported | Relation to this work |
|---|---|---|---|
| [Zhu et al. 2021](https://doi.org/10.3389/feart.2021.653226) (DCNN-M) | Japan K-NET, M3-7.4, 3 s after P, CNN on 12 P-wave parameters | test error std 0.31; Pd method 0.42, τc method 1.56 | closest design, but they split **records** at random (one event can be in train and test) and correct amplitudes for distance. Ours at 3 s with distance: error std 0.25 (MLP), 0.26 (Random Forest); Pd formula 0.36; τc formula (no distance) 0.41 |
| [CREIME, Chakraborty et al. 2022](https://doi.org/10.1029/2022JB024595) | STEAD / INSTANCE, 1-2 s of P in a 5.12 s window, single station | MAE 0.46 / 0.54, error std 0.60 / 0.69; some underestimation above M5.5 | shorter P window, global and Italian data |
| [MagNet, Mousavi and Beroza 2020](https://doi.org/10.1029/2019GL085976) | STEAD, single station, up to 30 s including the S coda | error std about 0.2 | not early-warning constrained |
| [Münchmeyer et al. 2021](https://doi.org/10.1093/gji/ggab139) (magnitude and location transformer) | multi-station; Italy, Chile, Japan | the basic model systematically underestimates large events; they attribute this mainly to too little training data, and transfer learning reduces it | same large-event behaviour; supports the "few large training events" explanation in §4 |
| [Fahim et al. 2026](https://arxiv.org/abs/2605.22836) (preprint) | South Asia, 7,318 events, first 7 s, vertical component, single station, 5 magnitude classes | best model (Transformer) 76% accuracy; 5 of 8 M≥7 test events classified correctly, errors biased low | milder large-event underestimation with a longer window; also a very small M≥7 sample |
| [Türkmen et al. 2025](https://doi.org/10.1007/s10518-025-02327-2) (METU; read as [arXiv:2405.18451v1](https://arxiv.org/abs/2405.18451v1)) | AFAD strong motion 2012-2018, 36,418 records, 3,655 events; 27,185 records within 110 km used; 15-60 s windows, single station | mean **epicentre** error 65-75 km on all records, 53-62 km with SNR > 25 dB (17-18% lower on average) | the AFAD waveforms we could not access; also a chronological split; different target (location, not magnitude) |

Error std ignores bias, so it flatters models that underestimate: on our M≥4.5 test records at 3 s, the MLP and Random Forest have std 0.33-0.36 but a mean error of -0.34 to -0.42, and the constant mean predictor also has std 0.35.

**Türkiye-specific magnitude work.** I found no published machine-learning magnitude regressor *trained* on Turkish accelerograms (not proof that none exists). Two related studies: [Li et al. 2024](https://doi.org/10.5194/se-15-197-2024) applied the pretrained CREIME model to the 2023 Kahramanmaraş aftershocks and saw underestimation against the catalogue; [Tezel and Gluyas 2026](https://doi.org/10.3390/app16126000) estimated Mwp (a formula, not machine learning) from AFAD strong motion for the 2025 Marmara Sea earthquake.

**How these were checked (22 December 2026).** Numbers were compared with the full text of the open-access article (Zhu) or the arXiv version (CREIME, MagNet, Münchmeyer, Fahim, Türkmen). The published journal versions of CREIME, MagNet, Münchmeyer and Türkmen were not opened, so their final numbers could differ. For the two Türkiye-specific studies, only the relevant passages (Li) and the abstract (Tezel) were read.

## 6. Limitations

- **Four M≥6 test records** (two at M7+). Large-event results are case studies, not statistics. One of them (M6.6 at KHMN) was recorded 11 minutes after the M7.7 mainshock at the same station and may be contaminated by its coda.
- **Small validation set** (673 records; 21 at M4.5-5), so early stopping and the gradient boosting decision are noisy.
- **Test set dominated by the 2023 aftershock sequence**, with many records per event; records from one event are not independent, and only one train/validation/test split was run. Event-resampling intervals were computed only for the 4 s MAE differences to the Random Forest (§4); they do not cover a different split or time period.
- **Narrow magnitude range** (most events M3.5-4), so absolute MAE differences are small; compare against the mean predictor (0.321).
- **Mixed magnitude types** (Mw and ML; the effect on MAE is at most 0.0024 for the MLP and Random Forest, §4); catalogue magnitudes carry their own errors, and one record (event 543693, catalogue M4.6, peak acceleration 1.4 m/s²) looks like a catalogue error.
- **Retrospective setting.** P-pick search windows use the catalogue origin time and epicentral distance, which a real system would not have; distance is assumed known in the "with distance" variant; telemetry and picking-delay are not modelled. Computing itself is short: picking, features and MLP prediction take about 10 ms per record (median, one CPU thread, `src/11_timing.py`), on top of the 1-4 s of signal. Weak records are picked up to about 0.4 s later than clean ones.
- **Data coverage.** Kandilli's network is sparser than TADAS; about 30% of requested records had no data; 1,294 pairs were never retried.
- **S waves inside the window.** With a simple velocity model (Vp 6 km/s, Vp/Vs 1.73), the S wave is expected within 4 s of P for 381 of 4,867 test records (7.8%), so these windows are not pure P wave. They include the M7.7 record (S about 2.3 s after P) and the M6.6 record (about 3.0 s). Without these records the 4 s MAE is almost unchanged and the ranking is the same (with distance: MLP 0.183, Random Forest 0.183, CNN 0.195; without: 0.198, 0.198, 0.216).
- **Site effects** are not modelled, and the CNN was tuned very little.

## 7. Things that went wrong and were fixed

- Picks sat about 1 s after the expected P time. On clean records the energy onset matches the pick to 0.01 s, so the offset comes from the catalogue origin time and the simple 6 km/s velocity model; the expected time was recentred.
- With a 0.075 Hz high-pass, τc fell with magnitude (low-frequency noise). τc now uses a 0.5 Hz high-pass and noise subtraction.
- That fix produced undefined τc values (about 0.1% of records, from 1e-15 to 1e10), which flattened the τc baseline and distorted ridge and the MLP. τc is now clipped to 0.05-5 s (about 11% of records at 1 s, 3% at 4 s hit a bound) and all models except the CNN were retrained.

## 8. Reproducing

Python 3.10; `pip install -r requirements.txt` (exact versions). Run from the project folder:

```
python src/01_inventory.py          # event-station pairs within 150 km (needs data/afad_data.csv and data/ko_channels.txt)
python src/02_download.py           # resumable Kandilli download (hours)
python src/03_pick_qc.py            # picks and quality control (python src/03_pick_qc.py --selftest)
python src/04_features.py           # features and CNN windows (--selftest)
python src/05_models.py             # all models, about 45 min on CPU (--quick for a smoke test)
python src/06_evaluate.py           # tables and figures in results/
python src/07_large_events.py       # large-event diagnostics
python src/08_phasenet_check.py     # optional: compare picks with SeisBench PhaseNet (pip install seisbench)
python src/09_pn_robustness.py      # optional: rerun Random Forest on PhaseNet picks
python src/10_report_checks.py      # event-resampling intervals and S-wave check
python src/11_timing.py             # computing time per record
python src/12_poster_figures.py     # figures used on the poster
python src/13_mw_only.py            # effect of mixed Mw/ML magnitudes, about 8 min
```

`data/ko_channels.txt` is the Kandilli station list (`http://eida.koeri.boun.edu.tr/fdsnws/station/1/query?channel=HN?&level=channel&format=text&starttime=2012-01-01&endtime=2025-01-01`).
