# Earthquake magnitude from the first seconds of P-waves

COM4573 Artificial Neural Networks, Ankara University, Fall 2026-2027. Aibek Serikkali.

Estimates an earthquake's magnitude from the first 1-4 s of the P-wave recorded at one station in Türkiye, and compares
an MLP on 15 physics-based features, a 1D-CNN on the raw waveform, a Random Forest and classical formulas.
This is a study on past data, **not** a live early-warning system.

| Test MAE, 4 s window (4,867 records, 2022-2024) | Distance known | Distance not given |
|---|---|---|
| MLP | 0.183 | 0.201 |
| Random Forest | 0.183 | 0.203 |
| 1D-CNN | 0.197 | 0.221 |
| Classical formula (Pd / τc) | 0.278 | 0.302 |
| Always guess the mean | 0.321 | 0.321 |

Full method, results and limitations: [REPORT.md](REPORT.md).

## Run it

Python 3.10, run everything from this folder.

```
pip install -r requirements.txt
python src/03_pick_qc.py --selftest
python src/04_features.py --selftest
```

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `01_inventory.py` | match events with stations within 150 km | about a minute |
| 2 | `02_download.py` | download waveforms from Kandilli (resumable) | hours |
| 3 | `03_pick_qc.py` | find the P-wave, remove bad records | minutes |
| 4 | `04_features.py` | 15 features and CNN windows | minutes |
| 5 | `05_models.py` | train all models (`--quick` for a smoke test) | about 45 min on CPU |
| 6 | `06_evaluate.py` | metrics tables and figures | minutes |
| 7 | `07_large_events.py` | why large events are underestimated | minutes |
| 8, 9 | `08_phasenet_check.py`, `09_pn_robustness.py` | check the P-picker against PhaseNet (optional) | minutes |
| 10 | `10_report_checks.py` | confidence intervals, S-wave check | under a minute |
| 11 | `11_timing.py` | computing time per record | under a minute |
| 12 | `12_poster_figures.py` | poster figures | under a minute |
| 13 | `13_mw_only.py` | effect of mixing Mw and ML magnitudes | about 8 min |

Main settings (split years, seeds 0-4, network sizes, learning rate) are constants at the top of each script or in `05_models.py`.

## Data

- `data/afad_data.csv`: event list exported from the AFAD catalogue (deprem.afad.gov.tr), M >= 3.5, 2012-2024.
- `data/ko_channels.txt`: station list of the Kandilli (KOERI) network KO, doi 10.7914/SN/KO.
- `data/picks.csv`, `data/features.csv`: P-wave picks and the 15 features, included so that steps 6, 10 and 13 run without any download.
- Waveforms and CNN windows are not included; steps 1-4 rebuild them from the open KOERI FDSN service.
- Split: train 2012-2020, validation 2021, test 2022-2024. No earthquake is in two sets.
