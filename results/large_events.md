# Why are M>=6 events underestimated? (exploratory, src/07_large_events.py)

Evidence (4 s window unless stated; test = 2022-2024):
1. **Features flatten near M6.** Distance-corrected log Pd and log PGA rise steadily from M3.5 to M5.5-6, then stay flat above M6 (17 records with M>6 to 7): log Pd -2.37 (M5.5-6) vs -2.27 (M6-7); log PGA 1.79 vs 1.78; log band energy 3.54 vs 3.13. Only the two M7+ records (n=2) are higher. See results/figs/saturation.png.
2. **Not only a test-period problem.** Leave-one-event-out on the training-period M6.0-6.8 events: Random Forest error (pred-true) -0.15 to -1.35 for M6.0-6.6 events and -2.4 for the single-record M6.8 event; ridge -0.8 to -2.5.
3. **Longer windows help the biggest events.** MLP error on the M7.6 record: -2.6 (1 s) to -1.3 (4 s); on the M7.7 record: -1.8 to -1.3. This fits information about rupture size arriving after the first seconds, but only the M7.6 record supports it cleanly: the S wave probably arrives about 2.3 s after P in the M7.7 record (estimate, `src/10_report_checks.py`).
4. **Little large-event training data.** 29 train records at M6.0-6.8 (7 events, one of them 10 records), none above M7. Tree models cannot predict above the training maximum (M6.8) by construction.
5. **One test record is probably contaminated.** The M6.6 record (event 543431, KHMN) is 10 min 44 s after the M7.7 mainshock at the same station (01:28 vs 01:17 UTC), so the P wave arrives in the mainshock coda; its SNR is the lowest of the four (log10 SNR 0.95).

Cannot separate yet: true physical saturation vs model/training-range limits. The M>=6 test set is four records; M7+ is two records (one at 16 km, one at 148 km).
