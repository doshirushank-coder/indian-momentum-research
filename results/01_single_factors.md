# 1. Single-factor study

**Question.** Which single factors, measured at the signal close, separate candidate trades that reach their target from
those that do not?

**Setup.** 689,124 candidate stock-days, 2012 to the study cutoff (2025-11-23). Each factor is tested alone with a
one-variable logistic model on held-out data (blocked 5-fold cross-validation with a 60-session purge, and walk-forward
2017-2025). Label: the stop/target pair chosen inside each training fold; the next-average stop with the monthly R3 target
was chosen in every fold. Missing values form their own group.

**Top factors (blocked cross-validation, all candidates, held-out AUC):**

| Rank | Factor | AUC | Mean R, top quintile minus bottom |
|---:|---|---:|---:|
| 1 | Close relative to monthly resistance R2 | 0.6300 | +0.0773 |
| 2 | Close relative to monthly resistance R1 | 0.6288 | +0.0605 |
| 3 | Distance to monthly R3 | 0.6218 | −0.0767 |
| 4 | Distance below the 52-week high | 0.6192 | −0.2709 |
| 5 | Extension above the 50-day SMA in ATR | 0.6139 | +0.2997 |
| 6 | Close relative to the 50-day EMA | 0.6103 | +0.2848 |
| 7 | Close relative to the monthly pivot P | 0.5710 | +0.0627 |
| 8 | Breadth (% of universe above the 50-day EMA) | 0.5706 | +0.3815 |
| 9 | 60-day efficiency (net move / total movement) | 0.5663 | +0.2606 |
| 10 | Nearest support type | 0.5660 | — |

Walk-forward results rank the same factors near the top (for example 52-week-high distance 0.6129, extension 0.6055,
close vs 50-day EMA 0.5994, breadth 0.5682).

**Findings.**
- The strongest single factors describe where price sits against monthly pivot resistances and trend extension.
- No single factor exceeds an AUC of about 0.63; the information is spread across many factors.
- A factor that ranks hit probability well can rank realised R poorly (distance to R3 has a negative R spread): nearer
  targets are hit more often but pay less.
