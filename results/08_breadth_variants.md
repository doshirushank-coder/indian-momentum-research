# 8. Breadth-gate variants

**Question.** Is the 60% breadth gate a good choice, or would another market gate do better? Robustness only; the
frozen strategy is unchanged.

**Setup.** Walk-forward 2017-2025, price-only prices with dividend cash, same yearly models and rules, ₹10 lakh. Only the
gate changes. Nine variants: fixed thresholds 30-70%; R1 = on if breadth ≥ 60%, or ≥ 40% and up at least 15 points from
its 20-session low; R2 = on if breadth ≥ 40% and above its 10-session average. Decision rule fixed in advance: better
only if it beats 60% in at least 4 of 5 equal blocks of the test period, its month-block bootstrap 95% range for the
annual return difference (2,000 resamples) is above zero, and its max drawdown is no more than 3 points worse.

| Variant | CAGR | Max DD | Annual Δ vs 60% (95% range) | Blocks won of 5 | Max DD Δ |
|---|---:|---:|---|---:|---:|
| 30% | 37.2% | −28.7% | +1.5 (−5.8 to +9.3) | 2 | −18.0 |
| 40% | 38.1% | −21.1% | +2.0 (−4.8 to +9.1) | 2 | −10.3 |
| 50% | 32.8% | −18.7% | −2.1 (−7.6 to +3.4) | 2 | −7.9 |
| 55% | 29.0% | −14.3% | −5.2 (−9.7 to −0.1) | 1 | −3.5 |
| **60% (frozen)** | **35.8%** | **−10.7%** | baseline | — | — |
| 65% | 28.0% | −15.5% | −6.1 (−10.2 to −1.7) | 1 | −4.7 |
| 70% | 23.2% | −9.6% | −10.1 (−15.9 to −4.2) | 1 | +1.1 |
| R1 | 36.9% | −19.5% | +1.0 (−4.9 to +7.4) | 2 | −8.8 |
| R2 | 25.9% | −29.8% | −7.6 (−15.5 to +0.7) | 1 | −19.0 |

Bear phases (return, gate-on episodes that lost money within 20 sessions): R1 — 2018 +3.9% (2 of 5), COVID 2020
+35.8% (1 of 2), 2022 +17.0% (6 of 11), Sep 2024–Mar 2025 −11.8% (5 of 8); R2 — 2018 +8.5% (3 of 7), COVID +20.2%
(1 of 6), 2022 +37.3% (4 of 13), Sep 2024–Mar 2025 −17.7% (9 of 10).

**Findings.** No variant passes; the 60% gate is kept. Looser gates (30-40%, R1) earn about the same or slightly more,
not significantly, with roughly double the drawdown; stricter gates earn clearly less. 55% and 65% are both worse than 60%,
so 60% sits on a narrow optimum and its edge over its neighbours should not be over-read. Nine variants were tested.
