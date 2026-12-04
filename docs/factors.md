# Factor dictionary

689,124 unique candidate stock-days across 2,018 ISINs, 2012-01-02 through 2025-11-20. The 110 factors use daily data through the ML study cutoff of 2025-11-23.

All percentages use percentage points. RVOL, ATR multiples and columns described as fractions are ratios. Entry-month pivots use the developing pivot forecast in its published forecast window and confirmed levels otherwise.

Each recent-pattern flag covers the signal session and the preceding 5 market sessions. Strengths describe the latest qualifying stock bar. An absent pattern has a false flag and empty strengths. A missing bar still consumes a market session. Active observations and events require detector version 1.25% average ATR gate on their observation date. Both resistance fits use the adjusted open and close. For the fake-breakout factor, breakouts include detector base, double-bottom and inverse-H&S events, a close above the prior active flag's pole top, or above prior horizontal or projected falling resistance. The red day is dated when it closes. Volume factors are empty during exchange-switch warm-up.

Short-horizon ranks use traded stocks with valid adjusted close endpoints. Thin-market dates in RS rating have empty ranks. Breadth denominators include every liquidity universe member on the date, including members with unavailable readings. A wholly unobserved market or sector has an empty percentage. Sector breadth uses sector map industry label even when that sector has no mapped index. sector map supplies a single retrospective sector mapping. Historical reclassifications and missing coverage limit sector comparisons.


| Name | Definition | Source | Missing rows | Missing rate |
| --- | --- | --- | ---: | ---: |
| `isin` | Stock identity, paired with date as the unique row key. | candidates | 0 | 0.0000% |
| `date` | Signal session at the close, Asia/Kolkata. | candidates | 0 | 0.0000% |
| `size_group` | the size groups large, mid or small group effective on the signal date. | candidates | 0 | 0.0000% |
| `rider_name` | Fastest respected channel average, including the weaker EMA100 rider. | candidates | 535,993 | 77.7789% |
| `near_channel_lower` | Close from 0% through 3% above channel_lower, inclusive. | candidates | 0 | 0.0000% |
| `near_rider` | Close from 0% through 3% above rider, inclusive. | candidates | 0 | 0.0000% |
| `near_pivot_P` | Close from 0% through 3% above pivot_P, inclusive. | candidates | 0 | 0.0000% |
| `near_ema_21` | Close from 0% through 3% above ema_21, inclusive. | candidates | 0 | 0.0000% |
| `near_wma_50` | Close from 0% through 3% above wma_50, inclusive. | candidates | 0 | 0.0000% |
| `near_ema_50` | Close from 0% through 3% above ema_50, inclusive. | candidates | 0 | 0.0000% |
| `ma_stack_separate` | Strictly descending EMA10, EMA14, EMA21, WMA50, EMA50, EMA100, EMA200. | core indicators | 0 | 0.0000% |
| `bars_since_wma_ema_cross` | Stock bars since the last WMA50/EMA50 cross in either direction. | core indicators | 1,972 | 0.2862% |
| `distance_52w_high` | Percent below the highest close in the trailing 52 calendar weeks. | core indicators | 0 | 0.0000% |
| `extension_atr` | (Close − SMA50) / Wilder ATR14. | core indicators | 0 | 0.0000% |
| `atr_pct` | 100 × Wilder ATR14 / close. | core indicators | 0 | 0.0000% |
| `avg_traded_value` | Mean native close × volume over 30 valid daily bars, in rupees. | core indicators | 1,240 | 0.1799% |
| `wma50_above_ema50` | WMA50 strictly greater than EMA50. | core indicators | 0 | 0.0000% |
| `close_vs_ema50_pct` | 100 × (close / EMA50 − 1). | core indicators | 0 | 0.0000% |
| `stage_2` | the study rules broad Stage 2 gate, including the 20-bar SMA200 rise and proximity to the 52-week high. | core indicators | 0 | 0.0000% |
| `up_down_volume_ratio` | Total up-close volume / total down-close volume in 50 bars. | volume features | 1,336 | 0.1939% |
| `pp_signal` | Up-close day with volume above the highest down-day volume of the previous 10 bars. | volume features | 1,266 | 0.1837% |
| `relative_volume` | Volume / its 20-bar arithmetic mean, including the current bar. | volume features | 1,250 | 0.1814% |
| `dry_up_red_day` | Down-close day with relative volume ≤ 0.5. | volume features | 1,252 | 0.1817% |
| `dry_up_in_base` | At least one dry red day from volume features base start through today. | volume features | 466,442 | 67.6862% |
| `strong_red_day` | Down-close day with relative volume ≥ 2. | volume features | 1,252 | 0.1817% |
| `strong_red_in_base` | At least one volume features strong red day in the current volume features base. | volume features | 466,497 | 67.6942% |
| `strong_red_last_20` | At least one volume features strong red day in the last 20 bars. | volume features | 1,686 | 0.2447% |
| `strong_red_last_40` | At least one volume features strong red day in the last 40 bars. | volume features | 1,953 | 0.2834% |
| `volume_high_year` | Volume strictly above all of the preceding 251 bars. | volume features | 2,085 | 0.3026% |
| `volume_high_ever` | Volume strictly above all preceding observed bars. | volume features | 1,250 | 0.1814% |
| `shakeout_day` | Low below WMA50 and close above WMA50. | volume features | 0 | 0.0000% |
| `fake_breakout_day` | volume features up-close return above 1.5 × ATR14 / close with RVOL ≤ 1.5. | volume features | 1,252 | 0.1817% |
| `strong_red_atr` | Close below previous close by strictly more than today's ATR14, with RVOL ≥ 2. | volume features RVOL + core indicators ATR14 | 1,252 | 0.1817% |
| `channel_valid` | the tuned channel fit selected a valid rising channel. | channel fit + candidates | 0 | 0.0000% |
| `channel_scale` | Selected log or linear fit. | channel fit + candidates | 162,485 | 23.5785% |
| `channel_position` | (Close − lower line) / (upper line − lower line) at the signal close. | channel fit + candidates | 162,485 | 23.5785% |
| `channel_slope_pct` | One fitted bar of rise in percent. Linear uses slope / close, log uses exp(slope) − 1. | channel fit + candidates | 162,485 | 23.5785% |
| `channel_travel` | Fitted slope × bars since start / width, in the selected scale. | channel fit + candidates | 162,485 | 23.5785% |
| `channel_width_atr` | (Upper line − lower line) in rupees / ATR14 in rupees. | channel fit + candidates | 162,485 | 23.5785% |
| `rider_touches` | Confirmed swing lows in the rider's configured touch band since its window/reset. | channel fit + candidates | 535,993 | 77.7789% |
| `nearest_support` | Highest positive candidate support at or below close. Ties follow the candidate support order. | channel fit + candidates | 0 | 0.0000% |
| `support_distance_pct` | 100 × (close / nearest eligible support − 1). | channel fit + candidates | 0 | 0.0000% |
| `support_distance_atr` | (Close − nearest eligible support) / ATR14. | channel fit + candidates | 0 | 0.0000% |
| `pivot_expansion` | R5 rises and S5 falls versus the preceding pivot month. | monthly pivots | 1 | 0.0001% |
| `pivot_contraction` | R5 falls and S5 rises versus the preceding pivot month. | monthly pivots | 1 | 0.0001% |
| `pivot_mixed` | Comparable R5/S5 levels satisfy neither strict regime. | monthly pivots | 1 | 0.0001% |
| `entry_pivot_contraction_streak` | Number of consecutive contraction months ending in the entry pivot month. | monthly pivots | 1 | 0.0001% |
| `close_vs_P_pct` | 100 × (close / entry-month P − 1). | monthly pivots | 0 | 0.0000% |
| `close_vs_R1_pct` | 100 × (close / entry-month R1 − 1). | monthly pivots | 0 | 0.0000% |
| `close_vs_R2_pct` | 100 × (close / entry-month R2 − 1). | monthly pivots | 0 | 0.0000% |
| `distance_to_R3_pct` | Signed upside to the entry-month R3, 100 × (R3 / close − 1). | monthly pivots | 0 | 0.0000% |
| `base_length` | Bars from volume features swing top through the signal bar, inclusive. | volume features base_start + adjusted prices closes | 466,226 | 67.6549% |
| `base_depth_pct` | 100 × (1 − lowest base close / swing-top high). | volume features base_start + adjusted prices closes | 466,226 | 67.6549% |
| `base_tightness_pct` | Base closing range, 100 × (highest base close / lowest base close − 1). | volume features base_start + adjusted prices closes | 466,226 | 67.6549% |
| `rs_rating` | Exact cross-sectional MAPRS rating (1–99), with thin-date masking. | RS rating daily RS | 5,631 | 0.8171% |
| `rs_new_high` | Split-consistent RS line equals or exceeds its trailing 40-bar high. | RS rating daily RS | 26,888 | 3.9018% |
| `rs_new_high_before_price` | RS line at a 40-bar high while the split-consistent close is below its own high. | RS rating daily RS | 26,888 | 3.9018% |
| `rs_rank_1m` | Same-day percentile rating (1–99) of 21-stock-bar adjusted return across traded equities. | adjusted prices closes + RS rating rank convention | 13 | 0.0019% |
| `rs_rank_3m` | Same-day percentile rating (1–99) of 63-stock-bar adjusted return across traded equities. | adjusted prices closes + RS rating rank convention | 13 | 0.0019% |
| `industry` | Stock's ChartsMaze sector label from sector map. | sector map labels | 55,568 | 8.0636% |
| `sector_in_momentum` | Mapped sector index has EMA21 > WMA50 > EMA50. | sector map/the size groups index mapping + the index momentum | 306,198 | 44.4329% |
| `sector_above_50ema` | Mapped sector index closes above EMA50. | sector map/the size groups index mapping + the index momentum | 306,198 | 44.4329% |
| `size_in_momentum` | Mapped size index has EMA21 > WMA50 > EMA50. | sector map/the size groups index mapping + the index momentum | 1 | 0.0001% |
| `size_above_50ema` | Mapped size index closes above EMA50. | sector map/the size groups index mapping + the index momentum | 1 | 0.0001% |
| `breadth_above_ema50_pct` | Percent of that day's universe members observed closing above their EMA50. | liquidity universe membership + adjusted prices/core indicators/RS rating/sector map | 0 | 0.0000% |
| `breadth_rs_high_pct` | Percent of that day's universe members with an RS-line new high. | liquidity universe membership + adjusted prices/core indicators/RS rating/sector map | 5,852 | 0.8492% |
| `sector_rs_above_80_pct` | Percent of liquidity universe members in the candidate's sector with exact RS rating > 80. | liquidity universe membership + adjusted prices/core indicators/RS rating/sector map | 55,569 | 8.0637% |
| `atr_pct_50` | Trailing 50-bar average of 100 × ATR14 / close (at least 20 observed values). | pattern detectors.detect | 0 | 0.0000% |
| `efficiency_60` | Absolute 60-bar net price change divided by the sum of absolute daily changes. | pattern detectors.detect | 0 | 0.0000% |
| `flag_event` | Recent volatility-qualified onset of a pattern detectors flag. | pattern detectors.detect | 0 | 0.0000% |
| `resistance_event` | Recent volatility-qualified appearance or level change of horizontal resistance. | pattern detectors.detect | 0 | 0.0000% |
| `falling_resistance_event` | Recent volatility-qualified establishment of a falling resistance line. | pattern detectors.detect | 0 | 0.0000% |
| `base_active` | Recent active detector base, including the signal day. | pattern detectors.detect | 0 | 0.0000% |
| `base_breakout` | Recent close above the preceding active base's swing top. | pattern detectors.detect | 0 | 0.0000% |
| `flag_active` | Recent active detector pole and consolidating flag. | pattern detectors.detect | 0 | 0.0000% |
| `double_bottom_active` | Recent confirmed double-bottom breakout above its middle peak. | pattern detectors.detect | 0 | 0.0000% |
| `inverse_hs_active` | Recent confirmed inverse-head-and-shoulders neckline breakout. | pattern detectors.detect | 0 | 0.0000% |
| `resistance_active` | Recent intact horizontal resistance near the 52-week high. | pattern detectors.detect | 0 | 0.0000% |
| `falling_resistance_active` | Recent intact descending line through confirmed swing highs. | pattern detectors.detect | 0 | 0.0000% |
| `base_uptrend` | At the latest active base, close > EMA50 > SMA200 and EMA21 > EMA50. | pattern detectors.detect | 405,762 | 58.8808% |
| `base_strong_red` | Count of refined strong red days from the latest active base's start. | pattern detectors.detect | 406,148 | 58.9369% |
| `base_strong_red_prev` | Count of refined strong red days in the base preceding its latest breakout. | pattern detectors.detect | 672,820 | 97.6341% |
| `base_breakout_rvol` | RVOL on the latest base breakout day. | pattern detectors.detect | 672,813 | 97.6331% |
| `base_breakout_rvol_ok` | Latest base breakout RVOL meets the configured minimum. | pattern detectors.detect | 672,813 | 97.6331% |
| `pole_flag_ratio` | Pole height divided by fitted flag-channel width. | pattern detectors.detect | 610,090 | 88.5312% |
| `pole_bars` | Bars from pole low to pole top. | pattern detectors.detect | 610,090 | 88.5312% |
| `pole_gain` | Pole high / pole low − 1, as a fraction. | pattern detectors.detect | 610,090 | 88.5312% |
| `flag_retrace` | Retracement from pole top to the lowest flag close / pole height. | pattern detectors.detect | 610,090 | 88.5312% |
| `flag_double_bottom` | Two similar confirmed swing lows in the lower third of the flag. | pattern detectors.detect | 610,090 | 88.5312% |
| `db_bars` | Bars between the two double-bottom troughs. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_uptrend` | Close above SMA200 at the first bottom. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_near_top` | Middle peak within 15% of the trailing 252-bar high. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_weekly` | Bottoms ≥ 15 bars apart and shortest leg ≥ 2 × sqrt(5) daily ATRs. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_heavy_red` | Red volume above the available preceding green-day volumes (up to three), per the pattern detector. | pattern detectors.detect | 665,094 | 96.5130% |
| `db_min_leg_atr` | Shortest of the first decline, middle upswing and second decline, in second-bottom ATRs. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_tilt_atr` | Signed change from the first wick low to the second, in second-bottom ATRs. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_align_atr` | Absolute difference between the bottom-line and top-line slopes times the trough spacing, in second-bottom ATRs. The tops are the preceding high and the middle peak. | pattern detectors.detect | 664,992 | 96.4982% |
| `db_peak_vs_close` | Middle peak / breakout close. | pattern detectors.detect | 664,992 | 96.4982% |
| `ihs_span` | Bars from left shoulder to right shoulder. | pattern detectors.detect | 682,171 | 98.9910% |
| `ihs_head_depth` | Fractional head depth below the lower of the two shoulders. | pattern detectors.detect | 682,171 | 98.9910% |
| `ihs_neck_vs_close` | Projected neckline / breakout close. | pattern detectors.detect | 682,171 | 98.9910% |
| `ihs_grade` | Detector grade of the latest neckline breakout (3 clear, 2 okay, 1 loose, 0 unavailable). | pattern detectors.detect | 682,171 | 98.9910% |
| `ihs_min_leg_atr` | Smallest inverse-head-and-shoulders leg in right-shoulder ATRs. | pattern detectors.detect | 682,171 | 98.9910% |
| `ihs_weekly` | Shoulders ≥ 15 bars apart and smallest leg ≥ 2 × sqrt(5) daily ATRs. | pattern detectors.detect | 682,171 | 98.9910% |
| `res_touches` | Confirmed swing highs in the horizontal resistance cluster. | pattern detectors.detect | 416,493 | 60.4380% |
| `res_level_vs_close` | Horizontal resistance / close on latest active day. | pattern detectors.detect | 416,493 | 60.4380% |
| `dres_touches` | Confirmed swing highs touching the falling line. | pattern detectors.detect | 625,734 | 90.8014% |
| `dres_line_vs_close` | Projected falling resistance / close on latest active day. | pattern detectors.detect | 625,734 | 90.8014% |
| `dres_slope_pct` | 100 × falling-line rupee slope per bar / close on latest active day. | pattern detectors.detect | 625,734 | 90.8014% |
| `flag_heavy_red` | Down-close day with RVOL ≥ 2 anywhere after the pole top inside the latest flag. | pattern detectors geometry + factor table RVOL | 610,284 | 88.5594% |
| `fake_breakout_red_recent` | A qualifying post-breakout red day has closed within the recent-pattern window. | pattern detectors geometry + factor table RVOL | 1,406 | 0.2040% |
| `fake_breakout_red` | Signal close is down on RVOL ≥ 2, 1–3 market sessions after a breakout. | pattern detectors geometry + factor table RVOL | 1,250 | 0.1814% |
