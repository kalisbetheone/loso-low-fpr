# Thresholds from unlabelled target traffic, ten best by LOSO (post hoc)

## split: time, attacks in the sample: 1%

| target | 0.1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) | 1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) |
|---|---|---|---|---|---|---|---|---|---|---|
| cic17 | 0.02 / 0.02 / 0.02 | 0.02 / 0.84 | holds (holds) | 0.00 | 15.58 / 5.56 | 0.42 / 0.15 / 0.26 | 0.26 / 8.50 | holds (holds) | 30.00 | 48.78 / 23.79 |
| insdn | 0.10 / 0.13 / 0.15 | 0.17 / 1.28 | holds (holds) | 0.00 | 1.46 / 1.38 | 0.82 / 1.50 / 1.01 | 1.48 / 7.25 | holds (holds) | 16.67 | 6.98 / 5.37 |
| usb | 0.00 / 0.02 / 0.01 | 0.04 / 1.73 | holds (holds) | 3.33 | 22.34 / 14.03 | 0.64 / 0.69 / 0.46 | 0.55 / 20.06 | holds (holds) | 63.33 | 42.09 / 25.46 |
| hikari | 0.10 / 0.10 / 0.10 | 0.09 / 0.00 | holds (exceeded) | 0.00 | 0.00 / - | 0.91 / 0.99 / 0.96 | 0.93 / 0.03 | holds (exceeded) | 0.00 | 0.03 / - |
| unsw | 0.10 / 0.11 / 0.10 | 0.10 / 0.01 | holds (holds) | 0.00 | 0.01 / 0.01 | 1.04 / 1.06 / 0.99 | 1.00 / 0.13 | holds (holds) | 0.00 | 0.12 / 0.12 |
| ton | 0.00 / 0.06 / 0.03 | 0.16 / 0.31 | holds (holds) | 0.00 | 0.10 / 0.18 | 0.14 / 0.14 / 0.14 | 0.53 / 0.98 | holds (holds) | 0.00 | 0.86 / 2.53 |
| cupid | 0.04 / 0.05 / 0.03 | 0.10 / 0.26 | holds (holds) | 0.00 | 0.97 / 0.74 | 0.53 / 1.58 / 2.19 | 2.25 / 2.31 | not stable (not stable) | 6.67 | 4.37 / 3.72 |
| rosids | 0.01 / 0.01 / 0.00 | 0.02 / 0.89 | holds (holds) | 3.33 | 0.53 / 1.12 | 0.09 / 0.08 / 0.10 | 0.19 / 1.28 | holds (holds) | 3.33 | 1.39 / 1.69 |
| lspr6 | 0.10 / 0.10 / 0.10 | 0.09 / 0.36 | holds (holds) | 0.00 | 0.58 / 0.39 | 0.98 / 0.87 / 0.91 | 0.86 / 0.92 | holds (holds) | 0.00 | 2.19 / 0.94 |

## split: time, attacks in the sample: 0%

| target | 0.1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) | 1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) |
|---|---|---|---|---|---|---|---|---|---|---|
| cic17 | 0.06 / 0.04 / 0.06 | 0.06 / 3.73 | holds (holds) | 6.67 | 15.58 / 5.56 | 0.86 / 0.81 / 0.73 | 0.76 / 14.85 | holds (holds) | 93.33 | 48.78 / 23.79 |
| insdn | 0.16 / 0.14 / 0.17 | 0.19 / 1.58 | holds (holds) | 0.00 | 1.46 / 1.38 | 0.96 / 1.64 / 1.21 | 1.61 / 7.67 | holds (holds) | 13.33 | 6.98 / 5.37 |
| usb | 0.10 / 0.11 / 0.08 | 0.09 / 14.22 | holds (holds) | 43.33 | 22.34 / 14.03 | 1.03 / 1.03 / 1.03 | 1.02 / 25.95 | holds (holds) | 63.33 | 42.09 / 25.46 |
| hikari | 0.10 / 0.10 / 0.11 | 0.09 / 0.00 | holds (exceeded) | 0.00 | 0.00 / - | 0.92 / 0.94 / 0.98 | 0.92 / 0.03 | holds (exceeded) | 0.00 | 0.03 / - |
| unsw | 0.10 / 0.10 / 0.10 | 0.10 / 0.01 | holds (holds) | 0.00 | 0.01 / 0.01 | 1.02 / 1.04 / 0.99 | 0.99 / 0.13 | holds (holds) | 0.00 | 0.12 / 0.12 |
| ton | 0.00 / 0.06 / 0.03 | 0.16 / 0.32 | holds (holds) | 0.00 | 0.10 / 0.18 | 0.14 / 0.14 / 0.14 | 0.54 / 0.99 | holds (holds) | 0.00 | 0.86 / 2.53 |
| cupid | 0.04 / 0.05 / 0.04 | 0.10 / 0.37 | holds (holds) | 0.00 | 0.97 / 0.74 | 0.56 / 1.61 / 2.21 | 2.23 / 2.67 | not stable (not stable) | 10.00 | 4.37 / 3.72 |
| rosids | 0.01 / 0.01 / 0.00 | 0.02 / 0.89 | holds (holds) | 3.33 | 0.53 / 1.12 | 0.09 / 0.08 / 0.10 | 0.19 / 1.28 | holds (holds) | 3.33 | 1.39 / 1.69 |
| lspr6 | 0.11 / 0.11 / 0.10 | 0.10 / 0.38 | holds (holds) | 0.00 | 0.58 / 0.39 | 0.99 / 0.93 / 0.93 | 0.89 / 0.93 | holds (holds) | 0.00 | 2.19 / 0.94 |

## split: time, attacks in the sample: 5%

| target | 0.1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) | 1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) |
|---|---|---|---|---|---|---|---|---|---|---|
| cic17 | 0.00 / 0.00 / 0.00 | 0.01 / 0.21 | holds (holds) | 0.00 | 15.58 / 5.56 | 0.07 / 0.06 / 0.04 | 0.08 / 2.32 | holds (holds) | 0.00 | 48.78 / 23.79 |
| insdn | 0.09 / 0.09 / 0.12 | 0.14 / 0.81 | holds (holds) | 0.00 | 1.46 / 1.38 | 0.57 / 1.00 / 0.73 | 1.13 / 5.41 | holds (holds) | 10.00 | 6.98 / 5.37 |
| usb | 0.00 / 0.01 / 0.01 | 0.03 / 0.37 | holds (holds) | 0.00 | 22.34 / 14.03 | 0.20 / 0.29 / 0.14 | 0.32 / 4.86 | holds (holds) | 3.33 | 42.09 / 25.46 |
| hikari | 0.11 / 0.11 / 0.11 | 0.09 / 0.00 | holds (exceeded) | 0.00 | 0.00 / - | 1.00 / 1.03 / 1.04 | 0.99 / 0.03 | holds (exceeded) | 0.00 | 0.03 / - |
| unsw | 0.11 / 0.12 / 0.13 | 0.11 / 0.01 | holds (holds) | 0.00 | 0.01 / 0.01 | 1.05 / 1.06 / 1.05 | 1.03 / 0.13 | holds (holds) | 0.00 | 0.12 / 0.12 |
| ton | 0.00 / 0.06 / 0.03 | 0.14 / 0.29 | holds (holds) | 0.00 | 0.10 / 0.18 | 0.15 / 0.14 / 0.14 | 0.48 / 0.95 | holds (holds) | 0.00 | 0.86 / 2.53 |
| cupid | 0.04 / 0.05 / 0.03 | 0.11 / 0.15 | holds (holds) | 0.00 | 0.97 / 0.74 | 0.51 / 1.71 / 2.54 | 2.37 / 1.51 | not stable (not stable) | 3.33 | 4.37 / 3.72 |
| rosids | 0.01 / 0.01 / 0.00 | 0.02 / 0.89 | holds (holds) | 3.33 | 0.53 / 1.12 | 0.09 / 0.08 / 0.07 | 0.18 / 1.25 | holds (holds) | 3.33 | 1.39 / 1.69 |
| lspr6 | 0.08 / 0.07 / 0.07 | 0.07 / 0.29 | holds (holds) | 0.00 | 0.58 / 0.39 | 0.88 / 0.75 / 0.84 | 0.78 / 0.89 | holds (holds) | 0.00 | 2.19 / 0.94 |

## split: random, attacks in the sample: 1%

| target | 0.1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) | 1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) |
|---|---|---|---|---|---|---|---|---|---|---|
| cic17 | 0.05 / 0.03 / 0.04 | 0.04 / 4.22 | holds (holds) | 0.00 | 15.58 / 5.56 | 0.62 / 0.52 / 0.56 | 0.58 / 41.25 | holds (holds) | 100.00 | 48.78 / 23.79 |
| insdn | 0.10 / 0.10 / 0.10 | 0.09 / 1.22 | holds (holds) | 0.00 | 1.46 / 1.38 | 0.92 / 0.96 / 0.96 | 0.94 / 6.67 | holds (holds) | 13.33 | 6.98 / 5.37 |
| usb | 0.00 / 0.04 / 0.02 | 0.04 / 4.41 | holds (holds) | 30.00 | 22.34 / 14.03 | 0.68 / 0.70 / 0.53 | 0.62 / 35.11 | holds (holds) | 80.00 | 42.09 / 25.46 |
| hikari | 0.10 / 0.10 / 0.10 | 0.09 / 0.00 | holds (exceeded) | 0.00 | 0.00 / - | 0.91 / 0.99 / 0.96 | 0.93 / 0.03 | holds (exceeded) | 0.00 | 0.03 / - |
| unsw | 0.08 / 0.08 / 0.07 | 0.08 / 0.01 | holds (holds) | 0.00 | 0.01 / 0.01 | 0.98 / 0.97 / 0.98 | 0.96 / 0.12 | holds (holds) | 0.00 | 0.12 / 0.12 |
| ton | 0.10 / 0.09 / 0.10 | 0.09 / 0.10 | holds (holds) | 0.00 | 0.10 / 0.18 | 0.98 / 0.96 / 1.00 | 0.98 / 0.82 | holds (holds) | 0.00 | 0.86 / 2.53 |
| cupid | 0.08 / 0.09 / 0.07 | 0.07 / 0.71 | holds (holds) | 0.00 | 0.97 / 0.74 | 0.95 / 0.92 / 0.76 | 0.71 / 3.91 | holds (holds) | 16.67 | 4.37 / 3.72 |
| rosids | 0.08 / 0.06 / 0.09 | 0.06 / 0.39 | holds (holds) | 0.00 | 0.53 / 1.12 | 0.95 / 0.97 / 0.96 | 0.77 / 1.38 | holds (holds) | 3.33 | 1.39 / 1.69 |
| lspr6 | 0.10 / 0.10 / 0.10 | 0.09 / 0.56 | holds (holds) | 0.00 | 0.58 / 0.39 | 1.01 / 0.98 / 0.98 | 0.90 / 2.15 | holds (holds) | 0.00 | 2.19 / 0.94 |

## split: random, attacks in the sample: 0%

| target | 0.1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) | 1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) |
|---|---|---|---|---|---|---|---|---|---|---|
| cic17 | 0.10 / 0.10 / 0.10 | 0.09 / 15.59 | holds (holds) | 63.33 | 15.58 / 5.56 | 0.99 / 0.99 / 0.99 | 0.99 / 48.75 | holds (holds) | 100.00 | 48.78 / 23.79 |
| insdn | 0.10 / 0.10 / 0.11 | 0.10 / 1.48 | holds (holds) | 0.00 | 1.46 / 1.38 | 0.98 / 1.00 / 0.99 | 0.99 / 6.94 | holds (holds) | 16.67 | 6.98 / 5.37 |
| usb | 0.09 / 0.10 / 0.09 | 0.08 / 22.40 | holds (holds) | 43.33 | 22.34 / 14.03 | 0.98 / 1.01 / 0.98 | 0.98 / 42.04 | holds (holds) | 80.00 | 42.09 / 25.46 |
| hikari | 0.10 / 0.10 / 0.11 | 0.09 / 0.00 | holds (exceeded) | 0.00 | 0.00 / - | 0.92 / 0.94 / 0.98 | 0.92 / 0.03 | holds (exceeded) | 0.00 | 0.03 / - |
| unsw | 0.08 / 0.09 / 0.10 | 0.08 / 0.01 | holds (holds) | 0.00 | 0.01 / 0.01 | 1.01 / 0.98 / 0.97 | 0.97 / 0.12 | holds (holds) | 0.00 | 0.12 / 0.12 |
| ton | 0.10 / 0.10 / 0.10 | 0.10 / 0.10 | holds (holds) | 0.00 | 0.10 / 0.18 | 0.98 / 0.97 / 1.00 | 0.98 / 0.85 | holds (holds) | 0.00 | 0.86 / 2.53 |
| cupid | 0.09 / 0.10 / 0.09 | 0.08 / 1.02 | holds (holds) | 0.00 | 0.97 / 0.74 | 0.97 / 0.94 / 0.85 | 0.75 / 4.31 | holds (holds) | 20.00 | 4.37 / 3.72 |
| rosids | 0.09 / 0.06 / 0.10 | 0.06 / 0.53 | holds (holds) | 0.00 | 0.53 / 1.12 | 0.94 / 0.98 / 0.97 | 0.77 / 1.39 | holds (holds) | 3.33 | 1.39 / 1.69 |
| lspr6 | 0.10 / 0.10 / 0.11 | 0.10 / 0.59 | holds (holds) | 0.00 | 0.58 / 0.39 | 1.00 / 0.99 / 1.01 | 0.92 / 2.20 | holds (holds) | 0.00 | 2.19 / 0.94 |

## split: random, attacks in the sample: 5%

| target | 0.1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) | 1%: median FPR, seeds | mean FPR / TPR | verdict (as distributed) | usable | TPR, target threshold (all / late) |
|---|---|---|---|---|---|---|---|---|---|---|
| cic17 | 0.01 / 0.02 / 0.02 | 0.02 / 1.26 | holds (holds) | 0.00 | 15.58 / 5.56 | 0.21 / 0.15 / 0.11 | 0.17 / 15.27 | holds (holds) | 93.33 | 48.78 / 23.79 |
| insdn | 0.09 / 0.09 / 0.08 | 0.08 / 0.51 | holds (holds) | 0.00 | 1.46 / 1.38 | 0.71 / 0.75 / 0.77 | 0.76 / 5.50 | holds (holds) | 3.33 | 6.98 / 5.37 |
| usb | 0.00 / 0.00 / 0.01 | 0.03 / 0.90 | holds (holds) | 0.00 | 22.34 / 14.03 | 0.29 / 0.35 / 0.19 | 0.34 / 12.68 | holds (holds) | 70.00 | 42.09 / 25.46 |
| hikari | 0.11 / 0.11 / 0.11 | 0.09 / 0.00 | holds (exceeded) | 0.00 | 0.00 / - | 1.00 / 1.03 / 1.04 | 0.99 / 0.03 | holds (exceeded) | 0.00 | 0.03 / - |
| unsw | 0.08 / 0.09 / 0.10 | 0.09 / 0.01 | holds (holds) | 0.00 | 0.01 / 0.01 | 1.00 / 1.01 / 1.01 | 1.00 / 0.12 | holds (holds) | 0.00 | 0.12 / 0.12 |
| ton | 0.10 / 0.10 / 0.10 | 0.10 / 0.09 | holds (holds) | 0.00 | 0.10 / 0.18 | 0.99 / 0.99 / 1.02 | 0.98 / 0.75 | holds (holds) | 0.00 | 0.86 / 2.53 |
| cupid | 0.09 / 0.08 / 0.05 | 0.07 / 0.31 | holds (holds) | 0.00 | 0.97 / 0.74 | 0.89 / 0.87 / 0.52 | 0.65 / 2.81 | holds (holds) | 10.00 | 4.37 / 3.72 |
| rosids | 0.05 / 0.06 / 0.08 | 0.05 / 0.15 | holds (holds) | 0.00 | 0.53 / 1.12 | 0.94 / 0.91 / 0.85 | 0.74 / 1.33 | holds (holds) | 3.33 | 1.39 / 1.69 |
| lspr6 | 0.08 / 0.08 / 0.09 | 0.08 / 0.46 | holds (holds) | 0.00 | 0.58 / 0.39 | 0.95 / 0.90 / 0.95 | 0.86 / 2.04 | holds (holds) | 0.00 | 2.19 / 0.94 |
