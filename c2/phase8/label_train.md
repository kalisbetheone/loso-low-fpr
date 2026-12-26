
## late, m = 100: detection (%), mean of 3 seeds x 10 draws

| target | loso1 | choose | best | disagree | random | anomaly | kmeans | uncertainty | single | hybrid | attacks labelled (same order) | pool, attacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| insdn | 3.9 | 27.3 | 35.9 | 28.3 | 14.2 | 0.5 | 46.7 | 1.2 | 7.1 | 40.1 | 9 1 0 3 0 4 11 | 11648, 134 |
| usb | 41.0 | 87.8 | 94.0 | 93.5 | 54.3 | 1.2 | 99.0 | 20.4 | 74.5 | 95.0 | 28 1 2 4 12 47 18 | 30077, 311 |
| cic17 | 4.5 | 7.7 | 21.6 | 73.3 | 26.3 | 0.5 | 76.3 | 0.3 | 67.6 | 76.5 | 25 1 2 2 3 40 22 | 29852, 310 |
| unsw | 0.0 | 7.4 | 24.8 | 48.4 | 25.3 | 6.7 | 93.8 | 46.2 | 15.5 | 52.7 | 1 1 1 1 5 1 8 | 7766, 41 |
| ton | 0.1 | 0.4 | 3.5 | 0.5 | 0.7 | 0.5 | 0.5 | 0.5 | 0.6 | 0.5 | 0 0 0 0 0 0 0 | 3742, 11 |

disagreement is better on (of 5): {'loso1': 5, 'choose': 5, 'best': 2, 'random': 4, 'anomaly': 5, 'kmeans': 1, 'uncertainty': 5, 'single': 4, 'hybrid': 1}
A False, B False -> FAIL

## late, m = 500: detection (%), mean of 3 seeds x 10 draws

| target | loso1 | choose | best | disagree | random | anomaly | kmeans | uncertainty | single | hybrid | attacks labelled (same order) | pool, attacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| insdn | 3.9 | 28.6 | 35.9 | 42.7 | 43.9 | 17.1 | 82.5 | 22.5 | 32.0 | 65.1 | 33 6 5 12 18 10 50 | 11648, 134 |
| usb | 41.0 | 92.1 | 94.0 | 98.5 | 97.1 | 29.0 | 99.9 | 64.0 | 92.2 | 99.6 | 112 5 20 18 71 148 71 | 30077, 311 |
| cic17 | 4.5 | 6.8 | 21.6 | 67.7 | 74.4 | 0.5 | 77.2 | 1.8 | 75.9 | 77.0 | 99 5 12 10 18 166 91 | 29852, 310 |
| unsw | 0.0 | 16.8 | 24.8 | 93.5 | 90.7 | 89.8 | 98.2 | 97.4 | 90.2 | 95.9 | 4 3 6 6 34 3 34 | 7766, 41 |
| ton | 0.1 | 0.6 | 3.5 | 1.4 | 1.1 | 2.3 | 6.9 | 2.1 | 1.6 | 1.6 | 1 1 3 3 2 1 2 | 3742, 11 |

disagreement is better on (of 5): {'loso1': 5, 'choose': 5, 'best': 4, 'random': 3, 'anomaly': 4, 'kmeans': 0, 'uncertainty': 3, 'single': 3, 'hybrid': 0}
A True, B False -> ONLY A (not the rule, m = 100 is)

## newtype, m = 100: detection (%), mean of 3 seeds x 10 draws

| target | loso1 | choose | best | disagree | random | anomaly | kmeans | uncertainty | single | hybrid | attacks labelled (same order) | pool, attacks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| insdn | 2.9 | 15.2 | 37.2 | 4.9 | 1.9 | 0.5 | 5.0 | 0.5 | 2.2 | 7.7 | 4 0 0 1 0 4 9 | 23098, 20 |
| usb | 24.5 | 34.3 | 85.1 | 0.7 | 5.0 | 0.5 | 8.1 | 2.2 | 6.0 | 2.6 | 16 1 2 2 2 23 12 | 60020, 21 |
| hikari | 0.0 | 0.3 | 2.4 | 0.4 | 0.3 | 0.5 | 0.4 | 0.5 | 0.5 | 2.3 | 1 0 0 1 0 0 2 | 50411, 114 |
| cic17 | 21.7 | 20.6 | 50.9 | 24.3 | 10.1 | 2.2 | 36.8 | 8.6 | 18.1 | 27.7 | 8 1 0 1 2 14 12 | 59197, 90 |
| unsw | 0.1 | 12.4 | 27.5 | 58.7 | 18.3 | 9.6 | 92.7 | 20.0 | 3.6 | 34.9 | 1 0 0 2 1 0 9 | 38652, 217 |
| ton | 0.1 | 0.5 | 5.1 | 1.1 | 0.8 | 3.6 | 0.7 | 2.7 | 0.5 | 2.7 | 1 1 1 1 2 0 2 | 7441, 33 |

disagreement is better on (of 6): {'loso1': 5, 'choose': 4, 'best': 1, 'random': 5, 'anomaly': 4, 'kmeans': 2, 'uncertainty': 3, 'single': 4, 'hybrid': 1}
