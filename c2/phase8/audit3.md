Detection (%), mean of 3 seeds x 8 draws. d = labels by disagreement, r = random labels.

| target | m | choose a model | lgbm d | rf d | et d | lr d | pooled d | lgbm r | rf r | et r | lr r | pooled r | attacks d / r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| insdn | 100 | **25.5** | 36.0 | 27.1 | 37.5 | 6.5 | 47.2 | 9.6 | 9.8 | 11.6 | 13.5 | 33.7 | 10 / 1 |
| insdn | 500 | **28.7** | 56.1 | 53.9 | 72.8 | 13.8 | 47.6 | 43.0 | 35.6 | 49.4 | 30.4 | 59.0 | 37 / 6 |
| usb | 100 | **88.3** | 26.0 | 92.5 | 96.2 | 9.8 | 90.8 | 32.4 | 38.5 | 40.1 | 32.2 | 60.8 | 30 / 1 |
| usb | 500 | **92.4** | 73.5 | 98.5 | 98.5 | 41.2 | 89.9 | 89.0 | 96.9 | 96.4 | 87.7 | 87.7 | 127 / 5 |
| hikari | 100 | **2.6** | 2.8 | 3.5 | 3.8 | 1.3 | 1.8 | 1.8 | 2.9 | 3.1 | 1.5 | 1.4 | 2 / 1 |
| hikari | 500 | **2.7** | 7.0 | 7.2 | 6.9 | 3.0 | 4.7 | 7.6 | 10.1 | 10.8 | 2.8 | 3.6 | 6 / 5 |
| cic17 | 100 | **41.3** | 59.0 | 82.4 | 83.5 | 47.1 | 60.0 | 34.8 | 47.6 | 54.7 | 42.1 | 30.8 | 16 / 1 |
| cic17 | 500 | **44.5** | 86.2 | 87.7 | 89.0 | 72.3 | 82.3 | 70.9 | 77.9 | 81.5 | 66.4 | 50.6 | 73 / 4 |
| unsw | 100 | **15.5** | 16.7 | 48.3 | 83.7 | 33.2 | 34.1 | 32.6 | 45.4 | 54.6 | 49.6 | 19.4 | 2 / 1 |
| unsw | 500 | **20.4** | 83.0 | 78.8 | 93.6 | 79.0 | 58.7 | 87.2 | 95.4 | 98.0 | 87.4 | 69.4 | 10 / 5 |
| ton | 100 | **0.6** | 3.2 | 4.4 | 5.0 | 2.1 | 2.3 | 3.3 | 4.2 | 4.8 | 2.9 | 1.7 | 1 / 1 |
| ton | 500 | **0.7** | 11.3 | 12.7 | 13.3 | 6.1 | 6.6 | 6.8 | 7.9 | 8.8 | 4.8 | 3.3 | 6 / 5 |

m=100: targets (of 6) where training is better: {'lgbm disagree': np.int64(5), 'rf disagree': np.int64(6), 'et disagree': np.int64(6), 'lr disagree': np.int64(3), 'pooled disagree': np.int64(5), 'lgbm random': np.int64(2), 'rf random': np.int64(4), 'et random': np.int64(4), 'lr random': np.int64(3), 'pooled random': np.int64(3)} -> STOP

m=500: targets (of 6) where training is better: {'lgbm disagree': np.int64(5), 'rf disagree': np.int64(6), 'et disagree': np.int64(6), 'lr disagree': np.int64(4), 'pooled disagree': np.int64(5), 'lgbm random': np.int64(5), 'rf random': np.int64(6), 'et random': np.int64(6), 'lr random': np.int64(5), 'pooled random': np.int64(5)} -> STOP (not the rule, m = 100 is)
