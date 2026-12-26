# Families and sensitivity (post hoc)

Per seed 0 / 1 / 2. rho within = rank correlation after removing family means. Limits: a top-10 mean outside them differs from random tens at two-sided 5% (Holm first step for six networks in brackets).

| network | scoring | rho | rho within families | LOSO's best family | best family on the target | top-10 families (seed 0) | detectable below / above, seed 0 |
|---|---|---|---|---|---|---|---|
| insdn | whole | -0.18 / -0.18 / -0.17 | -0.39 [-0.53, -0.25] / -0.45 [-0.59, -0.33] / -0.36 [-0.51, -0.24] | mlp / mlp / mlp | lgbm / lgbm / lgbm | rf 1, mlp 9 | 5.5 / 16.5 [3.9 / 18.6] |
| insdn | blocks | -0.23 / -0.24 / -0.23 | -0.41 [-0.55, -0.28] / -0.43 [-0.52, -0.33] / -0.37 [-0.50, -0.26] | mlp / mlp / mlp | lgbm / lgbm / lgbm | mlp 10 | 5.5 / 16.5 [3.9 / 18.6] |
| usb | whole | -0.03 / -0.01 / -0.06 | -0.37 [-0.53, -0.23] / -0.39 [-0.52, -0.26] / -0.39 [-0.51, -0.27] | lgbm / lgbm / lgbm | mlp / mlp / mlp | lgbm 3, rf 4, et 3 | 18.9 / 55.5 [13.2 / 61.3] |
| usb | blocks | -0.26 / -0.27 / -0.26 | -0.19 [-0.33, -0.04] / -0.30 [-0.43, -0.16] / -0.23 [-0.36, -0.10] | lr / lr / lr | mlp / mlp / mlp | rf 3, lr 6, mlp 1 | 18.9 / 55.5 [13.2 / 61.3] |
| hikari | whole | -0.25 / -0.26 / -0.21 | +0.10 [-0.04, +0.23] / +0.03 [-0.12, +0.18] / -0.00 [-0.15, +0.14] | lgbm / lgbm / lgbm | mlp / mlp / mlp | lgbm 1, rf 1, et 8 | 0.0 / 1.5 [-0.0 / 1.8] |
| hikari | blocks | -0.25 / -0.20 / -0.14 | +0.07 [-0.06, +0.21] / -0.00 [-0.16, +0.17] / +0.02 [-0.14, +0.17] | et / et / et | mlp / mlp / mlp | et 10 | 0.0 / 1.5 [-0.0 / 1.8] |
| cic17 | whole | +0.31 / +0.42 / +0.34 | +0.18 [+0.06, +0.30] / +0.33 [+0.20, +0.42] / +0.23 [+0.10, +0.35] | mlp / mlp / mlp | et / et / et | lgbm 1, rf 2, mlp 7 | 13.3 / 32.0 [10.1 / 35.2] |
| cic17 | blocks | +0.29 / +0.41 / +0.33 | +0.16 [+0.01, +0.28] / +0.30 [+0.17, +0.40] / +0.21 [+0.08, +0.31] | mlp / mlp / mlp | et / et / et | lgbm 1, rf 3, mlp 6 | 13.3 / 32.0 [10.1 / 35.2] |
| unsw | whole | -0.19 / -0.10 / -0.20 | -0.21 [-0.37, -0.05] / -0.13 [-0.25, +0.02] / -0.23 [-0.36, -0.09] | et / et / et | mlp / mlp / mlp | lgbm 3, rf 2, et 5 | 0.0 / 5.1 [0.0 / 7.1] |
| unsw | blocks | -0.15 / -0.12 / -0.14 | -0.11 [-0.26, +0.03] / -0.07 [-0.23, +0.06] / -0.13 [-0.25, +0.01] | et / et / et | mlp / mlp / mlp | lgbm 4, et 6 | 0.0 / 5.1 [0.0 / 7.1] |
| ton | whole | +0.23 / +0.12 / +0.15 | +0.15 [+0.01, +0.27] / +0.04 [-0.08, +0.17] / +0.09 [-0.04, +0.22] | lgbm / lgbm / lgbm | mlp / mlp / mlp | lgbm 9, mlp 1 | 0.1 / 0.7 [0.1 / 0.8] |
| ton | blocks | +0.17 / +0.07 / +0.09 | +0.12 [+0.01, +0.27] / +0.01 [-0.11, +0.14] / +0.06 [-0.07, +0.20] | lgbm / lgbm / lgbm | mlp / mlp / mlp | lgbm 8, et 1, mlp 1 | 0.1 / 0.7 [0.1 / 0.8] |
| cupid | whole | -0.00 / +0.00 / +0.01 | +0.22 [+0.05, +0.35] / +0.26 [+0.13, +0.38] / +0.34 [+0.21, +0.48] | rf / mlp / mlp | lgbm / lgbm / lgbm | rf 4, et 2, mlp 4 | 1.1 / 5.8 [0.6 / 6.8] |
| cupid | blocks | -0.19 / -0.20 / -0.18 | +0.11 [-0.03, +0.26] / +0.25 [+0.11, +0.36] / +0.32 [+0.17, +0.45] | mlp / mlp / mlp | lgbm / lgbm / lgbm | et 1, mlp 9 | 1.1 / 5.8 [0.6 / 6.8] |
| rosids | whole | +0.09 / +0.16 / +0.19 | -0.07 [-0.20, +0.06] / +0.01 [-0.14, +0.14] / -0.02 [-0.17, +0.11] | rf / mlp / mlp | rf / mlp / mlp | rf 4, et 2, mlp 4 | 0.2 / 0.9 [0.1 / 1.0] |
| rosids | blocks | +0.02 / +0.12 / +0.12 | -0.06 [-0.18, +0.05] / +0.05 [-0.08, +0.16] / -0.10 [-0.23, +0.01] | mlp / mlp / mlp | rf / mlp / mlp | et 1, mlp 9 | 0.2 / 0.9 [0.1 / 1.0] |
| lspr6 | whole | -0.10 / -0.10 / -0.12 | -0.04 [-0.21, +0.10] / +0.03 [-0.11, +0.17] / -0.05 [-0.22, +0.08] | rf / mlp / mlp | lr / lr / lr | rf 4, et 2, mlp 4 | 0.4 / 1.8 [0.3 / 2.1] |
| lspr6 | blocks | -0.05 / -0.05 / -0.08 | -0.11 [-0.26, +0.02] / -0.05 [-0.20, +0.07] / -0.19 [-0.31, -0.06] | mlp / mlp / mlp | lr / lr / lr | et 1, mlp 9 | 0.4 / 1.8 [0.3 / 2.1] |
