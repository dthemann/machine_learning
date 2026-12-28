"""Checks the arithmetic of the worked examples ("With numbers") in the formula cards of the units.
Run:  python test/examples.py      Every line is one statement made in a card; a wrong one stops the script."""
import math
import numpy as np

def close(a, b, digits=2):
    assert abs(a - b) <= 0.51 * 10 ** (-digits), f"{a} is not {b} to {digits} decimals"

# ---------- unit 1: the learning problem ----------
close(0.30 + 0.05 * 1, 0.35); close(0.10 + 0.05 * 8, 0.50)             # average loss plus penalty
close(3 / 84, 0.036, 3); close(81 / 84, 0.964, 3); close(242 / 249, 0.972, 3)   # test loss, test and training accuracy of k = 7
close(37 / 84, 0.44); assert 84 - 37 == 47 and 84 - 81 == 3            # baseline

# ---------- unit 2: preparing data ----------
v = np.array([2, 4, 9]); assert v.mean() == 5 and (v - 5).tolist() == [-3, -1, 4]; close(((v - 5) ** 2).mean(), 8.67); close(v.std(), 2.94)
close((49.5 - 44.0) / 5.5, 1.0, 1); close((3410 - 4216) / 807, -1.0, 1); close(806 / 5.5, 147, 0)       # standardising
close((45 - 30) / (60 - 30), 0.5); close((45 - 30) / (300 - 30), 0.06); close((60 - 30) / (300 - 30), 0.11)   # min-max
r = np.array([30, 40, 50, 60, 300]); q1, med, q3 = np.percentile(r, [25, 50, 75]); assert (med, q3 - q1) == (50, 20) and ((r - med) / (q3 - q1)).tolist() == [-1, -0.5, 0, 0.5, 12.5]
for got, shown in zip(np.log1p([0, 9, 99, 999]), (0, 2.30, 4.61, 6.91)): close(got, shown)

# ---------- unit 3: linear regression and regression metrics ----------
close(50 + 4 * 30 + 0.5 * 100, 220, 0)                                  # the model
y, yh = np.array([233, 200, 155]), np.array([220, 220, 150]); e = y - yh
assert e.tolist() == [13, -20, 5]                                       # residuals
assert (e ** 2).tolist() == [169, 400, 25] and (e ** 2).sum() == 594    # least squares
assert 9 + 100 + 225 == 334
x, t = np.array([1, 2, 3]), np.array([2, 3, 5])                         # best line, calculated directly
close(t.mean(), 3.33); close(((x - x.mean()) * (t - t.mean())).sum(), 3); close(((x - x.mean()) ** 2).sum(), 2)
w = ((x - x.mean()) * (t - t.mean())).sum() / ((x - x.mean()) ** 2).sum(); b = t.mean() - w * x.mean()
close(w, 1.5); close(b, 0.33); assert np.allclose(np.polyfit(x, t, 1), [w, b])
for got, shown in zip(b + w * x, (1.83, 3.33, 4.83)): close(got, shown)
close(np.abs(e).mean(), 12.7, 1)                                        # MAE
close((e ** 2).mean(), 198, 0); close(math.sqrt((e ** 2).mean()), 14.1, 1)   # RMSE
assert y.mean() == 196 and (y - y.mean()).tolist() == [37, 4, -41] and ((y - y.mean()) ** 2).tolist() == [1369, 16, 1681] and ((y - y.mean()) ** 2).sum() == 3066
close(1 - 594 / 3066, 0.81)                                             # R squared
close(13 / 233 * 100, 5.6, 1); close(20 / 200 * 100, 10, 1); close(5 / 155 * 100, 3.2, 1); close(np.mean(np.abs(e) / y) * 100, 6.3, 1)   # MAPE
assert np.median(np.abs(e)) == 13                                       # median absolute error

# ---------- unit 4: regularisation and bias-variance ----------
poly = lambda t: 1000 + 300 * t - 5 * t ** 2; assert (poly(20), poly(30), poly(35)) == (5000, 5500, 5375)
assert 400 ** 2 + 150 ** 2 + 1000 ** 2 == 1_182_500 and 10 ** 2 + 900 ** 2 + 1000 ** 2 == 1_810_100
close(math.sqrt(1_182_500), 1087, 0); close(math.sqrt(1_810_100), 1345, 0)
assert 10 ** 2 + 9 ** 2 == 181 and 100 + 181 == 281 and 120 + 5 == 125          # ridge
close(0.1 ** 2, 0.01); close(0.5 * 3.1 + 0.5 * 0.5 * 9.01, 3.80)                # lasso against ridge, elastic net

# ---------- unit 5: logistic regression and classification metrics ----------
z = lambda r: -14.96 + 0.893 * r; sig = lambda v: 1 / (1 + math.exp(-v))
close(z(16), -0.672, 3); close(z(20), 2.90); close(z(12), -4.24); close(math.exp(0.672), 1.96); close(math.exp(-2.90), 0.055, 3)
close(sig(z(16)), 0.34); close(sig(z(20)), 0.95); close(sig(z(12)), 0.014, 3); close(sig(z(16)), 0.338, 3)        # the printed probabilities: 0.014 0.338 0.948
close(0.338 / 0.662, 0.51); close(math.exp(0.893), 2.44); close(0.51 * 2.44, 1.25, 1); close(sig(z(17)), 0.555, 3); close(1.25 / 2.25, 0.56)
close(-math.log(0.9), 0.105, 3); close(-math.log(0.8), 0.223, 3); close(-math.log(0.4), 0.916, 3); close((0.105 + 0.223 + 0.916) / 3, 0.415, 3); close(-math.log(0.01), 4.6, 1)
TP, FN, FP, TN = 45, 8, 3, 87; assert TP + FN == 53 and FP + TN == 90 and TP + FN + FP + TN == 143
close(TP / (TP + FN), 0.849, 3); close(TP / (TP + FP), 0.938, 3); close(TN / (TN + FP), 0.967, 3); close((TP + TN) / 143, 0.923, 3); close((0.849 + 0.967) / 2, 0.908, 3)
close(2 * 0.938 * 0.849 / (0.938 + 0.849), 0.891, 3); close(53 / 143, 0.37); close(2 * (53 / 143) / (1 + 53 / 143), 0.54)
pos, neg = [0.9, 0.8, 0.4], [0.5, 0.1]; close(sum(a > b for a in pos for b in neg) / 6, 0.83); close(FP / (FP + TN), 0.033, 3)
close(((0.9 - 1) ** 2 + 0.2 ** 2 + (0.4 - 1) ** 2) / 3, 0.137, 3); close((0.01 - 1) ** 2, 0.98)
ez = np.exp([2, 1, 0]); close(ez[0], 7.39); close(ez[1], 2.72); close(ez.sum(), 11.11)
for got, shown in zip(ez / ez.sum(), (0.665, 0.245, 0.090)): close(got, shown, 3)

# ---------- unit 6: validation ----------
folds = np.array([0.952, 0.886, 0.905, 0.757, 0.774]); close(folds.mean(), 0.855, 3); close(folds.std(ddof=1), 0.085, 3)
close(math.sqrt(5), 2.24); close(folds.std(ddof=1) / math.sqrt(5), 0.038, 3); close(folds.max() - folds.min(), 0.195, 3)
close(0.92 * 0.08 / 143, 0.000515, 6); close(math.sqrt(0.92 * 0.08 / 143), 0.023, 3); close(100 * math.sqrt(0.92 * 0.08 / 1430), 0.7, 1); close(4 / 5, 0.8)

# ---------- unit 7: k-nearest neighbours ----------
close((2 + 3 + 7) / 3, 4); close((2 * 2 + 1 * 3 + 0.5 * 7) / (2 + 1 + 0.5), 3)                      # plain and distance-weighted average
va, vb, vc = np.array([1, 2]), np.array([4, 6]), np.array([2, 4])
close(np.linalg.norm(va - vb), 5); close(np.abs(va - vb).sum(), 7); assert va @ vb == 16
close(np.linalg.norm(va), 2.24); close(np.linalg.norm(vb), 7.21); close(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)), 0.992, 3)
close(1 - va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)), 0.008, 3); close(1 - va @ vc / (np.linalg.norm(va) * np.linalg.norm(vc)), 0, 6)
close(0.1 ** (1 / 2), 0.32); close(0.1 ** (1 / 10), 0.79); close(0.1 ** (1 / 100), 0.98)             # curse of dimensionality

# ---------- unit 8: naive Bayes and discriminant analysis ----------
close(0.6 * 0.2, 0.12); close(0.05 * 0.8, 0.04); close(0.12 / (0.12 + 0.04), 0.75); close(12 / 16, 0.75)     # Bayes' rule
N = lambda v, m, s: math.exp(-(v - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
close(N(39, 38.75, 2.42), 0.164, 3); close(N(44, 38.75, 2.42), 0.016, 3); close((44 - 38.75) / 2.42, 2.2, 1); close(N(44, 38.75, 2.42) / N(39, 38.75, 2.42), 0.1, 1)
fitL = [N(44, 38.75, 2.42), N(44, 48.87, 3.34), N(44, 47.64, 3.11)]; fitD = [N(17.5, 18.35, 1.18), N(17.5, 18.46, 1.13), N(17.5, 15.05, 0.97)]
for got, shown in zip(fitL + fitD, (0.0157, 0.0413, 0.0647, 0.261, 0.246, 0.0169)): close(got, shown, 3 if shown > 0.1 else 4)
prod = [a * b for a, b in zip(fitL, fitD)]
for got, shown in zip(prod, (0.0041, 0.0102, 0.0011)): close(got, shown, 4)
post = np.array(prod) * np.array([0.438, 0.205, 0.357])
for got, shown in zip(post, (0.0018, 0.0021, 0.0004)): close(got, shown, 4)
close(post.sum(), 0.0043, 4)
for got, shown in zip(post / post.sum(), (0.42, 0.49, 0.09)): close(got, shown)
assert 2 * 2 * 30 == 120 and 2 * 30 + 30 * 31 // 2 == 525 and 2 * (30 + 30 * 31 // 2) == 990                 # numbers to estimate
close(math.log(0.134 / 0.866), -1.87); close(-1.87 + 5.5 + 5.4, 9.03); close(1 / (1 + math.exp(-9.03)), 0.9999, 4); close(1 / (1 + math.exp(-5.03)), 0.99)
close(31 / 18446, 0.00168, 5); close(1 / 53446, 0.0000187, 7); close(math.log(0.00168 / 0.0000187), 4.5, 1)

# ---------- unit 9: support vector machines ----------
w9, b9 = np.array([2, -1]), -1; f9 = lambda pt: w9 @ np.array(pt) + b9
assert f9((3, 1)) == 4 and f9((0.5, 1)) == -1 and f9((1, 0.5)) == 0.5 and w9 @ w9 == 5
close(2 / math.sqrt(5), 0.89); hinge = [max(0, 1 - v) for v in (2.5, 0.4, -0.5)]
for got, shown in zip(hinge, (0, 0.6, 1.5)): close(got, shown)
close(sum(hinge), 2.1); close(2.5 + 2.1, 4.6); close(2.5 + 0.1 * 2.1, 2.71)
close(math.exp(-0.5), 0.61); close(math.exp(-2), 0.14); close(math.exp(-4.5), 0.011, 3); close(math.exp(-5), 0.007, 3); close(0.61 - 0.14, 0.47); close(1 / 30, 0.033, 3)

# ---------- unit 10: decision trees ----------
gini = lambda counts: 1 - sum((c / sum(counts)) ** 2 for c in counts); ent = lambda counts: -sum(c / sum(counts) * math.log2(c / sum(counts)) for c in counts if c)
root = (109, 51, 89); assert sum(root) == 249
for got, shown in zip([c / 249 for c in root], (0.438, 0.205, 0.357)): close(got, shown, 3)
close(1 - gini(root), 0.361, 3); close(gini(root), 0.639, 3); close(gini((50, 0, 0)), 0); close(gini((1, 1)), 0.5); close(gini((1, 1, 1)), 0.67)
close(ent((1, 1)), 1); close(ent(root), 1.52); close(ent((1, 1, 1)), 1.58); close(math.log2(0.438), -1.19); close(math.log2(0.205), -2.29); close(math.log2(0.357), -1.49)
left, right = (107, 48, 1), (2, 3, 88); assert sum(left) == 156 and sum(right) == 93
close(gini(left), 0.435, 3); close(gini(right), 0.103, 3); close(156 / 249 * gini(left), 0.272, 3); close(93 / 249 * gini(right), 0.039, 3)
close(gini(root) - 156 / 249 * gini(left) - 93 / 249 * gini(right), 0.328, 3)
close(0.230 + 0.00083 * 168, 0.369, 3); close(0.280 + 0.00083 * 20, 0.297, 3)                                   # cost-complexity

# ---------- unit 11: random forests ----------
close(0.9 ** 10, 0.349, 3); close(1 - 0.9 ** 10, 0.651, 3); close(1 - (1 - 1 / 1128) ** 1128, 0.632, 3)       # share of rows in a bootstrap sample
close(np.mean([-2.1, -1.8, -2.6, -2.0, -2.5]), -2.2); close(np.mean([0.9, 0.2, 0.7]), 0.6)
close(0.6 + 0.4 / 10, 0.64); close(0.6 + 0.4 / 300, 0.601, 3); close(0.3 + 0.7 / 300, 0.302, 3); close(0.37 * 300, 111, 0)
close(1 * 0.20 + 0.3 * 0.10, 0.23); close(0.7 * 0.05, 0.035, 3); close(0.23 / 0.265, 0.87); close(0.035 / 0.265, 0.13); close(0.833 - 0.051, 0.782, 3)
close(abs(1207 - 1198) / 1198 * 100, 0.8, 1)                                                                    # the ox of 1906: middle guess against true weight, in per cent

# ---------- unit 12: gradient boosting ----------
F0 = 4500; F1 = F0 + 0.1 * 400; F2 = F1 + 0.1 * 380; assert (5000 - F0, F1, 5000 - F1, F2) == (500, 4540, 460, 4578)
close(4500 + 0.1 * (400 + 380 + 350), 4613, 0); close(1 - 0.3, 0.7); close(0 - 0.3, -0.3)
res = np.array([10, 20, 30, 40]); G, H = -res.sum(), len(res)                      # squared error: slope = -(residual), curvature = 1
close(-G / (H + 0), 25); close(-G / (H + 1), 20); close(-G / (H + 10), 7.1, 1); assert 13209 + 3303 + 4128 == 20640

# ---------- unit 13: hyperparameter tuning ----------
close(10 ** -2.5, 0.0032, 4); close((1 - 0.1) / (1 - 0.001), 0.90); assert 3 ** 4 == 81 and 5 ** 6 == 15625
close(1 - 0.95 ** 10, 0.40); close(1 - 0.95 ** 30, 0.79); close(0.95 ** 60, 0.046, 3); close(1 - 0.95 ** 60, 0.95)
rounds = list(zip((81, 27, 9, 3), (8, 24, 72, 216))); assert all(n * b == 648 for n, b in rounds) and sum(n * b for n, b in rounds) == 2592 and 81 * 216 == 17496
close(2592 / 17496, 0.15); close((55.38 - 53.67) / 55.38 * 100, 3, 0)

# ---------- unit 14: imbalance, thresholds and calibration ----------
ppv = lambda sens, spec, prev: sens * prev / (sens * prev + (1 - spec) * (1 - prev))
close(100 * ppv(0.95, 0.95, 0.10), 68, 0); close(100 * ppv(0.95, 0.95, 0.001), 1.9, 1); assert round(0.95 * 100) == 95 and round(0.05 * 99900) == 4995 and round(0.05 * 90000) == 4500
close(999 * 0.05, 50, 0); close(33908 / (2 * 3967), 4.27); close(33908 / (2 * 29941), 0.57); close(29941 / 3967, 7.5, 1); assert 3967 + 29941 == 33908 and 33908 + 11303 == 45211
close(5 / 100, 0.05); close(5 / (5 + 95), 0.05)
assert 100 * 289 - 5 * 446 == 26670 and 100 * 1060 - 5 * 4995 == 81025 and 100 * 1322 - 5 * 11303 == 75685; close(1 - 26670 / 81025, 0.67)
close(0.415 * 11303, 4691, 0); close(1 / (1 + math.exp(-(4 * 0.61 - 3.7))), 0.22); close(4 * 0.61 - 3.7, -1.26)

# ---------- unit 15: interpreting models ----------
close(44.5 + 67.4, 111.9, 1); close((100 + 150 + 215) / 3, 155, 0); close((220 + 270 + 335) / 3, 275, 0)
close(-1.570 + 0.913, -0.657, 3); close(1 / (1 + math.exp(0.656)), 0.342, 3); close(1 / (1 + math.exp(1.570)), 0.172, 3)
A_first, B_first = (130 - 100, 150 - 130), (110 - 100, 150 - 110); phiA, phiB = (A_first[0] + B_first[1]) / 2, (A_first[1] + B_first[0]) / 2
assert (phiA, phiB) == (35, 15) and 100 + phiA + phiB == 150; close(np.mean(np.abs([0.5, -0.5, 0.5, -0.5])), 0.5); close(np.mean([0.5, -0.5, 0.5, -0.5]), 0)

# ---------- unit 16: clustering ----------
from sklearn.metrics import adjusted_rand_score, rand_score
close(rand_score([0, 0, 1, 1], [0, 0, 0, 1]), 0.5); close(adjusted_rand_score([0, 0, 1, 1], [0, 0, 0, 1]), 0)
pts = np.array([1, 2, 9, 10.0]); close(((pts[:2] - 1.5) ** 2).sum() + ((pts[2:] - 9.5) ** 2).sum(), 1); close(((pts - pts.mean()) ** 2).sum(), 65)
cen = np.array([1.0, 2.0])                                                   # the two steps of k-means from a bad start
for _ in range(2):
    lab = np.abs(pts[:, None] - cen[None]).argmin(1); cen = np.array([pts[lab == c].mean() for c in (0, 1)])
assert cen.tolist() == [1.5, 9.5] and lab.tolist() == [0, 0, 1, 1]; close((2 + 9 + 10) / 3, 7)
close((4 - 1) / 4, 0.75); close((2.2 - 2) / 2.2, 0.09); close((2 - 3) / 3, -0.33)                     # silhouette
close(0.6 * 0.02, 0.012, 3); close(0.4 * 0.09, 0.036, 3); close(0.012 / 0.048, 0.25); close(0.036 / 0.048, 0.75)
assert 2 * (2 + 3) + 1 == 11 and 3 * (2 + 3) + 2 == 17 and 4 + 4 * 5 // 2 == 14; close(math.log(333), 5.81); close(6 * 5.81, 35, 0)

# ---------- unit 17: dimensionality reduction ----------
v1, v2, mean17, row = np.array([0.6, 0.8]), np.array([-0.8, 0.6]), np.array([10, 20]), np.array([14, 22])
close(v1 @ v1, 1); close(v1 @ v2, 0); z1, z2 = v1 @ (row - mean17), v2 @ (row - mean17); close(z1, 4.0); close(z2, -2.0)
rebuilt = mean17 + z1 * v1; assert np.allclose(rebuilt, [12.4, 23.2]) and np.allclose(row - rebuilt, [1.6, -1.2]); close(np.linalg.norm(row - rebuilt), 2); assert np.allclose(rebuilt + z2 * v2, row)
var = np.array([9, 4, 2, 1]); close(100 * var[0] / var.sum(), 56, 0); close(100 * var[:2].sum() / var.sum(), 81, 0); close(21 / 64, 0.33)
sim = np.exp(-np.array([1, 2, 4.0]) ** 2 / 2); close(sim[0], 0.607, 3); close(sim[1], 0.135, 3); close(sim[2], 0.0003, 4); close(sim.sum(), 0.742, 3)
for got, shown in zip(100 * sim / sim.sum(), (82, 18, 0.05)): close(got, shown, 0 if shown > 1 else 2)

# ---------- unit 18: time-series forecasting ----------
close(400 * 1.22 * 1.02, 498, 0); week = [4000, 4200, 3900, 4500, 5100, 6000, 5300]; assert sum(week) == 33000; close(sum(week) / 7, 4714, 0)
close(0.94 * 4224.71, 3970, -1); close(1.10 * 4225, 4648, 0)
import pathlib, pandas as pd
air = pd.read_csv(pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "data" / "airline_passengers.csv")["passengers"].values[:120]   # the ten training years
naive_mae = np.abs(air[12:] - air[:-12]).mean(); close(naive_mae, 28.6, 1); close(29.0 / naive_mae, 1.01); close(71.2 / naive_mae, 2.49)
fc, act = np.array([100, 120, 90]), np.array([110, 100, 100]); close((fc - act).mean(), 0); close(np.abs(fc - act).mean(), 13.3, 1)
pin = lambda q, y, f: q * (y - f) if y >= f else (1 - q) * (f - y); close(pin(0.9, 100, 80), 18); close(pin(0.9, 100, 120), 2); close(pin(0.5, 100, 80), 10); assert 1372 - 4 == 1368

# ---------- unit 19: neural networks ----------
relu = lambda v: max(0.0, v); close(2 * 0.5 - 1 * 1.0 + 3 * 0.0, 0); close(relu(0 + 0.5), 0.5); close(relu(0 - 0.5), 0)
assert 64 * 32 == 2048 and 32 * 10 == 320 and 64 * 32 + 32 + 32 * 10 + 10 == 2410 and 64 * 256 + 256 + 256 * 256 + 256 + 256 * 10 + 10 == 85002
close(-math.log(0.7), 0.36); close(-math.log(0.1), 2.30); close(2.0 - 0.05 * -4, 2.2); close(2.0 - 0.05 * 4, 1.8); assert 3 * 2 == 6
close(2 / 625, 0.0032, 4); close(1 - 0.003 * 625, -0.875, 3); close(1 - 0.003 * 0.43, 0.9987, 4); close(0.9987 ** 500, 0.52); close(625 / 0.43, 1455, -1)
v, seq = 0.0, []
for g in (1, 1, 1): v = 0.9 * v + g; seq.append(round(v, 2))
assert seq == [1.0, 1.9, 2.71]; close(1 / (1 - 0.9), 10)
v, seq = 0.0, []
for g in (1, -1, 1): v = 0.9 * v + g; seq.append(round(v, 2))
assert seq == [1.0, -0.1, 0.91]; close(0.999 ** 1000, 0.37); close(1 - 0.1 * 0.01, 0.999, 3)

# ---------- unit 20: fine-tuning and judging generated output ----------
import re
from collections import Counter
close((0.2 + 0.4 + 0.9) / 3, 0.5); close((0.9 + 0.7 + 0.2) / 3, 0.6); assert 6651 * 50 == 332550 and 50 * 32 + 32 + 32 + 1 == 1665 and 6651 + 50 == 6701 and 332550 + 1665 == 334215 and 6701 + 1665 == 8366
assert np.outer([1, 0, 2, 0], [0.5, 0, 1]).tolist() == [[0.5, 0, 1], [0, 0, 0], [1, 0, 2], [0, 0, 0]] and np.linalg.matrix_rank(np.outer([1, 0, 2, 0], [0.5, 0, 1])) == 1
close(100 * 6701 / 332550, 2, 0); assert 4096 * 4096 == 16777216 and 8 * (4096 + 4096) == 65536 and 32 * 2 * 65536 == 4194304; close(100 * 4194304 / 7e9, 0.06)
words = lambda t: re.findall(r"[^\W_]+", t.lower())
def token_f1(c, r): c, r = words(c), words(r); o = sum((Counter(c) & Counter(r)).values()); return 0.0 if o == 0 else 2 * o / (len(c) + len(r))
def lcs(c, r):
    c, r = words(c), words(r); T = [[0] * (len(r) + 1) for _ in range(len(c) + 1)]
    for i, u in enumerate(c):
        for j, w in enumerate(r): T[i + 1][j + 1] = T[i][j] + 1 if u == w else max(T[i][j + 1], T[i + 1][j])
    return T[-1][-1]
close(token_f1("You should never do it.", "You should do it."), 0.89); close(2 * 0.8 * 1 / 1.8, 0.89)
assert lcs("police killed the gunman", "police kill the gunman") == 3 and lcs("the gunman kill police", "police kill the gunman") == 2; close(token_f1("the gunman kill police", "police kill the gunman"), 1)
ref, cand = words("The medicine should be taken twice a day after meals."), words("The medicine should be taken twice a week after meals.")
grams = lambda t, n: Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
match = [sum((grams(cand, n) & grams(ref, n)).values()) for n in (1, 2, 3, 4)]; assert match == [9, 7, 5, 4] and [len(cand) - n + 1 for n in (1, 2, 3, 4)] == [10, 9, 8, 7]
close(math.exp(np.mean([math.log((m + 1) / (t + 1)) for m, t in zip(match, (10, 9, 8, 7))])), 0.74)
dr = np.array([1, 2, 3, 4, 5]) - np.array([2, 1, 3, 5, 4]); assert (dr ** 2).sum() == 4; close(1 - 6 * 4 / (5 * 24), 0.8)
from scipy.stats import spearmanr
close(spearmanr([1, 2, 3, 4, 5], [2, 1, 3, 5, 4])[0], 0.8)
for nn, shown in ((30, 14), (100, 8), (300, 4.5), (1000, 2.5)): close(100 * 1.96 * math.sqrt(0.8 * 0.2 / nn), shown, 0 if shown >= 8 else 1)

# ---------- unit 16 (anomaly detection) ----------
import json, pathlib
H255 = sum(1 / i for i in range(1, 256)); close(H255, 6.12); close(math.log(255) + 0.5772, 6.12)
c256 = 2 * H255 - 2 * 255 / 256; close(c256, 10.25); close(2 * 6.12 - 2 * 255 / 256, 10.25)
close(2 ** (-4 / 10.25), 0.76); close(2 ** (-10.25 / 10.25), 0.50); close(2 ** (-14 / 10.25), 0.39)
_a = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "site/data/u16a.json"))["all30"]["iforest"]
close(_a["top10"], 4.2, 1); close(_a["top10"] / 10, 0.42); close(10 * 10 / 367, 0.27); close(10 / 367, 0.027, 3); assert 357 + 10 == 367

# ---------- units 2, 12, 13 (sections of December 2026) ----------
_x2 = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "site/data/u02x.json"))
assert [round(r["rmse"], 1) for r in _x2["engineer"]] == [68.9, 47.7, 66.6, 46.1, 65.9, 45.8]
close(math.sqrt(2 * math.log(1000) / 200), 0.26); close(math.log(1000), 6.91); close(_x2["noise"]["200x1000"]["sim"], 0.24); close(_x2["noise"]["200x10000"]["sim"], 0.28)
_x12 = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "site/data/u12x.json")); _w = _x12["weights"]
assert [round(_w[k], 2) for k in ("boosting", "forest", "ridge", "knn")] == [0.69, 0.41, -0.06, -0.03] and round(_x12["intercept"], 2) == -2.07
close(-2.07 + 0.69 * 260 + 0.41 * 250 - 0.06 * 210 - 0.03 * 230, 260.3, 1)
assert [round(v, 1) for v in (_x12["avg4"], _x12["single"]["boosting"], _x12["avg2"], _x12["stack"])] == [51.5, 47.1, 46.3, 46.0]
close(100 * (1 - _x12["stack"] / _x12["single"]["boosting"]), 2.4, 1); close(_x12["rescorr"]["forest"]["boosting"], 0.90)
_r13 = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "site/data/u13x.json"))["rows"][-1]
assert _r13["J"] == 50 and round(_r13["mean"], 3) == -0.078 and round(_r13["sd"], 3) == 0.192 and round(_r13["p_naive"], 3) == 0.006 and round(_r13["p_corr"], 2) == 0.44
close(-0.078 / (0.192 / math.sqrt(50)), -2.9, 1); close(-0.078 / math.sqrt((1 / 50 + 0.25) * 0.192 ** 2), -0.78); close(0.2 / 0.8, 0.25)

# ---------- unit 14 (conformal prediction) ----------
_s = [0.02, 0.05, 0.08, 0.10, 0.15, 0.22, 0.30, 0.41, 0.77]; _k = math.ceil(10 * 0.8); assert _k == 8 and sorted(_s)[_k - 1] == 0.41
assert 1 - 0.65 <= 0.41 < 0.65 and abs((1 - 0.60) - 0.40) < 1e-12 and 0.40 <= 0.41 < 0.60
_x14 = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "site/data/u14x.json"))
_c0, _c1 = np.array(_x14["cal"]["0"]) / 1e6, np.array(_x14["cal"]["1"]) / 1e6; _all = np.sort(np.r_[_c0, _c1]); _pt = np.array(_x14["test_p"]) / 1e6; _yt = np.array(list(_x14["test_y"]), int)
_thr = lambda s, a: np.sort(s)[min(math.ceil((len(s) + 1) * (1 - a)), len(s)) - 1]
_q = _thr(_all, 0.1); _no, _yes = _pt <= _q, 1 - _pt <= _q; _hit = np.where(_yt == 1, _yes, _no)
assert len(_all) == 8477 and len(_yt) == 11303 and round(_hit.mean(), 3) == 0.898 and round(_hit[_yt == 1].mean(), 3) == 0.246 and round((_no & ~_yes).mean(), 3) == 0.954
_q0, _q1 = _thr(_c0, 0.1), _thr(_c1, 0.1); _no, _yes = _pt <= _q0, 1 - _pt <= _q1; _hit = np.where(_yt == 1, _yes, _no)
assert round(_hit[_yt == 0].mean(), 3) == 0.899 and round(_hit[_yt == 1].mean(), 3) == 0.872 and round((_no & _yes).mean(), 3) == 0.462

# ---------- unit 23: capstone ----------
close(12 * 80, 960, 0); close(0.6 * 0.3 * 960 - 50, 122.8, 1); close(50 / (0.3 * 960), 0.17); close(50 / (0.3 * 240), 0.69)
close(0.3 * 960 + 0.3 * 600 - 3 * 50, 318, 0); close(0.4 * 0.3 * 1200 - 50, 94, 0); close(0.4 * 0.3 * 240 - 50, -21, 0)
_t = pd.read_csv(pathlib.Path(__file__).resolve().parents[1] / "notebooks/data/telco_churn.csv"); assert len(_t) == 7043 and round((_t.Churn == "Yes").mean(), 3) == 0.265
_u23 = json.load(open(pathlib.Path(__file__).resolve().parents[1] / "site/data/u23.json")); _p = np.array(_u23["p"]); _y = np.array(list(_u23["y"]), int); _m = np.array(_u23["monthly"])
_ev = _p * 0.3 * 12 * _m - 50; assert len(_p) == 1761 and (_ev > 0).sum() == 809; close((_y * (_ev > 0) * 0.3 * 12 * _m).sum() - 50 * 809, 72181, -1)

# ---------- unit 21: models in production ----------
import json
ROOT = pathlib.Path(__file__).resolve().parents[1]
psi_ = lambda a, e: float(np.sum((np.array(a) - np.array(e)) * np.log(np.array(a) / np.array(e))))
close(0.356 * math.log(0.798 / 0.442), 0.210, 3); close((-0.356) * math.log(0.202 / 0.558), 0.362, 3); close(psi_([0.798, 0.202], [0.442, 0.558]), 0.57)
close(math.log(0.798 / 0.442), 0.591, 3); close(math.log(0.202 / 0.558), -1.016, 3)
_u21 = json.load(open(ROOT / "site/data/u21.json")); _h = _u21["drift"]["housing"]; _j = _u21["dep"].index(18)      # November 2009
assert [round(v, 3) for v in _h["ref"]] == [0.442, 0.558] and [round(v, 3) for v in _h["cur"][_j]] == [0.798, 0.202]
_c = _u21["drift"]["campaign"]; _k = _u21["dep"].index(24)                                                                 # May 2010
Fr, Fn = np.cumsum(_c["ref"]), np.cumsum(_c["cur"][_k])
assert [round(v, 3) for v in Fr[:4]] == [0.326, 0.609, 0.737, 0.872] and [round(v, 3) for v in Fn[:4]] == [0.577, 0.778, 0.915, 0.987]
assert [round(b_ - a_, 3) for a_, b_ in zip([0.326, 0.609, 0.737, 0.872], [0.577, 0.778, 0.915, 0.987])] == [0.251, 0.169, 0.178, 0.115]; close(_c["ks"][_k][0], 0.251, 3)      # gaps from the rounded shares shown
for m_, shown in ((1176, 0.008), (234, 0.039), (75, 0.12)): close(9 * (1 / 27729 + 1 / m_), shown, 3 if shown < 0.1 else 2)
_rng = np.random.default_rng(0); _sim = [psi_(np.maximum(_rng.multinomial(234, [0.1] * 10) / 234, 1e-4), np.maximum(_rng.multinomial(27729, [0.1] * 10) / 27729, 1e-4)) for _ in range(4000)]
assert abs(np.mean(_sim) - 0.039) < 0.004, np.mean(_sim)                                                                 # the approximation holds for these sizes
_M = {m["t"]: m for m in _u21["months"]}; _nv = _u21["policies"]["never"]["delay"][0]
assert _M[8]["n"] == 1176 and round(_nv[0][0], 3) == 0.066 and round(1176 * _nv[0][0]) == 78 and round(1176 * _M[8]["rate"]) == 38
assert _M[24]["n"] == 234 and round(_nv[16][0], 3) == 0.082 and round(234 * _nv[16][0]) == 19 and round(234 * _M[24]["rate"]) == 134

# ---------- unit 22: fairness ----------
_l = pd.read_csv(ROOT / "notebooks/data/loan_applications.csv"); _u22 = json.load(open(ROOT / "site/data/u22.json")); _m = _u22["models"]
_h = _l.groupby("group").agg(n=("group", "size"), ap=("approved", "mean"), rp=("repaid", "mean"), inc=("income", "median"))
assert _h.n.tolist() == [3927, 2073] and [round(v, 3) for v in _h.ap] == [0.847, 0.614] and [round(v, 3) for v in _h.rp] == [0.856, 0.804] and _h.inc.tolist() == [46300, 35600]
close(0.614 / 0.847, 0.72); close(0.480 / 0.917, 0.52); close(0.691 / 0.806, 0.86)
assert round(_m["approved-all"]["B"]["sel"], 3) == 0.480 and round(_m["approved-all"]["A"]["sel"], 3) == 0.917 and round(_m["repaid-noproxy"]["B"]["sel"], 3) == 0.691 and round(_m["repaid-noproxy"]["A"]["sel"], 3) == 0.806
_r = _m["repaid-noproxy"]; assert [round(_r[G][k], 3) for G in "AB" for k in ("tpr", "fpr", "ppv")] == [0.861, 0.478, 0.915, 0.772, 0.358, 0.899]
close(1 - 0.772, 0.228, 3); close(1 - 0.861, 0.139, 3)
close(0.856 / 0.144, 5.94); close(0.085 / 0.915, 0.093, 3); close(5.94 * 0.093 * 0.861, 0.48); close(0.805 / 0.195, 4.13); close(0.101 / 0.899, 0.112, 3); close(4.13 * 0.112 * 0.772, 0.36)
pa_, pl_ = (_l.group == "B").mean(), _l.approved.mean(); pb1, pb0 = ((_l.group == "B") & (_l.approved == 1)).mean(), ((_l.group == "B") & (_l.approved == 0)).mean()
assert round(pa_, 4) == 0.3455 and round(pl_, 4) == 0.7665 and round(pb1, 4) == 0.2120 and round(pb0, 4) == 0.1335
close(pa_ * pl_ / pb1, 1.25); close(pa_ * (1 - pl_) / pb0, 0.60); close(1272 * 1.25 / (1272 * 1.25 + 801 * 0.60), 0.77)
assert ((_l.group == "B") & (_l.approved == 1)).sum() == 1272 and ((_l.group == "B") & (_l.approved == 0)).sum() == 801
_c = _u22["calib"]; assert round(_c["A"][-1][1], 3) == 0.944 and round(_c["B"][-1][1], 3) == 0.941

# ---------- page "How to read the formulas" ----------
v = np.array([4, 7, 1, 8, 5]); assert v[:3].sum() == 12 and v.sum() == 25 and v.mean() == 5
close(np.var([2, 4, 9]), 8.7, 1); assert 2 * 4 * 9 == 72 and 4 * 30 + 0.5 * 100 == 170 and math.hypot(3, 4) == 5
close(math.log10(100 * 1000), 5); close(math.log(0.5), -0.69); close(math.log(0.1), -2.30); close(math.log(0.01), -4.61)
close(12 / 20, 0.6); close(12 / 16, 0.75); close((2.030 - 2.000) / 0.01, 3); close(0.50 - 0.1 * 3, 0.20)
close(np.mean([1, 2, 3, 4, 5, 6]), 3.5, 1); close(0.75 / 0.25, 3)

print("all worked examples check out")
