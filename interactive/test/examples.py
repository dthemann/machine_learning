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

# ---------- page "How to read the formulas" ----------
v = np.array([4, 7, 1, 8, 5]); assert v[:3].sum() == 12 and v.sum() == 25 and v.mean() == 5
close(np.var([2, 4, 9]), 8.7, 1); assert 2 * 4 * 9 == 72 and 4 * 30 + 0.5 * 100 == 170 and math.hypot(3, 4) == 5
close(math.log10(100 * 1000), 5); close(math.log(0.5), -0.69); close(math.log(0.1), -2.30); close(math.log(0.01), -4.61)
close(12 / 20, 0.6); close(12 / 16, 0.75); close((2.030 - 2.000) / 0.01, 3); close(0.50 - 0.1 * 3, 0.20)
close(np.mean([1, 2, 3, 4, 5, 6]), 3.5, 1); close(0.75 / 0.25, 3)

print("all worked examples check out")
