# %% setup | Imports and the two series
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

air = pd.read_csv("data/airline_passengers.csv", parse_dates=["month"], index_col="month")["passengers"].asfreq("MS")
bike = pd.read_csv("data/bike_day.csv", parse_dates=["date"], index_col="date")
rentals = bike["rentals"]
print(f"airline passengers: {len(air)} months, {air.index[0]:%Y-%m} to {air.index[-1]:%Y-%m}")
print(f"bike rentals:       {len(rentals)} days, {rentals.index[0]:%Y-%m-%d} to {rentals.index[-1]:%Y-%m-%d}, mean {rentals[:365].mean():.0f} per day in 2011 and {rentals[365:].mean():.0f} in 2012")

# %% airline | A monthly series: seasonal naive, exponential smoothing, and a tree that cannot extrapolate
from statsmodels.tsa.holtwinters import ExponentialSmoothing
train, test = air[:-24], air[-24:]                                    # the last two years are the future
time_and_month = lambda index: np.column_stack([(index.year - 1949) * 12 + index.month, index.month])
forecasts = {
    "seasonal naive (same month last year)": np.tile(train[-12:].values, 2),
    "Holt-Winters exponential smoothing": ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12).fit().forecast(24).values,
    "boosting on time index and month": HistGradientBoostingRegressor(min_samples_leaf=3, random_state=0).fit(time_and_month(train.index), train).predict(time_and_month(test.index)),
}
scale = np.mean(np.abs(train.values[12:] - train.values[:-12]))       # in-sample MAE of the seasonal naive forecast
for name, forecast in forecasts.items():
    error = np.abs(forecast - test.values)
    print(f"{name:38s} MAE {error.mean():5.1f}   MAPE {np.mean(error / test.values):6.1%}   MASE {error.mean() / scale:.2f}")

# %% frame | Lag features: one row per forecast day and horizon
#: Every feature must be known on the day the forecast is made. Levels are divided by the mean of the last seven days, so the model learns ratios and can follow a rising level. The weather of the target day is not known in advance. It is included only to measure what a perfect weather forecast would be worth.
H = 28
level = rentals.rolling(7).mean()
level28, temp7 = rentals.rolling(28).mean(), bike["temp_c"].rolling(7).mean()
def rows_for(h):
    made = rentals.index[27:len(rentals) - h]                          # the day the forecast is made
    day = made + pd.Timedelta(days=h)                                  # the day being forecast
    same_weekday = day - pd.Timedelta(days=7 * int(np.ceil(h / 7)))    # the latest observed day with that weekday
    return pd.DataFrame({
        "made": made, "day": day, "h": h, "level": level[made].values,
        "last": rentals[made].values / level[made].values,
        "same_weekday": rentals[same_weekday].values / level[made].values,
        "trend": level[made].values / level28[made].values,
        "weekday": day.dayofweek, "holiday": bike.loc[day, "holiday"].values, "workingday": bike.loc[day, "workingday"].values,
        "temp": bike.loc[day, "temp_c"].values, "temp_change": bike.loc[day, "temp_c"].values - temp7[made].values,
        "humidity": bike.loc[day, "humidity"].values, "wind": bike.loc[day, "wind_kmh"].values, "weather": bike.loc[day, "weather"].values,
        "ratio": rentals[day].values / level[made].values})            # the target
frame = pd.concat([rows_for(h) for h in range(1, H + 1)], ignore_index=True)
known = ["h", "last", "same_weekday", "trend", "weekday", "holiday", "workingday"]
weather = ["temp", "temp_change", "humidity", "wind", "weather"]
print(f"{len(frame):,} rows, {len(known)} features known in advance, {len(weather)} weather features of the target day")
print(frame[["made", "day", "h", "level", "last", "same_weekday", "trend", "ratio"]].iloc[[0, 5000, 19000]].to_string(index=False, float_format="%.2f"))

# %% backtest | Rolling-origin backtest: 49 forecasts of the next 28 days
origins = pd.date_range("2012-01-01", "2012-12-02", freq="7D")
boosted = lambda: HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=6, learning_rate=0.05, random_state=0)
results = []
for origin in origins:
    past, future = frame[frame.day <= origin], frame[frame.made == origin]      # everything observed so far; the next 28 days
    out = pd.DataFrame({"origin": origin, "h": future.h, "actual": future.ratio * future.level,
                        "seasonal naive": future.same_weekday * future.level, "7-day mean": future.level})
    for name, columns in (("boosting", known), ("boosting + weather", known + weather)):
        model = boosted().fit(past[columns], np.log(past.ratio))
        out[name] = np.exp(model.predict(future[columns])) * future.level
    results.append(out)
results = pd.concat(results)
models = ["seasonal naive", "7-day mean", "boosting", "boosting + weather"]
errors = results[models].sub(results.actual, axis=0).abs()
table = errors.groupby(pd.cut(results.h, [0, 7, 14, 21, 28], labels=["days 1-7", "days 8-14", "days 15-21", "days 22-28"]), observed=True).mean()
table.loc["all 28 days"] = errors.mean()
print("mean absolute error in rentals per day"); print(table.round(0).astype(int).to_string())
print("\nbias (forecast minus actual):", results[models].sub(results.actual, axis=0).mean().round(0).astype(int).to_dict())

# %% shuffle | What a shuffled split would have claimed
from sklearn.model_selection import KFold, cross_val_predict
same_rows = frame.made.isin(origins)                                    # score exactly the forecasts of the backtest
for name, columns in (("boosting", known), ("boosting + weather", known + weather)):
    shuffled = np.exp(cross_val_predict(boosted(), frame[columns], np.log(frame.ratio), cv=KFold(5, shuffle=True, random_state=0)))
    claimed = np.mean(np.abs(shuffled - frame.ratio)[same_rows] * frame.level[same_rows])
    print(f"{name:20s} shuffled 5-fold CV claims MAE {claimed:5.0f}   the backtest measured {errors[name].mean():5.0f}")

# %% nb1 | Plots: decomposition, the airline forecasts and one backtest window
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
seasonal_decompose(air, model="multiplicative", period=12).plot(); plt.gcf().set_size_inches(9, 6); plt.show()
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(air["1955":].index, air["1955":].values, color="black", label="actual")
for name, forecast in forecasts.items(): ax.plot(test.index, forecast, label=name)
ax.legend(); ax.set(title="Two years ahead", ylabel="passengers, thousands"); plt.show()
one, shown = results[results.origin == "2012-06-17"], rentals["2012-05-01":"2012-07-15"]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(shown.index, shown.values, color="black", label="actual")
for name in models: ax.plot(pd.Timestamp("2012-06-17") + pd.to_timedelta(one.h, unit="D"), one[name], label=name)
ax.axvline(pd.Timestamp("2012-06-17"), color="grey", ls="--"); ax.legend(); ax.set(title="Forecast made on 17 June 2012", ylabel="rentals per day"); plt.show()
