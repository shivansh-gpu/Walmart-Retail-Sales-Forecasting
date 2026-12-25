import pandas as pd
import matplotlib.pyplot as plt 
df = pd.read_csv("data/train.csv.zip")
# print(df.head())
# print(df.shape)
# print(df.columns)
# print(df.info())
# print(df.isnull().sum())
# print(df.duplicated().sum())
df["Date"] = pd.to_datetime(df["Date"])
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
# print(df[["Date" , "Year" , "Month" , "Day"]].head())
# sales_by_date= df.groupby("Date")["Weekly_Sales"].sum()

# plt.figure(figsize=(12,5))
# plt.plot(sales_by_date)

# plt.title("Walmart Weekly Sales Trend")
# plt.xlabel("Date")
# plt.ylabel("total sales")

# plt.show()
# store_sales = df.groupby("Store")["Weekly_Sales"].sum()
# print(store_sales)
# plt.figure(figsize=(12, 5))

# store_sales.plot(kind="bar")

# plt.title("Total Sales by Walmart Store")
# plt.xlabel("Store")
# plt.ylabel("Total Sales")

# # plt.show()

# top_5 = store_sales.sort_values(ascending=False).head(5)

# print(top_5)
# holiday_sales = df.groupby("IsHoliday")["Weekly_Sales"].mean()

# print(holiday_sales)
# holiday_sales.plot(kind="bar")

# plt.title("Average Sales: Holiday vs Non-Holiday")
# plt.xlabel("Is Holiday")
# plt.ylabel("Average Weekly Sales")
# plt.xticks(rotation=0)

# plt.show()
df["Month"] = df["Date"].dt.month
monthly_sales = df.groupby("Month")["Weekly_Sales"].sum()

# print(monthly_sales)  
top_month = monthly_sales.idxmax()
top_sales = monthly_sales.max()

# print("Highest selling month:", top_month)
# print("Total sales:", top_sales) 
# plt.figure(figsize=(10, 5))

# monthly_sales.plot(kind="bar")

# plt.title("Total Walmart Sales by Month")
# plt.xlabel("Month")
# plt.ylabel("Total Sales")
# plt.xticks(rotation=0)

# plt.show()
monthly_avg = df.groupby("Month")["Weekly_Sales"].mean()

# print(monthly_avg)
store_holiday_sales = df.groupby(
    ["Store", "IsHoliday"]
)["Weekly_Sales"].mean()

# print(store_holiday_sales.head(10))
holiday_comparison = df.groupby(
    ["Store", "IsHoliday"]
)["Weekly_Sales"].mean().unstack()

holiday_comparison.plot(kind="bar", figsize=(14, 6))

plt.title("Average Sales by Store: Holiday vs Non-Holiday")
plt.xlabel("Store")
plt.ylabel("Average Weekly Sales")
plt.legend(["Non-Holiday", "Holiday"])
plt.xticks(rotation=0)

# plt.show()
dept_sales = df.groupby("Dept")["Weekly_Sales"].sum()

top_dept = dept_sales.idxmax()
top_sales = dept_sales.max()

# print("Highest selling department:", top_dept)
# print("Total sales:", top_sales)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week

# print(df[["Date", "Year", "Month", "Week"]].head())
df["IsHoliday"] = df["IsHoliday"].astype(int)

# print(df[["IsHoliday"]].head())
# print("Number of stores:", df["Store"].nunique())
# print("Number of departments:", df["Dept"].nunique())
df = df.sort_values(["Store", "Dept", "Date"])
df["Lag_1"] = df.groupby(
    ["Store", "Dept"]
)["Weekly_Sales"].shift(1)
# print(df[["Store", "Dept", "Date", "Weekly_Sales", "Lag_1"]].head(10))
df["Lag_2"] = df.groupby(
    ["Store", "Dept"]
)["Weekly_Sales"].shift(2)

# print(df[["Date", "Weekly_Sales", "Lag_1", "Lag_2"]].head(10))
df["Rolling_Mean_2"] = df.groupby(
    ["Store", "Dept"]
)["Weekly_Sales"].transform(
    lambda x: x.shift(1).rolling(window=2).mean()
)
# print(df[[
#     "Date",
#     "Weekly_Sales",
#     "Lag_1",
#     "Lag_2",
#     "Rolling_Mean_2"
# ]].head(10))
# print(df[["Lag_1", "Lag_2", "Rolling_Mean_2"]].isnull().sum())
df = df.dropna(subset=[
    "Lag_1",
    "Lag_2",
    "Rolling_Mean_2"
])
# print(df[["Lag_1", "Lag_2", "Rolling_Mean_2"]].isnull().sum())
# print("Remaining rows:", len(df))
# print(df.columns.tolist())
# print(df.head())
features = [
    "Store",
    "Dept",
    "Month",
    "Year",
    "Week",
    "IsHoliday",
    "Lag_1",
    "Lag_2",
    "Rolling_Mean_2"
]

X = df[features]

y = df["Weekly_Sales"]

# print("X shapy shape:", X.shape)
# print("e:", y.shape)
# print("First date:", df["Date"].min())
# print("Last date:", df["Date"].max())
dates = sorted(df["Date"].unique())

split_index = int(len(dates) * 0.8)

split_date = dates[split_index]

# print("Total unique dates:", len(dates))
# print("Training ends before:", split_date)
# print("Testing starts from:", split_date)
train_mask = df["Date"] < split_date

X_train = X.loc[train_mask]
X_test = X.loc[~train_mask]

y_train = y.loc[train_mask]
y_test = y.loc[~train_mask]

# print("X_train:", X_train.shape)
# print("X_test:", X_test.shape)

# print("y_train:", y_train.shape)
# print("y_test:", y_test.shape)
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# print("First 10 predicted sales:")
# print(y_pred[:10])
comparison = pd.DataFrame({
    "Actual Sales": y_test.iloc[:10].values,
    "Predicted Sales": y_pred[:10]
})

# print(comparison)
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_test, y_pred)

# print("Mean Absolute Error:", mae)
from sklearn.metrics import mean_squared_error
import numpy as np

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

# print("Root Mean Squared Error:", rmse)
from sklearn.metrics import r2_score
r2 = r2_score(y_test, y_pred)

# print("R2 Score:", r2)
baseline_pred = X_test["Lag_1"]
baseline_mae = mean_absolute_error(y_test, baseline_pred)

# print("Baseline MAE:", baseline_mae)
# print("Baseline MAE:", baseline_mae)
# print("Random Forest MAE:", mae)
improvement = (
    (baseline_mae - mae) / baseline_mae
) * 100

# print("Improvement:", improvement, "%")
importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# print(feature_importance)
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.gca().invert_yaxis()

# plt.show()
results = pd.DataFrame({
    "Model": ["Baseline", "Random Forest"],
    "MAE": [baseline_mae, mae],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, baseline_pred)),
        rmse
    ],
    "R2": [
        r2_score(y_test, baseline_pred),
        r2
    ]
})

# print(results)
plt.figure(figsize=(12, 5))

plt.plot(
    y_test.iloc[:100].values,
    label="Actual Sales"
)

plt.plot(
    y_pred[:100],
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Walmart Sales")
plt.xlabel("Observations")
plt.ylabel("Weekly Sales")
plt.legend()

# plt.show()
plot_data = df.loc[
    X_test.index,
    ["Store", "Dept", "Date", "Weekly_Sales"]
].copy()

plot_data["Predicted_Sales"] = y_pred

single_store = plot_data[
    (plot_data["Store"] == 1) &
    (plot_data["Dept"] == 1)
].sort_values("Date")

plt.figure(figsize=(12, 5))

plt.plot(
    single_store["Date"],
    single_store["Weekly_Sales"],
    label="Actual Sales"
)

plt.plot(
    single_store["Date"],
    single_store["Predicted_Sales"],
    label="Predicted Sales"
)

plt.title("Store 1 - Department 1: Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
# plt.show()
# print("Number of observations:", len(single_store))
# print(single_store[["Date", "Weekly_Sales", "Predicted_Sales"]].head())
single_mae = mean_absolute_error(
    single_store["Weekly_Sales"],
    single_store["Predicted_Sales"]
)
# print("Store 1 Department 1 MAE:", single_mae)
# print("Observations:", len(single_store))
# print("First test date:", single_store["Date"].min())
# print("Last test date:", single_store["Date"].max())
single_baseline = X_test.loc[
    single_store.index, "Lag_1"
]
single_baseline_mae = mean_absolute_error(
    single_store["Weekly_Sales"],
    single_baseline
)
# print("Store 1 Baseline MAE:", single_baseline_mae)
# print("Store 1 Random Forest MAE:", single_mae)
train_dates = sorted(
    df.loc[X_train.index, "Date"].unique()
)
val_split_index = int(len(train_dates) * 0.8)

val_split_date = train_dates[val_split_index]
# print("Validation starts:", val_split_date)
train_period_dates = df.loc[X_train.index, "Date"]

fit_mask = train_period_dates < val_split_date

X_fit = X_train.loc[fit_mask]
X_val = X_train.loc[~fit_mask]

y_fit = y_train.loc[fit_mask]
y_val = y_train.loc[~fit_mask]

# print("Training subset:", X_fit.shape)
# print("Validation subset:", X_val.shape)
validation_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)
validation_model.fit(X_fit, y_fit)

val_pred = validation_model.predict(X_val)
val_mae = mean_absolute_error(y_val, val_pred)

val_mse = mean_squared_error(y_val, val_pred)

val_rmse = np.sqrt(val_mse)

val_r2 = r2_score(y_val, val_pred)

# print("Validation MAE:", val_mae)
# print("Validation RMSE:", val_rmse)
# print("Validation R2:", val_r2)
val_baseline = X_val["Lag_1"]

val_baseline_mae = mean_absolute_error(
    y_val, val_baseline
)
# print("Baseline Validation MAE:", val_baseline_mae)
# print("Random Forest Validation MAE:", val_mae)
max_depth=15
n_estimators=100
model_10 = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model_10.fit(X_fit, y_fit)

pred_10 = model_10.predict(X_val)

mae_10 = mean_absolute_error(y_val, pred_10)
rmse_10 = np.sqrt(mean_squared_error(y_val, pred_10))
r2_10 = r2_score(y_val, pred_10)

# print("MAE:", mae_10)
# print("RMSE:", rmse_10)
# print("R2:", r2_10)
# import struct
# import psutil

# print("Python architecture:", struct.calcsize("P") * 8, "bit")
# print("Total RAM:", round(psutil.virtual_memory().total / (1024**3), 2), "GB")
# print("Available RAM:", round(psutil.virtual_memory().available / (1024**3), 2), "GB")
final_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=1
)

final_model.fit(X_train, y_train)

# print("Final model trained successfully!")
final_pred = final_model.predict(X_test)

# print("Predictions generated successfully!")
final_mae = mean_absolute_error(y_test, final_pred)

final_rmse = np.sqrt(
    mean_squared_error(y_test, final_pred)
)

final_r2 = r2_score(y_test, final_pred)

print("Final MAE:", final_mae)
print("Final RMSE:", final_rmse)
print("Final R2:", final_r2)
import joblib

joblib.dump(final_model, "sales_forecasting_model.pkl")

print("Model saved successfully!")