import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# 1. Load datasets
df_occ = pd.read_csv(r"C:\Users\Areez\Desktop\Msc Data Science\NHS Occupancy\dataset\KH03-Occupied-Day-only.csv")
df_avail = pd.read_csv(r"C:\Users\Areez\Desktop\Msc Data Science\NHS Occupancy\dataset\KH03-Available-Day-only.csv")

# 2. Robust date parsing function (handles text + Excel serials)
def parse_date_robust(date_series):
    parsed_dates = pd.to_datetime(date_series, dayfirst=True, errors='coerce')
    excel_serial_mask = parsed_dates.isna() & pd.to_numeric(date_series, errors='coerce').notna()
    if excel_serial_mask.any():
        numeric_dates = pd.to_numeric(date_series[excel_serial_mask])
        excel_parsed = pd.to_datetime(numeric_dates, unit='D', origin='1899-12-30', errors='coerce')
        parsed_dates.loc[excel_serial_mask] = excel_parsed
    return parsed_dates

df_occ["Effective_Snapshot_Date"] = parse_date_robust(df_occ["Effective_Snapshot_Date"])
df_avail["Effective_Snapshot_Date"] = parse_date_robust(df_avail["Effective_Snapshot_Date"])

# 3. Drop rows with bad dates
df_occ.dropna(subset=["Effective_Snapshot_Date"], inplace=True)
df_avail.dropna(subset=["Effective_Snapshot_Date"], inplace=True)

# 4. Merge datasets on date, org code, and sector
df = pd.merge(
    df_occ,
    df_avail,
    on=["Effective_Snapshot_Date", "Organisation_Code", "Sector"],
    suffixes=('_occ', '_avail')
)

# 5. Rename columns for clarity
df = df.rename(columns={
    "Number_Of_Beds_occ": "Occupied_Beds",
    "Number_Of_Beds_avail": "Available_Beds"
})

# 6. Calculate occupancy rate and filter out invalid data
df = df[df["Available_Beds"].fillna(0) > 0]
df["Occupancy_Rate"] = (df["Occupied_Beds"] / df["Available_Beds"]) * 100
df = df[df["Occupancy_Rate"] <= 1000]  # remove outliers

# 7. Prepare dataframe for Prophet
df_prophet = df[["Effective_Snapshot_Date", "Occupied_Beds"]].rename(columns={"Effective_Snapshot_Date": "ds", "Occupied_Beds": "y"})
df_prophet = df_prophet.sort_values("ds")

# 8. Train on data up to 31 Dec 2023
train_end_date = pd.Timestamp("2023-12-31")
df_train = df_prophet[df_prophet["ds"] <= train_end_date]

# 9. Fit Prophet model
model = Prophet()
model.fit(df_train)

# 10. Create future dataframe from 1 Dec 2023 to 29 Feb 2024
future_dates = pd.date_range(start="2023-12-01", end="2024-02-29")
future = pd.DataFrame({"ds": future_dates})

# 11. Predict occupancy beds for future dates
forecast = model.predict(future)

# # 12. Print forecast output for this range
# print("📊 Prophet Forecast Output from December 2023 to February 2024:")
# print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]])

# # 13. Plot observed data + forecast
# plt.figure(figsize=(12,6))
# plt.plot(df_prophet["ds"], df_prophet["y"], "k.", label="Observed")
# plt.plot(forecast["ds"], forecast["yhat"], "b-", label="Forecast")
# plt.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"], color="lightblue", alpha=0.5)
# plt.title("Prophet Forecast of Occupied Beds (Dec 2023 - Feb 2024)")
# plt.xlabel("Date")
# plt.ylabel("Occupied Beds")
# plt.legend()
# plt.show()

data = {
    'ds': pd.date_range(start='2023-01-01', periods=365, freq='D'),
    'y': 100 + (pd.Series(range(365)) * 0.1)  # simple upward trend data
}
df = pd.DataFrame(data)

# Step 2: Fit Prophet model
model = Prophet()
model.fit(df)

# Step 3: Create future dates to forecast
future = model.make_future_dataframe(periods=90)  # forecast next 90 days (approx 3 months)

# Step 4: Predict the future values
forecast_df = model.predict(future)

# Step 5: Plot predictions with confidence interval
plt.figure(figsize=(12,6))
plt.plot(forecast_df['ds'], forecast_df['yhat'], label='Predicted', color='blue')
plt.fill_between(forecast_df['ds'], forecast_df['yhat_lower'], forecast_df['yhat_upper'], 
                 color='lightblue', alpha=0.5, label='Confidence Interval')
plt.title('Prophet Forecast')
plt.xlabel('Date')
plt.ylabel('Predicted Value')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()