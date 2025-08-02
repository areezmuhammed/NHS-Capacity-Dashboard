import pandas as pd
import plotly.graph_objs as go
from statsmodels.tsa.statespace.sarimax import SARIMAX

def load_nhs_data():
    # 1. Load occupied and available datasets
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

    # 4. Merge datasets
    df = pd.merge(
        df_occ,
        df_avail,
        on=["Effective_Snapshot_Date", "Organisation_Code", "Sector"],
        suffixes=('_occ', '_avail')
    )

    # 5. Rename columns
    df = df.rename(columns={
        "Number_Of_Beds_occ": "Occupied_Beds",
        "Number_Of_Beds_avail": "Available_Beds"
    })

    # 6. Calculate occupancy rate and filter invalid rows
    df = df[df["Available_Beds"].fillna(0) > 0]
    df["Occupancy_Rate"] = (df["Occupied_Beds"] / df["Available_Beds"]) * 100
    df = df[df["Occupancy_Rate"] <= 1000]  # Remove extreme outliers

    # 7. Summary before grouping
    trust_count = df["Organisation_Code"].nunique()

    # 8. Group by date to get total beds occupied/available
    df_grouped = df.groupby("Effective_Snapshot_Date").agg({
        "Occupied_Beds": "sum",
        "Available_Beds": "sum"
    }).reset_index()

    df_grouped = df_grouped[df_grouped["Available_Beds"] > 0]
    df_grouped["Occupancy_Rate"] = (df_grouped["Occupied_Beds"] / df_grouped["Available_Beds"]) * 100

    # 9. Remove future-compromised data
    cut_off_date = pd.to_datetime('2023-12-31')
    df_grouped = df_grouped[df_grouped["Effective_Snapshot_Date"] <= cut_off_date]

    latest_date = df_grouped["Effective_Snapshot_Date"].max().strftime('%d %b %Y')
    avg_occupancy_rate = round(df_grouped['Occupancy_Rate'].mean(), 2)

    # 10. Prepare time series data for SARIMAX
    ts = df_grouped.set_index("Effective_Snapshot_Date")["Occupied_Beds"]
    ts = ts.asfreq('D').fillna(method='ffill')  # Daily freq, forward fill missing

    # 11. Fit SARIMAX model (weekly seasonality)
    model = SARIMAX(ts, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7))
    results = model.fit(disp=False)

    # 12. Forecast next 60 days
    forecast = results.get_forecast(steps=60)
    forecast_mean = forecast.predicted_mean.clip(lower=0)
    conf_int = forecast.conf_int().clip(lower=0)

    forecast_index = pd.date_range(start=ts.index[-1] + pd.Timedelta(days=1), periods=60, freq='D')
    forecast_mean.index = forecast_index
    conf_int.index = forecast_index

    # 13. Plot forecast chart
    fig_forecast = go.Figure()

    fig_forecast.add_trace(go.Scatter(
        x=ts.index,
        y=ts.values,
        name="Actual Occupied Beds",
        line=dict(color="red")
    ))

    fig_forecast.add_trace(go.Scatter(
        x=forecast_mean.index,
        y=forecast_mean,
        name="Forecasted Occupied Beds",
        line=dict(color="blue", dash="dash")
    ))

    fig_forecast.add_trace(go.Scatter(
        x=forecast_mean.index,
        y=conf_int.iloc[:, 1],
        line=dict(color="lightblue"),
        showlegend=False
    ))

    fig_forecast.add_trace(go.Scatter(
        x=forecast_mean.index,
        y=conf_int.iloc[:, 0],
        fill='tonexty',
        fillcolor='rgba(173, 216, 230, 0.3)',
        line=dict(color="lightblue"),
        showlegend=False
    ))

    fig_forecast.update_layout(
        title="60-Day Forecast of Occupied Beds (SARIMAX)",
        xaxis_title="Date",
        yaxis_title="Occupied Beds",
        template="plotly_white"
    )

    forecast_html = fig_forecast.to_html(full_html=False)

    # 14. Main dashboard chart
    fig_main = go.Figure()

    fig_main.add_trace(go.Scatter(
        x=df_grouped["Effective_Snapshot_Date"],
        y=df_grouped["Occupied_Beds"],
        mode="lines+markers",
        name="Occupied Beds",
        line=dict(color="red")
    ))

    fig_main.add_trace(go.Scatter(
        x=df_grouped["Effective_Snapshot_Date"],
        y=df_grouped["Available_Beds"],
        mode="lines+markers",
        name="Available Beds",
        line=dict(color="green")
    ))

    fig_main.add_trace(go.Scatter(
        x=df_grouped["Effective_Snapshot_Date"],
        y=df_grouped["Occupancy_Rate"],
        mode="lines",
        name="Occupancy Rate (%)",
        yaxis="y2",
        line=dict(color="orange", dash="dot")
    ))

    fig_main.update_layout(
        title="NHS Bed Availability vs Occupancy Over Time",
        xaxis_title="Date",
        yaxis=dict(title="Number of Beds"),
        yaxis2=dict(title="Occupancy Rate (%)", overlaying="y", side="right"),
        legend=dict(x=0, y=1),
        template="plotly_white"
    )

    chart_html = fig_main.to_html(full_html=False)

    # 15. Prepare forecast dataframe for output
    forecast_df = pd.DataFrame({
        'Date': forecast_mean.index,
        'Forecast': forecast_mean.values,
        'Lower Bound': conf_int.iloc[:, 0].values,
        'Upper Bound': conf_int.iloc[:, 1].values
    })

    # 16. Return all useful info
    return {
        'trust_count': trust_count,
        'latest_date': latest_date,
        'avg_occupancy_rate': avg_occupancy_rate,
        'chart_html': chart_html,
        'forecast_html': forecast_html,
        'forecast_df': forecast_df,
        'merged_df': df
    }
