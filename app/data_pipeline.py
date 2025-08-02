import pandas as pd
import plotly.graph_objs as go

def load_nhs_data():
    # 1. Load occupied and available datasets
    df_occ = pd.read_csv(r"C:\Users\Areez\Desktop\Msc Data Science\NHS Occupancy\dataset\KH03-Occupied-Day-only.csv")
    df_avail = pd.read_csv(r"C:\Users\Areez\Desktop\Msc Data Science\NHS Occupancy\dataset\KH03-Available-Day-only.csv")

    # 2. Convert snapshot date to datetime (safely)
    df_occ["Effective_Snapshot_Date"] = pd.to_datetime(df_occ["Effective_Snapshot_Date"], dayfirst=True, errors='coerce')
    df_avail["Effective_Snapshot_Date"] = pd.to_datetime(df_avail["Effective_Snapshot_Date"], dayfirst=True, errors='coerce')

    # 3. Drop rows with invalid/missing dates
    df_occ = df_occ.dropna(subset=["Effective_Snapshot_Date"])
    df_avail = df_avail.dropna(subset=["Effective_Snapshot_Date"])
    
    

    

    # 5. Merge datasets on date and trust
    df = pd.merge(
    df_occ,
    df_avail,
    on=["Effective_Snapshot_Date", "Organisation_Code", "Sector"],
    suffixes=('_occ', '_avail')
)
    # 4. Rename value columns to distinguish
    df = df.rename(columns={
    "Number_Of_Beds_occ": "Occupied_Beds",
    "Number_Of_Beds_avail": "Available_Beds"
})


    # Remove rows with NaN or 0 available beds
    df = df[df["Available_Beds"].fillna(0) > 0]  # Keep all positive beds
  # filter out very low availability too

    # Calculate occupancy rate
    df["Occupancy_Rate"] = (df["Occupied_Beds"] / df["Available_Beds"]) * 100

    # Remove rows with crazy occupancy rate (e.g., > 100%)
    df = df[df["Occupancy_Rate"] <= 1000]

    # 7. Summary stats
    trust_count = df["Organisation_Code"].nunique()
    latest_date = df["Effective_Snapshot_Date"].max().strftime('%d %b %Y')
    avg_occupancy_rate = round(df['Occupancy_Rate'].mean(), 2)

    # 8. Group by date to get totals
    df_grouped = df.groupby("Effective_Snapshot_Date").agg({
    "Occupied_Beds": "sum",
    "Available_Beds": "sum"
        }).reset_index()

# Avoid division by zero here too
    df_grouped = df_grouped[df_grouped["Available_Beds"] > 0]
    df_grouped["Occupancy_Rate"] = (df_grouped["Occupied_Beds"] / df_grouped["Available_Beds"]) * 100

    print("Occupancy Rate Preview:")
    print(df_grouped[["Effective_Snapshot_Date", "Occupancy_Rate"]].head())

    # 9. Create Plotly chart
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df_grouped["Effective_Snapshot_Date"],
        y=df_grouped["Occupied_Beds"],
        mode="lines+markers",
        name="Occupied Beds",
        line=dict(color="red")
    ))

    fig.add_trace(go.Scatter(
        x=df_grouped["Effective_Snapshot_Date"],
        y=df_grouped["Available_Beds"],
        mode="lines+markers",
        name="Available Beds",
        line=dict(color="green")
    ))

    fig.add_trace(go.Scatter(
        x=df_grouped["Effective_Snapshot_Date"],
        y=df_grouped["Occupancy_Rate"],
        mode="lines",
        name="Occupancy Rate (%)",
        yaxis="y2",
        line=dict(color="orange", dash="dot")
    ))

    # 10. Layout with secondary Y-axis for occupancy rate
    fig.update_layout(
        title="NHS Bed Availability vs Occupancy Over Time",
        xaxis_title="Date",
        yaxis=dict(title="Number of Beds"),
        yaxis2=dict(title="Occupancy Rate (%)", overlaying="y", side="right"),
        legend=dict(x=0, y=1),
        template="plotly_white"
    )

    chart_html = fig.to_html(full_html=False)

    return {
        'trust_count': trust_count,
        'latest_date': latest_date,
        'avg_occupancy_rate': avg_occupancy_rate,
        'chart_html': chart_html,
        'raw_df': df
    }
