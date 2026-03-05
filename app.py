import streamlit as st
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import matplotlib.pyplot as plt


# Forecasting function
def get_sales_forecast(df, periods=6):

    # Prepare monthly data
    ts = df.groupby(
        df["Order Date"].dt.to_period("M")
    )["Sales"].sum()

    ts.index = ts.index.to_timestamp()

    # Train model
    model = ARIMA(ts, order=(5,1,0))
    model_fit = model.fit()

    # Forecast
    forecast = model_fit.forecast(steps=periods)

    return ts, forecast

st.set_page_config(page_title="Business Revenue & Market Trend Dashboard", layout="wide")

st.title("📊 Business Revenue & Market Trend Analytics")
st.markdown("Analyze revenue growth, market performance, and trends.")


def load_data():
    return pd.read_csv("Global_Superstore.csv", encoding="latin1")
df = load_data()

df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True)
df['Year'] = df['Order Date'].dt.year

st.sidebar.header("Filters")

selected_year = st.sidebar.selectbox(
    "Select Year",
    sorted(df['Year'].unique())
)

selected_category = st.sidebar.multiselect(
    "Select Category",
    df['Category'].unique(),
    default=df['Category'].unique()
)

filtered_df = df[
    (df['Year'] == selected_year) &
    (df['Category'].isin(selected_category))
]

total_revenue = filtered_df['Sales'].sum()
total_profit = filtered_df['Profit'].sum()
total_orders = filtered_df['Order ID'].nunique()

col1, col2, col3 = st.columns(3)

col1.metric("Total Revenue", f"${total_revenue:,.0f}")
col2.metric("Total Profit", f"${total_profit:,.0f}")
col3.metric("Total Orders", total_orders)

monthly_revenue = (
    filtered_df
    .groupby(filtered_df['Order Date'].dt.to_period('M'))['Sales']
    .sum()
    .reset_index()
)

monthly_revenue['Order Date'] = monthly_revenue['Order Date'].astype(str)

st.subheader("📈 Monthly Revenue Trend")

st.line_chart(
    data=monthly_revenue,
    x='Order Date',
    y='Sales'
)
category_revenue = (
    filtered_df
    .groupby('Category')['Sales']
    .sum()
    .reset_index()
)
st.subheader("📊 Revenue by Category")

st.bar_chart(
    data=category_revenue,
    x='Category',
    y='Sales'
)
city_metrics = (
    filtered_df
    .groupby('City')[['Sales', 'Profit']]
    .sum()
    .sort_values(by='Sales', ascending=False)
    .head(10)
    .reset_index()
)
st.subheader("🏙️ Top 10 Cities: Revenue vs Profit")

col1, col2 = st.columns(2)

with col1:
    st.bar_chart(city_metrics.set_index('City')['Sales'])

with col2:
    st.bar_chart(city_metrics.set_index('City')['Profit'])

st.markdown("---")
st.subheader("🔮 Sales Forecast (Next 6 Months)")

# Get forecast
history, forecast = get_sales_forecast(filtered_df)
# Plot forecast
plt.figure(figsize=(10,5))

plt.plot(history, label="Historical Sales")
plt.plot(forecast, label="Forecasted Sales", linestyle="--")

plt.legend()
plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Sales Forecast")

st.pyplot(plt)
forecast_avg = float(forecast.mean())
last_actual = float(history.iloc[-1])

if forecast_avg > last_actual:
    st.success("Sales are projected to grow. Consider expanding inventory and increasing marketing spend.")
else:
    st.warning("Sales are projected to decline. Consider promotional campaigns and cost optimization strategies.")