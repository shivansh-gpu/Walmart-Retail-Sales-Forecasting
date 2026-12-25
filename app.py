import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Walmart Sales Forecasting",
    page_icon="📊",
    layout="wide"
)

# Load model
model = joblib.load("sales_forecasting_model.pkl")
# Load historical sales data
@st.cache_data
def load_data():
    data = pd.read_csv("data/train.csv.zip")
    data["Date"] = pd.to_datetime(data["Date"])
    return data

df = load_data()

# Header
st.title("Walmart Sales Forecasting Dashboard")

st.markdown(
    "### Retail Sales Prediction using Machine Learning"
)

st.divider()

# Sidebar
st.sidebar.title("Forecast Settings")

store = st.sidebar.number_input(
    "Store Number", 1, 45, 1
)

dept = st.sidebar.number_input(
    "Department Number", 1, 81, 1
)

date = st.sidebar.date_input(
    "Forecast Date"
)

is_holiday = st.sidebar.selectbox(
    "Holiday Week?",
    ["No", "Yes"]
)

lag_1 = st.sidebar.number_input(
    "Previous Week Sales",
    min_value=0.0,
    value=20000.0
)

lag_2 = st.sidebar.number_input(
    "Sales Two Weeks Ago",
    min_value=0.0,
    value=18000.0
)

# Main dashboard
st.subheader("Sales Forecast Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Selected Store", store)
col2.metric("Selected Department", dept)
col3.metric("Forecast Year", date.year)

st.divider()

st.subheader("Generate Sales Prediction")

if st.button("Predict Weekly Sales", type="primary"):

    holiday_value = 1 if is_holiday == "Yes" else 0

    rolling_mean = (lag_1 + lag_2) / 2

    input_data = pd.DataFrame([{
        "Store": store,
        "Dept": dept,
        "Month": date.month,
        "Year": date.year,
        "Week": date.isocalendar().week,
        "IsHoliday": holiday_value,
        "Lag_1": lag_1,
        "Lag_2": lag_2,
        "Rolling_Mean_2": rolling_mean
    }])

    prediction = model.predict(input_data)[0]

    st.success("Sales prediction generated successfully!")

    st.metric(
        "Predicted Weekly Sales",
        f"${prediction:,.2f}"
    )

    # Sales comparison chart

    chart_data = pd.DataFrame({
    "Sales Type": [
        "Two Weeks Ago",
        "Previous Week",
        "Predicted Week"
    ],
    "Weekly Sales": [
        lag_2,
        lag_1,
        prediction
    ]
})

    st.subheader("Weekly Sales Comparison")

    st.bar_chart(
      chart_data.set_index("Sales Type")
) 

st.divider()

st.caption(
    "Walmart Retail Sales Forecasting | "
    "Powered by Random Forest Machine Learning"
)
st.divider()

st.header("Historical Sales Analysis")

# Calculate total sales by date
daily_sales = df.groupby("Date")["Weekly_Sales"].sum()

st.subheader("Walmart Overall Sales Trend")

st.line_chart(daily_sales)
st.divider()

st.subheader("Store-wise Sales Performance")

store_sales = (
    df.groupby("Store")["Weekly_Sales"]
    .sum()
    .sort_values(ascending=False)
)

st.bar_chart(store_sales)

# Display top 5 stores
st.subheader("Top 5 Performing Stores")

top_5_stores = store_sales.head(5)

st.dataframe(
    top_5_stores.reset_index(),
    use_container_width=True
) 
st.divider()

st.subheader("Department-wise Sales Performance")

dept_sales = (
    df.groupby("Dept")["Weekly_Sales"]
    .sum()
    .sort_values(ascending=False)
)

st.bar_chart(dept_sales)

# Top 10 departments
st.subheader("Top 10 Performing Departments")

top_10_depts = dept_sales.head(10)

st.dataframe(
    top_10_depts.reset_index(),
    use_container_width=True
)
st.divider()

st.header("Machine Learning Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Mean Absolute Error (MAE)",
    "1,524.88"
)

col2.metric(
    "Root Mean Squared Error (RMSE)",
    "3,227.32"
)

col3.metric(
    "R² Score",
    "0.9784"
)