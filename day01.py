# 1. Import necessary libraries
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

print("Libraries imported successfully.")

# 2. Load and Prepare the Data
# ---
# Replace 'your_sales_data.csv' with the actual path to your dataset.
# We'll also parse the 'Order Date' column as dates directly upon loading.
try:
    # Make sure 'train.csv' is in your C:\Furure_intren folder
    df = pd.read_csv('train.csv', parse_dates=['Order Date'])
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'train.csv' not found. Please download it and place it in the correct folder.")
    # Creating a sample dataframe for demonstration if file is not found
    print("Creating a sample dataframe for demonstration purposes.")
    data = {'Order Date': pd.to_datetime(['2021-01-01', '2021-01-02', '2021-01-03', '2021-01-04', '2021-01-05']),
            'Sales': [261.96, 731.94, 14.62, 957.57, 22.36]}
    df = pd.DataFrame(data)


# Inspect the data
print("\nFirst 5 rows of the dataset:")
print(df.head())
print("\nData Info:")
df.info()

# ---
# Prophet has a strict requirement for column names:
# The date column must be named 'ds'
# The value column to be forecasted must be named 'y'
# ---
# Let's select and rename the columns we need.
sales_df = df[['Order Date', 'Sales']].rename(columns={'Order Date': 'ds', 'Sales': 'y'})

# We need to aggregate the sales data by day, as there might be multiple sales on the same day.
sales_df_daily = sales_df.groupby('ds').sum().reset_index()

print("\nPrepared data for Prophet:")
print(sales_df_daily.head())


# 3. Initialize and Train the Model
# ---
# Prophet can automatically detect weekly and yearly seasonality.
# We can also add holidays if we have that data.
# ---
model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
model.fit(sales_df_daily)
print("\nModel training complete.")


# 4. Generate Future Predictions
# ---
# Create a dataframe for future dates to predict on.
# Let's forecast for the next 365 days (1 year).
# ---
future_dates = model.make_future_dataframe(periods=365)
print("\nFuture dates dataframe created:")
print(future_dates.tail())

# Make predictions
forecast = model.predict(future_dates)
print("\nForecasting complete.")


# 5. Explore the Forecast Data
# ---
# The 'forecast' dataframe contains the prediction ('yhat'),
# uncertainty intervals ('yhat_lower', 'yhat_upper'), and components (trend, seasonalities).
# ---
print("\nForecast dataframe columns:")
print(forecast.columns)
print("\nLast 5 rows of the forecast:")
# We select key columns for a cleaner view
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend']].tail())


# 6. Visualize the Forecast (in Python for a quick check)
# ---
# Prophet has built-in plotting functions to quickly see the results.
# ---
print("\nGenerating forecast plot...")
fig1 = model.plot(forecast)
plt.title("Sales Forecast for the Next Year")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

print("Generating components plot...")
fig2 = model.plot_components(forecast)
plt.show()


# 7. Export Data for Power BI
# ---
# This is the most important step for your deliverable.
# We will save the forecast data to a CSV file.
# Power BI will then connect to this file.
# ---
# Select only the most relevant columns for the dashboard
output_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend']]

# We also want to merge the actual sales ('y') back in for comparison
final_output = pd.merge(output_df, sales_df_daily, on='ds', how='left')

# Rename columns for clarity in Power BI
final_output = final_output.rename(columns={
    'ds': 'Date',
    'yhat': 'PredictedSales',
    'yhat_lower': 'LowerConfidence',
    'yhat_upper': 'UpperConfidence',
    'y': 'ActualSales',
    'trend': 'Trend',
    'yearly_seasonality': 'YearlySeasonality',
    'weekly_seasonality': 'WeeklySeasonality'
})

# Save to CSV
final_output.to_csv('sales_forecast_for_powerbi.csv', index=False)

print("\nSuccessfully exported 'sales_forecast_for_powerbi.csv'. Ready for Power BI!")