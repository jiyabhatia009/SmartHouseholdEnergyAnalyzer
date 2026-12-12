Smart Household Energy Analyzer
Mini project: electricity consumption analysis and forecasting using real household data.

Features
Cleaning of the UCI minute-level data (missing values, hourly and daily aggregation)
Patterns: weekday x hour heatmap, day-of-week and monthly seasonality, appliance split
Anomaly detection with Isolation Forest (adjustable sensitivity)
Forecasting with 4 models (Linear Regression, Random Forest, Gradient Boosting, SARIMA), compared by MAE, RMSE, MAPE
Slab-based billing, CO2 estimate, data-driven saving tips
Setup
Download "Individual household electric power consumption" from the UCI Machine Learning Repository.
Extract it and put household_power_consumption.txt in the data/ folder.
Run:
python -m pip install -r requirements.txt
python -m streamlit run app.py
Files
analysis.py all data and ML logic
app.py Streamlit interface (5 tabs)
tools/make_demo_data.py optional test-data generator