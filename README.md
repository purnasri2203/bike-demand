# 🚲 Bike-Sharing Demand Prediction Dashboard

## 1. Project Overview

The Bike-Sharing Demand Prediction project is a machine-learning-based application designed to analyze and predict bike rental demand.

The project uses historical bike-sharing data, weather conditions, and time-related information to estimate the number of bike rentals.

An interactive dashboard is developed using Streamlit to visualize demand patterns and provide predictions.

## 2. Objectives

- Analyze historical bike-sharing data.
- Identify peak bike rental hours.
- Understand the relationship between weather and bike demand.
- Visualize daily and hourly rental patterns.
- Predict bike rental demand using machine learning.
- Provide an interactive dashboard for users.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Machine Learning

## 4. Project Structure

```text
Bike_Sharing_Dashboard/
│
├── app.py
├── bikes_clean.csv
├── bike_model.joblib
├── requirements.txt
└── README.md
```

## 5. Dataset Description

The cleaned dataset contains 17,379 records and 28 columns.

Important attributes include:

- Date and time
- Season
- Temperature
- Humidity
- Wind speed
- Weather conditions
- Working day
- Holiday
- Casual rentals
- Registered rentals
- Total bike rentals

## 6. Dashboard Features

### Data Visualization
- Total bike rentals
- Average rides per hour
- Casual customer percentage
- Busiest rental hour
- Average rides by hour
- Average rides by weather
- Daily rental trends

### Demand Prediction

Users can provide:

- Hour
- Day type
- Weather condition
- Temperature
- Month
- Season
- Day of the week
- Humidity
- Wind speed

The trained machine learning model predicts the expected number of bike rentals.

## 7. Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

## 8. Running the Application

Open the terminal inside the project folder.

Run:

```bash
streamlit run app.py
```

The dashboard will open in your web browser.

Default address:

```text
http://localhost:8501
```

## 9. Machine Learning Model

The project uses a trained Random Forest Regressor model saved as:

`bike_model.joblib`

The model uses 12 input features to predict bike rental demand.

The application loads the existing trained model using Joblib.

## 10. Expected Outcome

The project provides an interactive platform to:

- Understand bike rental demand.
- Identify demand patterns.
- Analyze weather-related effects.
- Predict expected bike rentals.
- Support better bike-sharing resource planning.

## 11. Conclusion

The Bike-Sharing Demand Prediction Dashboard combines data analysis, machine learning, and interactive visualization to estimate bike rental demand.

It helps users understand rental patterns and make more informed decisions about bike availability and resource management.

---

**Project:** Bike-Sharing Demand Prediction  
**Application:** Streamlit Dashboard  
**Language:** Python  
**Machine Learning Algorithm:** Random Forest Regressor
