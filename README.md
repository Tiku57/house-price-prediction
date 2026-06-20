# House Price Prediction

A complete machine learning regression project that predicts house prices using housing attributes and compares multiple regression models.

## Project Overview

The objective of this project is to develop a machine learning regression model capable of predicting a property's fair value based on various housing features. By analyzing historical real estate data, this analysis identifies the key drivers of house prices to help real estate buyers, sellers, and investors make data-driven decisions.

## Dataset

Dataset: **Housing Prices Dataset**

Features include:
* Area
* Bedrooms
* Bathrooms
* Stories
* Main Road Access
* Guest Room
* Basement
* Hot Water Heating
* Air Conditioning
* Parking
* Preferred Area
* Furnishing Status

Target:
* Price

## Project Workflow

1. **Data Exploration**: Loading and inspecting the structure and statistical distributions of the data.
2. **Data Cleaning & Preprocessing**: Checking for missing values, removing duplicates, and handling string conversions.
3. **Feature Engineering**: Converting categorical variables to numeric format using binary mapping and One-Hot Encoding.
4. **Model Training**: Splitting the dataset into 80% training and 20% test sets, then training algorithms.
5. **Model Evaluation**: Assessing model accuracy using MAE, RMSE, and R² score.
6. **Data Visualization**: Creating visual charts to understand correlations, distributions, and model performance.
7. **Business Insights**: Interpreting model outputs to generate actionable real estate recommendations.

## Models Used

### Linear Regression
* Baseline regression model that assumes a linear relationship between features and the target.

### Random Forest Regressor
* Ensemble-based regression model that captures complex non-linear patterns and provides native feature importance ranking.

## Evaluation Metrics

Based on our testing, the models achieved the following metrics:
* **Mean Absolute Error (MAE)**: ~970k (Linear Regression) vs ~1.02m (Random Forest)
* **Root Mean Squared Error (RMSE)**: ~1.32m (Linear Regression) vs ~1.38m (Random Forest)
* **R² Score**: ~0.65 (Linear Regression) vs ~0.62 (Random Forest)

## Visualizations

The `charts/` directory contains key visual insights generated from the dataset:
* **House Price Distribution**: `price_distribution.png`
* **Correlation Heatmap**: `correlation_heatmap.png`
* **Actual vs Predicted Plot**: `actual_vs_predicted.png`
* **Feature Importance Plot**: `feature_importance.png`
* **Price vs Area**: `price_vs_area.png`
* **Price vs Bathrooms**: `price_vs_bathrooms.png`

## Key Findings

Based on notebook outputs:
* **Area is the most influential feature**: Square footage dominates the property's pricing structure.
* **Bathrooms significantly affect price**: Adding a bathroom provides a major leap in home value.
* **Air Conditioning has a measurable impact**: It is the most valued specific amenity in this dataset.
* **Larger properties generally command higher prices**: Verified by strong positive correlation in our scatter plots.
* **The best performing model**: Linear Regression slightly outperformed Random Forest Regressor on this specific dataset, explaining ~65% of the variance, suggesting strong linear relationships among the top features.

## How To Run

Provide installation and execution steps:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

```bash
jupyter notebook analysis.ipynb
```
or

Open directly in Google Colab. The notebook is configured to automatically prompt for the `Housing.csv` dataset upload if it detects a fresh Colab environment.

## Repository Structure

```
house-price-prediction/
│
├── analysis.ipynb
├── Housing.csv
├── README.md
├── summary.md
│
└── charts/
    ├── price_distribution.png
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    ├── feature_importance.png
    ├── price_vs_area.png
    └── price_vs_bathrooms.png
```

## Author

**Aaditya Sattawan**  
Integrated Dual Degree (B.Tech + M.Tech)  
Mechanical Engineering  
IIT (BHU) Varanasi  

GitHub: [https://github.com/Tiku57](https://github.com/Tiku57)
