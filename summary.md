# Project Report: House Price Prediction

## Objective
The objective of this project is to develop a machine learning regression model capable of predicting a property's fair value based on various housing features. By analyzing historical real estate data, this analysis identifies the key drivers of house prices to help real estate buyers, sellers, and investors make data-driven decisions.

## Dataset Overview
The dataset used is the **Housing Prices Dataset** from Kaggle, containing 545 real-world records. It features 13 columns including `price` (the continuous target variable) and predictors such as `area` (square footage), `bedrooms`, `bathrooms`, `stories`, and specific amenities (e.g., `guestroom`, `airconditioning`, `parking`).

## Data Cleaning & Preprocessing
To ensure accurate model predictions, the raw data underwent several preprocessing steps:
- Validated that no missing values or duplicate rows existed.
- Handled categorical variables by converting binary string responses (yes/no) into numeric formats (1/0).
- Applied One-Hot Encoding to the `furnishingstatus` column to remove arbitrary ordinal ranking.

## Models Used
Two different regression models were built using an 80/20 train/test split (Random State: 42):
1. **Linear Regression:** A traditional parametric model capturing linear relationships between features and price.
2. **Random Forest Regressor:** An ensemble learning method (100 estimators) capable of modeling non-linear interactions and inherently ranking feature importance.

## Results
Both models were evaluated on the test set against Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score metrics:
- **Linear Regression:** MAE ~ 970,043 | RMSE ~ 1,324,507 | R² Score ~ 0.653
- **Random Forest Regressor:** MAE ~ 1,027,515 | RMSE ~ 1,385,081 | R² Score ~ 0.620

## Visualizations
The analysis includes six detailed charts located in the `charts/` directory to aid understanding:
1. `price_distribution.png`: Histogram showing house prices follow a slight right-skewed distribution.
2. `correlation_heatmap.png`: Identifies which raw numerical features are strongly correlated to price.
3. `actual_vs_predicted.png`: Demonstrates model alignment with a 45-degree reference line.
4. `feature_importance.png`: Visual ranking of the most critical house features based on the Random Forest.
5. `price_vs_area.png`: Scatter plot confirming the direct linear growth of price vs square footage.
6. `price_vs_bathrooms.png`: Box plot displaying significant value jumps with additional bathrooms.

## Key Insights
1. **Area is the most influential feature:** Physical property size is the undeniable primary driver of cost.
2. **Bathrooms significantly affect price:** Homes with three or more bathrooms command massive premiums over smaller houses.
3. **Air Conditioning has a measurable impact:** Among the yes/no amenities (basement, guestroom, etc.), air conditioning proved to be the most critical value-adder.
4. **Best Performing Model:** While Random Forests provided excellent insights into feature importance, the **Linear Regression** model actually performed best on this specific dataset, explaining ~65% of the total variance, indicating that the relationships in this specific housing market are largely linear.

## Business Recommendations
For real estate investors or home flippers aiming to maximize their Return on Investment (ROI):
While increasing the square footage (`area`) increases home value the most, it is an extremely costly and lengthy endeavor. **Focus on adding an extra bathroom and ensuring the property has central air conditioning.** These two upgrades are highly prized by buyers in this demographic and offer the most realistic and cost-effective strategy for bumping a home into a higher pricing tier.

## Conclusion
This regression analysis successfully identified that house prices are strongly, linearly correlated to fundamental size constraints (Area, Bathrooms) and cooling comfort (Air Conditioning). By leveraging the Linear Regression model, the business can now predict property prices with reasonable accuracy to evaluate whether a house is overvalued or undervalued on the market.
