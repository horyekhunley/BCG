# PowerCo Customer Churn Prediction

## Project Overview

This project aims to predict customer churn for PowerCo, a fictional power and gas utility company. By analyzing customer data and building a predictive model, we can identify customers who are likely to churn and develop strategies to retain them.

## Data

The project uses two main datasets:

*   `client_data.csv`: Contains information about the clients, including their consumption, contract details, and churn status.
*   `price_data.csv`: Contains information about the price of electricity and gas over time.

## Project Structure

The project is divided into three main tasks, each with its own Jupyter notebook:

1.  **Task 2: Exploratory Data Analysis (EDA):** `Task 2 - eda_starter.ipynb` and `Task 2 - Model Answer - EDA (2).ipynb`
2.  **Task 3: Feature Engineering:** `Task 3 - feature_engineering.ipynb` and `Task 3 - Model Answer - Feature Engineering.ipynb`
3.  **Task 4: Modeling:** `Task 4 - modeling_starter.ipynb` and `Task 4 - Model Answer - Modeling.ipynb`

## Tasks

### Task 2: Exploratory Data Analysis (EDA)

In this task, we performed an initial analysis of the data to understand its structure, identify patterns, and gain insights into the factors that might influence customer churn.

Key findings from the EDA include:

*   **Churn Rate:** Approximately 10% of customers have churned.
*   **Consumption:** The consumption data is highly skewed, with a long right tail, indicating the presence of outliers.
*   **Sales Channel:** The `channel_sales` feature has a significant impact on churn, with some channels having a higher churn rate than others. The 'MISSING' channel has a churn rate of 7.6%, which suggests it could be an important feature.

### Task 3: Feature Engineering

In this task, we created new features from the existing data to improve the predictive power of our model. The new features include:

*   **Price Sensitivity:**
    *   Difference between off-peak prices in December and the preceding January.
    *   Average price changes across different periods (off-peak, peak, mid-peak).
    *   Maximum price changes across periods and months.
*   **Tenure:** How long a company has been a client of PowerCo.
*   **Time-based Features:**
    *   `months_activ`: Number of months active until the reference date (Jan 2016).
    *   `months_to_end`: Number of months of the contract left until the reference date (Jan 2016).
    *   `months_modif_prod`: Number of months since the last modification until the reference date (Jan 2016).
    *   `months_renewal`: Number of months since the last renewal until the reference date (Jan 2016).

### Task 4: Modeling

In this task, we trained a Random Forest classifier to predict customer churn. The process included:

1.  **Data Sampling:** The data was split into training (75%) and testing (25%) sets.
2.  **Model Training:** A Random Forest classifier with 1000 estimators was trained on the training data.
3.  **Evaluation:** The model's performance was evaluated using the following metrics:
    *   **Accuracy:** 90.4%
    *   **Precision:** 81.8%
    *   **Recall:** 4.9%

The model is very good at predicting customers who will not churn, but it is not good at predicting customers who will churn. The low recall score indicates that the model is not able to identify a high percentage of the churners.

## How to Run

To run the project, you can execute the Jupyter notebooks in the following order:

1.  `Task 2 - eda_starter.ipynb`
2.  `Task 3 - feature_engineering.ipynb`
3.  `Task 4 - modeling_starter.ipynb`

Make sure you have all the required libraries installed.

## Key Findings & Conclusion

*   Net margin and consumption over 12 months are the top drivers for churn.
*   Margin on power subscription is also an influential driver.
*   Time-based features, such as tenure and months since the last contract update, are important predictors.
*   Price sensitivity is a weak contributor to churn.

The Random Forest model has a high accuracy but a low recall. This means that while it can accurately predict non-churners, it struggles to identify churners. To improve the model, further feature engineering and parameter tuning are needed.
