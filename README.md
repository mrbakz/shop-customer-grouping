# Shop Customer Grouping

## 1. Project Overview

Shop Customer Grouping is a machine learning project that uses the K-Means clustering algorithm to group mall customers according to their age, annual income, and spending score.

The project aims to help businesses understand different customer segments and make better marketing decisions through customer data analysis.

The trained machine learning model is integrated into an interactive web application developed with Streamlit. Users can enter customer information and receive an assigned customer segment.

## 2. Project Objectives

- Analyze customer demographic and spending data.
- Identify meaningful customer segments using K-Means clustering.
- Apply feature scaling to prepare data for clustering.
- Evaluate the clustering model.
- Develop an interactive application for customer group prediction.
- Provide business recommendations based on identified customer segments.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## 4. Dataset Description

The project uses the Mall Customer Segmentation dataset, containing 200 customer records.

The dataset includes the following features:

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands of dollars |
| Spending Score (1-100) | Spending score assigned to each customer |

For the initial clustering model, three features were selected: Age, Annual Income, and Spending Score.

CustomerID was excluded because it is an identifier, while Gender was excluded from the initial model.

## 5. Methodology

The project followed these major steps:

1. Dataset Understanding
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Understanding the K-Means Algorithm
5. Feature Selection
6. Feature Scaling using StandardScaler
7. Model Development using K-Means
8. Model Evaluation
9. Cluster Interpretation and Business Recommendations
10. Streamlit Application Development
11. Application Testing

Five customer clusters were selected for the final model.

## 6. Identified Customer Segments

The model identified five customer groups:

| Cluster | Customer Segment |
|---|---|
| 0 | Low-Income, Low-Spending Customers |
| 1 | Moderate-Income, High-Spending Customers |
| 2 | High-Income, High-Spending Customers |
| 3 | High-Income, Low-Spending Customers |
| 4 | Moderate-Income, Moderate-Spending Customers |

These descriptions are interpretations of the cluster profiles, not predefined labels supplied to the algorithm.

## 7. Application Features

The Streamlit application provides:

- Customer information input.
- Customer cluster prediction.
- Customer segment descriptions.
- Business recommendations for each segment.
- Customer segmentation summary.
- Error handling for missing project files.

## 8. Project Structure

```text
shop-customer-grouping/
│
├── dataset/
│   └── Mall_Customers.csv
│
├── notebooks/
│   └── Shop_Customer_Grouping.ipynb
│
├── models/
│   ├── kmeans_model.pkl
│   └── scaler.pkl
│
├── app/
│   └── app.py
│
├── visualizations/
│
├── documentation/
│
└── README.md
```

## 9. Installation and Usage

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate into the project folder

```bash
cd shop-customer-grouping
```

### Step 3: Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib jupyter
```

### Step 4: Run the application

```bash
streamlit run app/app.py
```

The application will open in your web browser.

## 10. Application Testing

The application was tested using five customer profiles, and all five produced the expected cluster assignments.

Additional tests covered:

- Minimum and maximum input values.
- Repeated customer predictions.
- Customer segmentation summary.
- Missing model file handling.

The application successfully passed these tests.

## 11. Limitations

- The model was developed using a relatively small dataset of 200 customers.
- The customer segments reflect patterns in the available dataset and may not represent every mall or business.
- K-Means clustering results depend on feature selection, scaling, and the chosen number of clusters.
- The application does not automatically update its model when new customer data is entered.

## 12. Future Improvements

- Expand the dataset with more customer records.
- Explore additional clustering algorithms.
- Improve the user interface.
- Add more detailed customer analytics.
- Deploy the application online.

## 13. Conclusion

Shop Customer Grouping demonstrates how unsupervised machine learning can be used to identify customer segments from demographic and spending information.

By combining K-Means clustering with an interactive Streamlit application, the project provides a practical way to explore customer groups and generate business recommendations.