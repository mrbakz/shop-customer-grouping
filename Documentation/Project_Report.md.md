# SHOP CUSTOMER GROUPING
## Machine Learning Project Report

---

# 1. Introduction

Customer segmentation is the process of dividing customers into groups based on shared characteristics, behaviours, or preferences.

Businesses use customer segmentation to understand their customers better, improve marketing strategies, personalize offers, and make informed business decisions.

This project applies unsupervised machine learning to group mall customers according to their age, annual income, and spending score.

The K-Means clustering algorithm was selected to identify five customer segments from the dataset.

# 2. Problem Statement

Businesses often have customers with different income levels and spending behaviours. Treating all customers the same may result in ineffective marketing strategies and missed business opportunities.

There is therefore a need for a system that can analyze customer information, identify groups with similar characteristics, and provide useful insights that can support business decisions.

This project addresses this problem by developing a customer grouping system using K-Means clustering.

# 3. Aim and Objectives

## 3.1 Aim

To develop a machine learning system that groups mall customers according to their demographic characteristics and spending behaviour.

## 3.2 Objectives

1. Examine and understand the customer dataset.
2. Perform data cleaning and exploratory data analysis.
3. Select relevant features for customer grouping.
4. Apply feature scaling.
5. Develop a K-Means clustering model.
6. Evaluate the clustering results.
7. Interpret the identified customer segments.
8. Develop an interactive Streamlit application for customer group prediction.

# 4. Dataset Description

The project uses the Mall Customer Segmentation dataset, which contains 200 customer records.

The dataset contains five columns:

| Feature | Description |
|---|---|
| CustomerID | Unique customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands of dollars |
| Spending Score (1-100) | Spending score assigned to each customer |

Three numerical features were selected for the clustering model:

- Age
- Annual Income (k$)
- Spending Score (1-100)

CustomerID was excluded because it is an identification field, while Gender was examined during exploratory data analysis but excluded from the initial clustering model.

# 5. Methodology

The project followed a machine learning workflow involving dataset understanding, data preparation, exploratory data analysis, feature selection, feature scaling, model development, model evaluation, and interpretation.

## 5.1 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the characteristics, distribution, and relationships within the customer dataset before developing the clustering model.

The following areas were examined:

### 1. Age Distribution

The analysis showed that a large proportion of the customers fell within the 30–40 age range.

### 2. Gender Distribution

The dataset contained more female customers than male customers.

### 3. Annual Income Distribution

A significant concentration of customers had annual incomes between $40,000 and $66,000.

### 4. Spending Score Distribution

Many customers had spending scores between 40 and 60, indicating moderate spending behaviour.

### 5. Relationship Between Annual Income and Spending Score

A scatter plot was used to examine the relationship between annual income and spending score. This helped identify customers with different combinations of income and spending behaviour.

### 6. Relationship Between Age and Spending Score

A scatter plot was also used to explore how customer age relates to spending score.

### 7. Correlation Analysis

Correlation analysis was used to examine the strength and direction of relationships between numerical features.

### 8. Outlier Detection

Outlier detection was considered to identify unusually high or low values that could influence the clustering process.

### EDA Conclusion

The exploratory analysis provided a better understanding of the customer dataset and helped establish the basis for selecting relevant features for the K-Means clustering model.

## 5.2 Feature Selection and Feature Scaling

### 5.2.1 Feature Selection

Feature selection involves identifying the most relevant variables to be used in developing a machine learning model.

The original dataset contained five columns:

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

For this project, three numerical features were selected:

1. Age
2. Annual Income (k$)
3. Spending Score (1-100)

**Reason for excluding CustomerID:**

CustomerID is a unique identifier assigned to each customer. It does not describe customer behaviour or characteristics and would not provide meaningful information for grouping customers.

**Reason for excluding Gender:**

Gender was examined during exploratory data analysis but excluded from the initial clustering model. The project focused on grouping customers using numerical demographic and spending characteristics.

### 5.2.2 Feature Scaling

Feature scaling is the process of transforming numerical variables into a comparable scale.

It was necessary because the selected features had different ranges and units.

For example:
- Age is measured in years.
- Annual Income is measured in thousands of dollars.
- Spending Score ranges from 1 to 100.

K-Means uses distance calculations to determine how close customers are to one another. Features with larger numerical ranges could have a greater influence on these calculations if scaling is not applied.

**StandardScaler**

The StandardScaler method from Scikit-learn was used to standardize the selected features.

It transforms the features so that they have approximately:
- Mean = 0
- Standard deviation = 1

The following Python code was used:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)
```

The fitted scaler was saved and later reused in the Streamlit application to ensure that new customer information was transformed using the same scaling parameters.

### 5.2.3 Conclusion

Feature selection ensured that only relevant numerical variables were used for clustering, while StandardScaler ensured that the selected variables contributed on a more comparable scale to the K-Means distance calculations.

## 5.3 K-Means Model Development and Cluster Selection

### 5.3.1 Introduction to K-Means

K-Means is an unsupervised machine learning algorithm used to group data points into clusters based on their similarities.

The algorithm works by:

1. Selecting the number of clusters (K).
2. Initializing cluster centroids.
3. Assigning each data point to its nearest centroid.
4. Updating the centroids based on the assigned data points.
5. Repeating the assignment and updating process until the clusters stabilize.

In this project, K-Means was used to group mall customers according to their age, annual income, and spending score.

### 5.3.2 Selecting the Number of Clusters

The Elbow Method was used to help determine a suitable number of clusters.

The method examines the Within-Cluster Sum of Squares (WCSS), also known as inertia, for different values of K.

Inertia measures the sum of squared distances between data points and their assigned cluster centroids.

As the number of clusters increases, inertia generally decreases because data points become closer to their assigned centroids.

The appropriate number of clusters can be estimated by identifying the point where the reduction in inertia begins to slow down, forming an elbow-like shape on the graph.

The project selected five clusters (K = 5) for the final model.

### 5.3.3 Training the Final Model

After selecting five clusters, the final K-Means model was trained using Scikit-learn.

The following code was used:

```python
from sklearn.cluster import KMeans

final_k = 5

final_model = KMeans(
    n_clusters=final_k,
    random_state=42,
    n_init=10
)

final_labels = final_model.fit_predict(scaled_features)

df["Cluster"] = final_labels
```

**Explanation of important parameters:**

- `n_clusters=5`: Specifies that the algorithm should create five clusters.
- `random_state=42`: Ensures reproducibility by controlling random initialization.
- `n_init=10`: Runs the algorithm with ten different centroid initializations and retains the best result.
- `fit_predict()`: Trains the model and assigns each customer to a cluster.

### 5.3.4 Saving the Trained Model

After training, the K-Means model and fitted StandardScaler were saved using Joblib.

```python
import joblib

joblib.dump(final_model, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
```

Saving these files made it possible to reuse the trained model in the Streamlit application without training it again every time the application runs.

### 5.3.5 Conclusion

The K-Means algorithm grouped the customer dataset into five clusters. The trained model and scaler were saved for integration into the interactive application.

## 5.4 Model Evaluation

Model evaluation was performed to assess the quality of the customer clusters produced by the K-Means algorithm.

Two evaluation methods were considered: the Elbow Method and the Silhouette Score.

### 5.4.1 Elbow Method (Inertia)

The Elbow Method was used to examine how the clustering inertia changed as the number of clusters increased.

Inertia measures the sum of squared distances between data points and their assigned cluster centroids.

A lower inertia indicates that data points are, on average, closer to their assigned centroids. However, inertia generally decreases as more clusters are added.

The Elbow Method helps identify a suitable number of clusters by examining where the reduction in inertia begins to slow down.

Based on the analysis, five clusters were selected for the final model.

### 5.4.2 Silhouette Score

The Silhouette Score was used to evaluate how well the customer data points fitted within their assigned clusters compared with neighbouring clusters.

The score ranges from -1 to +1:

- A score close to +1 indicates that data points are well matched to their assigned clusters.
- A score around 0 indicates that data points may lie close to the boundaries between clusters.
- A negative score suggests that some data points may have been assigned to an unsuitable cluster.

The Silhouette Score provides additional information about cluster separation and cohesion.

**Final Model Silhouette Score:** [INSERT ACTUAL SCORE FROM JUPYTER NOTEBOOK]

### 5.4.3 Evaluation Summary

The Elbow Method helped guide the selection of five clusters, while the Silhouette Score provided an additional measure of clustering quality.

Together, these methods supported the evaluation of the final K-Means model.

### 5.4.4 Conclusion

The evaluation process helped assess the suitability of the selected clustering configuration. The final model used five clusters to group customers based on their age, annual income, and spending score.

## 5.5 Cluster Analysis and Interpretation

After training the K-Means model, the five customer clusters were analyzed using their average age, annual income, and spending score.

The analysis helped identify the characteristics of each customer segment and possible business strategies for targeting them.

### 5.5.1 Cluster 0: Low-Income, Low-Spending Customers

- Average Age: 46.25 years
- Average Annual Income: $26,750
- Average Spending Score: 18.35

**Interpretation:**

This group consists of customers with relatively low annual incomes and low spending scores.

**Business Recommendation:**

Businesses could target this group with affordable products, discounts, budget-friendly offers, and promotional campaigns.

### 5.5.2 Cluster 1: Moderate-Income, High-Spending Customers

- Average Age: 25.19 years
- Average Annual Income: $41,090
- Average Spending Score: 62.24

**Interpretation:**

These customers have moderate annual incomes but relatively high spending scores.

**Business Recommendation:**

Businesses could use loyalty rewards, personalized offers, and promotions to encourage continued customer engagement.

### 5.5.3 Cluster 2: High-Income, High-Spending Customers

- Average Age: 32.88 years
- Average Annual Income: $86,100
- Average Spending Score: 81.53

**Interpretation:**

This group consists of customers with high annual incomes and high spending scores.

**Business Recommendation:**

Businesses could target these customers with premium products, exclusive offers, and VIP loyalty programmes.

### 5.5.4 Cluster 3: High-Income, Low-Spending Customers

- Average Age: 39.87 years
- Average Annual Income: $86,100
- Average Spending Score: 19.36

**Interpretation:**

These customers have high annual incomes but relatively low spending scores.

**Business Recommendation:**

Businesses could introduce targeted promotions, product discovery campaigns, and purchase incentives to encourage greater engagement.

### 5.5.5 Cluster 4: Moderate-Income, Moderate-Spending Customers

- Average Age: 55.64 years
- Average Annual Income: $54,380
- Average Spending Score: 48.85

**Interpretation:**

This group consists of customers with moderate annual incomes and moderate spending scores.

**Business Recommendation:**

Businesses could use seasonal promotions and personalized product recommendations to improve customer engagement.

### 5.5.6 Overall Cluster Analysis

The five clusters reveal different combinations of customer age, annual income, and spending behaviour.

An important observation is that customers with similar income levels may have very different spending scores.

For example, Clusters 2 and 3 have the same average annual income of approximately $86,100 but substantially different average spending scores.

This demonstrates why considering multiple customer characteristics is useful when performing customer segmentation.

The cluster descriptions represent average characteristics and should not be treated as strict rules for every individual customer.

# 6. Streamlit Application Development

## 6.1 Introduction

After developing and evaluating the K-Means clustering model, an interactive web application was created using Streamlit.

Streamlit is a Python framework that allows developers to build interactive web applications for data science and machine learning projects.

The application provides an interface where users can enter customer information and receive a predicted customer segment.

## 6.2 Application Architecture

The application consists of the following major components:

**1. User Input**

Users provide three pieces of customer information:
- Age
- Annual Income
- Spending Score

**2. Data Preparation**

The application organizes the entered information into a Pandas DataFrame using the same feature names and order used during model development.

**3. Feature Scaling**

The saved StandardScaler transforms the new customer information.

This ensures that the input data is processed using the same scaling parameters as the original training data.

**4. Customer Prediction**

The saved K-Means model receives the scaled customer information and assigns it to one of the five existing clusters.

**5. Result Display**

The application displays:
- The assigned cluster number.
- The customer segment name.
- A description of the segment.
- A business recommendation.

**6. Segmentation Overview**

The application also displays a summary of the five customer clusters, including their customer counts and average demographic and spending characteristics.

## 6.3 Technologies Used in the Application

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | Building the interactive web application |
| Pandas | Organizing and processing customer data |
| Scikit-learn | Providing the trained K-Means model and StandardScaler |
| Joblib | Loading the saved model and scaler |

## 6.4 Model Integration

The trained K-Means model and fitted StandardScaler were saved as separate files:

- `kmeans_model.pkl`
- `scaler.pkl`

Joblib was used to load these files into the Streamlit application.

The application uses the scaler's `transform()` method to prepare new customer information and the model's `predict()` method to assign a customer to an existing cluster.

This makes it possible to perform predictions without retraining the model whenever a user enters new information.

## 6.5 Application Features

The completed application provides the following features:

1. Customer information input.
2. Customer cluster prediction.
3. Customer segment descriptions.
4. Business recommendations.
5. Customer segmentation summary.
6. Error handling for missing project files.

## 6.6 Running the Application

The application is launched from the project root directory using the following command:

```bash
streamlit run app/app.py
```

After executing the command, Streamlit starts a local web server and opens the application in a web browser.

## 6.7 Conclusion

The integration of the trained K-Means model with Streamlit provides an interactive system for customer segmentation.

It allows users to enter new customer information, receive cluster assignments, and explore the characteristics of the identified customer groups.

# 7. System Testing and Results

## 7.1 Introduction

System testing was performed to verify that the developed Streamlit application functions correctly and produces the expected customer cluster assignments.

Different test cases were conducted to examine prediction functionality, input handling, repeated predictions, segmentation summaries, and error handling.

## 7.2 Customer Prediction Testing

Five customer profiles were entered into the application to test its prediction functionality.

| Test | Age | Annual Income ($1000s) | Spending Score | Predicted Cluster |
|---|---:|---:|---:|---:|
| A | 25 | 55 | 70 | 1 |
| B | 46 | 26 | 18 | 0 |
| C | 33 | 86 | 82 | 2 |
| D | 40 | 86 | 19 | 3 |
| E | 56 | 54 | 49 | 4 |

All five test cases produced the expected cluster assignments.

## 7.3 Boundary Testing

Boundary testing was performed using the minimum and maximum input values allowed by the application.

| Test | Age | Income ($1000s) | Spending Score | Result |
|---|---:|---:|---:|---|
| Minimum | 1 | 1 | 1 | Prediction generated |
| Maximum | 100 | 200 | 100 | Prediction generated |

Both tests were completed successfully without causing the application to crash.

## 7.4 Repeated Prediction Testing

The application was tested with two different customer profiles without restarting the application.

- Profile 1: Age 25, Income 55, Spending Score 70 — Cluster 1.
- Profile 2: Age 56, Income 54, Spending Score 49 — Cluster 4.

The application correctly updated the displayed prediction after the input values were changed.

## 7.5 Segmentation Overview Testing

The customer segmentation overview was examined to confirm that the application displayed all five clusters.

The summary included:
- Customer counts for each cluster.
- Average customer age.
- Average annual income.
- Average spending score.
- Total number of customers analyzed.

The application successfully displayed all five customer segments and the complete dataset count of 200 customers.

## 7.6 Error Handling Testing

A missing-file test was performed by temporarily renaming the saved K-Means model file.

When the application was restarted, it displayed a clear error message indicating that the required model file could not be found.

This demonstrated that the application's missing-file error-handling mechanism was functioning correctly.

The original model file was subsequently restored, and the application returned to normal operation.

## 7.7 Testing Summary

The application successfully passed the prediction, boundary, repeated prediction, segmentation overview, and missing-file tests.

These results indicate that the main application functions and file-loading error handling operated as expected during testing.

## 7.8 Conclusion

The testing process demonstrated that the developed Streamlit application can process customer information, assign customers to the identified clusters, display customer segment information, and handle a missing model file appropriately.

# 8. Conclusion, Recommendations and Future Improvements

## 8.1 Conclusion

This project successfully demonstrated the use of unsupervised machine learning for customer segmentation.

The K-Means clustering algorithm was applied to the Mall Customer Segmentation dataset, which contains 200 customer records. Three numerical features were selected: age, annual income, and spending score.

After feature selection and scaling, the K-Means algorithm was used to group customers into five distinct clusters.

The identified customer segments revealed different patterns in income and spending behaviour. These findings can help businesses understand their customers and develop more suitable marketing strategies.

The trained model was integrated into a Streamlit web application, allowing users to enter customer information and receive customer segment predictions.

The application also provides segment descriptions, business recommendations, and a summary of the identified customer groups.

Overall, the project achieved its aim of developing an interactive machine learning system for grouping customers based on their demographic and spending characteristics.

## 8.2 Recommendations

Based on the identified customer segments, the following recommendations are proposed:

1. Businesses should use customer segmentation to develop targeted marketing strategies.
2. Customers with high income and high spending scores can be targeted with premium products and exclusive offers.
3. Customers with high income but low spending scores can be encouraged to purchase through personalized promotions.
4. Businesses should consider loyalty programmes to retain customers with high spending behaviour.
5. Customer data should be regularly analyzed to identify changing purchasing patterns.

## 8.3 Project Limitations

The project has the following limitations:

1. The dataset contains only 200 customer records, which may not represent the behaviour of all mall customers.
2. Only three numerical features were used for the initial clustering model.
3. K-Means requires the number of clusters to be selected before training.
4. The identified customer segments depend on the characteristics of the dataset.
5. The application uses a previously trained model and does not automatically retrain when new customer information is entered.

## 8.4 Future Improvements

The project can be improved in the following ways:

1. Use a larger and more diverse customer dataset.
2. Explore additional customer characteristics to improve segmentation.
3. Compare K-Means with other clustering algorithms such as DBSCAN and Hierarchical Clustering.
4. Improve the application interface and user experience.
5. Deploy the Streamlit application online so that it can be accessed by users remotely.
6. Introduce a mechanism for updating and retraining the model when new customer data becomes available.

## 8.5 Final Remark

Shop Customer Grouping demonstrates how machine learning can transform customer data into useful business insights. By combining data analysis, clustering techniques, and an interactive application, the project provides a foundation for data-driven customer segmentation and marketing decisions.