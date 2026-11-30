
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Shop Customer Grouping",
    page_icon="🛍️",
    layout="wide"
)


# ==========================================
# 2. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = PROJECT_DIR / "models" / "kmeans_model.pkl"
SCALER_PATH = PROJECT_DIR / "models" / "scaler.pkl"
DATASET_PATH = PROJECT_DIR / "dataset" / "Mall_Customers.csv"


# ==========================================
# 3. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_models():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


try:
    model, scaler = load_models()
    df = load_dataset()

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Unable to load the project files: {error}")
    st.stop()


# ==========================================
# 5. FEATURE CONFIGURATION
# ==========================================

FEATURES = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


# ==========================================
# 6. CUSTOMER CLUSTER INFORMATION
# ==========================================

cluster_details = {
    0: {
        "name": "Low-Income, Low-Spending Customers",
        "description": (
            "Customers with relatively low annual income "
            "and low spending scores."
        ),
        "recommendation": (
            "Consider affordable promotions, discounts "
            "and budget-friendly product offers."
        )
    },

    1: {
        "name": "Moderate-Income, High-Spending Customers",
        "description": (
            "Customers with moderate annual income "
            "and relatively high spending scores."
        ),
        "recommendation": (
            "Consider loyalty rewards, personalized offers "
            "and promotions for frequently purchased products."
        )
    },

    2: {
        "name": "High-Income, High-Spending Customers",
        "description": (
            "Customers with high annual income "
            "and high spending scores."
        ),
        "recommendation": (
            "Consider premium products, exclusive offers "
            "and VIP customer loyalty programmes."
        )
    },

    3: {
        "name": "High-Income, Low-Spending Customers",
        "description": (
            "Customers with high annual income "
            "but relatively low spending scores."
        ),
        "recommendation": (
            "Consider targeted promotions, product discovery "
            "campaigns and incentives to encourage purchases."
        )
    },

    4: {
        "name": "Moderate-Income, Moderate-Spending Customers",
        "description": (
            "Customers with moderate annual income "
            "and moderate spending scores."
        ),
        "recommendation": (
            "Consider seasonal promotions and personalized "
            "product recommendations to increase engagement."
        )
    }
}


# ==========================================
# 7. APPLICATION HEADING
# ==========================================

st.title("🛍️ Shop Customer Grouping")

st.write(
    "An interactive machine learning application that "
    "groups customers based on their demographic "
    "characteristics and spending behaviour."
)

st.caption(
    "Powered by the K-Means clustering algorithm."
)

st.divider()


# ==========================================
# 8. CUSTOMER INPUT SECTION
# ==========================================

st.subheader("Customer Information")

st.write(
    "Enter the customer's details to identify "
    "their customer segment."
)

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Customer Age",
            min_value=1,
            max_value=100,
            value=25
        )

    with col2:
        annual_income = st.number_input(
            "Annual Income ($1000s)",
            min_value=1,
            max_value=200,
            value=55
        )

    with col3:
        spending_score = st.number_input(
            "Spending Score",
            min_value=1,
            max_value=100,
            value=70
        )

    predict_button = st.form_submit_button(
        "Predict Customer Group",
        type="primary",
        use_container_width=True
    )


# ==========================================
# 9. CUSTOMER GROUP PREDICTION
# ==========================================

if predict_button:

    try:

        customer_data = pd.DataFrame([{
            "Age": age,
            "Annual Income (k$)": annual_income,
            "Spending Score (1-100)": spending_score
        }], columns=FEATURES)

        # Scale customer information
        scaled_customer = scaler.transform(customer_data)

        # Predict customer cluster
        cluster = int(model.predict(scaled_customer)[0])

        # Retrieve cluster information
        details = cluster_details.get(cluster)

        if details is None:
            st.error(
                f"No description is configured for Cluster {cluster}."
            )

        else:

            st.divider()

            st.success("Customer prediction completed successfully!")

            # Customer group result
            st.subheader("Customer Group Result")

            st.metric(
                label="Assigned Customer Cluster",
                value=f"Cluster {cluster}"
            )

            st.header(details["name"])

            st.write(details["description"])

            # Customer profile
            st.divider()

            st.subheader("Customer Profile")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Customer Age",
                f"{age} years"
            )

            col2.metric(
                "Annual Income",
                f"${annual_income}k"
            )

            col3.metric(
                "Spending Score",
                f"{spending_score}/100"
            )

            # Business recommendation
            st.divider()

            st.subheader("Business Recommendation")

            st.info(details["recommendation"])

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# ==========================================
# 10. CUSTOMER SEGMENTATION SUMMARY
# ==========================================

st.divider()

st.header("Customer Segmentation Overview")

st.write(
    "Explore the five customer groups identified "
    "by the trained K-Means model."
)

try:

    # Select the original model features
    dataset_features = df[FEATURES]

    # Scale dataset using the saved scaler
    scaled_dataset = scaler.transform(dataset_features)

    # Assign customers to clusters
    df["Cluster"] = model.predict(scaled_dataset)

    # Generate cluster statistics
    cluster_summary = df.groupby("Cluster").agg(
        Customer_Count=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).round(2)

    # Add cluster names
    cluster_summary["Customer Segment"] = [
        cluster_details.get(
            int(cluster),
            {"name": "Unknown Segment"}
        )["name"]
        for cluster in cluster_summary.index
    ]

    # Reorder columns
    cluster_summary = cluster_summary[
        [
            "Customer Segment",
            "Customer_Count",
            "Average_Age",
            "Average_Income",
            "Average_Spending"
        ]
    ]

    st.dataframe(
        cluster_summary,
        use_container_width=True
    )

    st.caption(
        "Income values are expressed in thousands of dollars. "
        "Statistics are calculated from the original dataset."
    )

    st.metric(
        "Total Customers Analyzed",
        len(df)
    )

except Exception as error:
    st.error(
        f"Unable to generate customer segmentation summary: {error}"
    )


# ==========================================
# 11. APPLICATION FOOTER
# ==========================================

st.divider()

st.caption(
    "Shop Customer Grouping | Machine Learning Project | "
    "K-Means Clustering"
)
