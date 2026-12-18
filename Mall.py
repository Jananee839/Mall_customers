
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import silhouette_score

# ---------------------------------
# 1. Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Mall Customer Segmentation")

st.write(
    "Segment customers using K-Means Clustering "
    "based on annual income and spending score."
)

# ---------------------------------
# 2. Load Saved Models and Dataset
# ---------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("kmeans_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


@st.cache_data
def load_dataset():
    return pd.read_csv("Mall_Customers.csv")


try:
    model, scaler = load_models()
    df = load_dataset()

except FileNotFoundError as e:
    st.error(f"File not found: {e}")
    st.stop()


# ---------------------------------
# 3. Select Features
# ---------------------------------

features = [
    'Annual Income (k$)',
    'Spending Score (1-100)'
]

X = df[features]

# Scale existing customer data
X_scaled = scaler.transform(X)

# Get existing cluster labels
df['cluster'] = model.predict(X_scaled)


# ---------------------------------
# 4. User Input
# ---------------------------------

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:

    income = st.number_input(
        "Annual Income (k$)",
        min_value=0.0,
        max_value=500.0,
        value=float(X[features[0]].median()),
        step=1.0
    )

with col2:

    spending = st.slider(
        "Spending Score",
        min_value=1,
        max_value=100,
        value=50
    )


# ---------------------------------
# 5. Predict Customer Cluster
# ---------------------------------

st.divider()

if st.button("Predict Customer Segment", use_container_width=True):

    # Create input DataFrame
    new_customer = pd.DataFrame({
        'Annual Income (k$)': [income],
        'Spending Score (1-100)': [spending]
    })

    # Scale input using saved scaler
    customer_scaled = scaler.transform(new_customer)

    # Predict cluster
    prediction = model.predict(customer_scaled)

    cluster = prediction[0]

    st.success("Customer Segmentation Completed!")

    st.metric(
        label="Predicted Customer Cluster",
        value=f"Cluster {cluster}"
    )

    st.info(
        "The customer has been assigned to "
        f"Cluster {cluster}."
    )


# ---------------------------------
# 6. Customer Segmentation Graph
# ---------------------------------

st.divider()

st.subheader("Customer Segmentation Visualization")

fig, ax = plt.subplots(figsize=(10, 5))

scatter = ax.scatter(
    df['Annual Income (k$)'],
    df['Spending Score (1-100)'],
    c=df['cluster'],
    cmap='viridis',
    s=60
)

ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.set_title("K-Means Customer Segmentation")

ax.legend(
    *scatter.legend_elements(),
    title="Clusters"
)

ax.grid(alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# ---------------------------------
# 7. Model Evaluation
# ---------------------------------

st.divider()

st.subheader("Model Evaluation")

score = silhouette_score(
    X_scaled,
    df['cluster']
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Silhouette Score",
        f"{score:.4f}"
    )

with col2:
    st.metric(
        "Number of Clusters",
        model.n_clusters
    )


# ---------------------------------
# 8. Cluster Distribution
# ---------------------------------

st.subheader("Customer Distribution")

cluster_counts = (
    df['cluster']
    .value_counts()
    .sort_index()
)

st.bar_chart(cluster_counts)

# ---------------------------------
# 9. Dataset Preview
# ---------------------------------

with st.expander("View Customer Dataset"):

    st.dataframe(df, use_container_width=True)


# ---------------------------------
# 10. Footer
# ---------------------------------

st.divider()

st.caption(
    "Built using Python, Streamlit, Pandas, "
    "Scikit-learn, Joblib and Matplotlib."
)
