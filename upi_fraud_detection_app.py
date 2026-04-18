import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import mlflow
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# Title and description
st.title("🔍 UPI Fraud Detection System")
st.markdown("""
This system detects suspicious UPI accounts by analyzing patterns of money flow across multiple transactions 
using graph-based analysis and machine learning.
""")

# Feature columns definition (from BBv4 notebook)
FEATURE_COLS = [
    "in_degree", "out_degree", "in_out_ratio", "relay_score",
    "total_received", "total_sent", "retention_ratio",
    "avg_txn_amount", "amount_variance", "avg_forward_time_sec",
    "txn_velocity_per_hr", "night_txn_ratio",
    "unique_senders", "unique_receivers",
]

# Feature labels for explanation
FEATURE_LABELS = {
    "in_degree": "High number of incoming transactions",
    "out_degree": "High number of outgoing transactions",
    "relay_score": "Classic relay pattern (high in × out)",
    "retention_ratio": "Low amount retained (passing funds through)",
    "avg_forward_time_sec": "Fast fund forwarding (quick relay)",
    "txn_velocity_per_hr": "Burst of transactions in short time",
    "night_txn_ratio": "High proportion of night transactions (00:00-06:00)",
    "unique_senders": "Many different senders",
    "unique_receivers": "Many different receivers",
    "total_received": "High total amount received",
    "total_sent": "High total amount sent",
    "in_out_ratio": "Imbalanced transaction direction",
    "avg_txn_amount": "Unusual average transaction amount",
    "amount_variance": "Unusual amount consistency",
}


def bronze_layer_preprocessing(df_raw):
    """
    Bronze layer: Rename columns and parse timestamps (from BBv4 notebook)
    """
    # Column renaming mapping
    df = df_raw.copy()
    df = df.rename(columns={
        "Transaction ID": "txn_id",
        "Date": "date",
        "Time": "time",
        "Issue Type": "issue_type",
        "Description": "description",
        "Amount": "amount",
        "Sender UPI ID": "sender",
        "Receiver UPI ID": "receiver",
        "Bank (Sender)": "bank_sender",
        "Bank (Receiver)": "bank_receiver",
        "Resolution": "resolution"
    })
    
    # Parse timestamp
    df["txn_ts"] = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S", errors='coerce')
    
    # Sort by timestamp
    df = df.sort_values("txn_ts").reset_index(drop=True)
    
    return df


def compute_node_features(G, pdf):
    """
    Compute 16 graph-based features for each UPI ID node (from BBv4 notebook)
    
    Returns a DataFrame with one row per UPI ID and the following features:
    
    DEGREE FEATURES
    ---------------
    in_degree        : Number of unique incoming transactions
    out_degree       : Number of unique outgoing transactions
    in_out_ratio     : in_degree / (out_degree + 1)
    relay_score      : in_degree × out_degree
    
    AMOUNT FEATURES
    ---------------
    total_received   : Sum of all amounts received
    total_sent       : Sum of all amounts sent
    amount_retained  : total_received − total_sent
    retention_ratio  : amount_retained / (total_received + 1)
    avg_txn_amount   : Mean amount across all transactions
    amount_variance  : Variance in transaction amounts
    
    TIME / VELOCITY FEATURES
    ------------------------
    avg_forward_time_sec : Average seconds between receiving and forwarding funds
    txn_velocity_per_hr  : Total transactions / time window (hours)
    night_txn_ratio      : Fraction of transactions between 00:00–06:00
    unique_senders       : Number of distinct senders
    unique_receivers     : Number of distinct receivers
    """
    
    rows = []
    nodes = list(G.nodes())
    
    for node in nodes:
        # Incoming and outgoing edges
        in_edges = [data for _, _, data in G.in_edges(node, data=True)]
        out_edges = [data for _, _, data in G.out_edges(node, data=True)]
        
        in_deg = len(in_edges)
        out_deg = len(out_edges)
        
        # Amount features
        total_received = sum(e["amount"] for e in in_edges) if in_edges else 0.0
        total_sent = sum(e["amount"] for e in out_edges) if out_edges else 0.0
        amount_retained = total_received - total_sent
        retention_ratio = amount_retained / (total_received + 1e-9)
        
        all_amounts = [e["amount"] for e in in_edges + out_edges]
        avg_txn_amount = np.mean(all_amounts) if all_amounts else 0.0
        amount_variance = np.var(all_amounts) if all_amounts else 0.0
        
        # Sender/receiver diversity
        unique_senders = len(set(u for u, _ in G.in_edges(node)))
        unique_receivers = len(set(v for _, v in G.out_edges(node)))
        
        # Time/velocity features
        in_times = sorted([e["txn_ts"] for e in in_edges if pd.notnull(e["txn_ts"])])
        out_times = sorted([e["txn_ts"] for e in out_edges if pd.notnull(e["txn_ts"])])
        
        # Average forward time
        forward_gaps = []
        for out_t in out_times:
            prior_in = [t for t in in_times if t <= out_t]
            if prior_in:
                gap_sec = (out_t - max(prior_in)).total_seconds()
                forward_gaps.append(gap_sec)
        
        avg_forward_time_sec = np.mean(forward_gaps) if forward_gaps else np.nan
        
        # Velocity: transactions per hour
        all_times = sorted(in_times + out_times)
        if len(all_times) >= 2:
            window_hrs = (all_times[-1] - all_times[0]).total_seconds() / 3600
            txn_velocity_per_hr = len(all_times) / (window_hrs + 1e-9)
        else:
            txn_velocity_per_hr = 0.0
        
        # Night transactions (00:00 – 06:00)
        all_edges = in_edges + out_edges
        night_txns = sum(
            1 for e in all_edges
            if pd.notnull(e["txn_ts"]) and e["txn_ts"].hour < 6
        )
        night_txn_ratio = night_txns / (len(all_edges) + 1e-9)
        
        rows.append({
            "entity_id": node,
            "in_degree": in_deg,
            "out_degree": out_deg,
            "in_out_ratio": in_deg / (out_deg + 1e-9),
            "relay_score": in_deg * out_deg,
            "total_received": total_received,
            "total_sent": total_sent,
            "amount_retained": amount_retained,
            "retention_ratio": retention_ratio,
            "avg_txn_amount": avg_txn_amount,
            "amount_variance": amount_variance,
            "avg_forward_time_sec": avg_forward_time_sec,
            "txn_velocity_per_hr": txn_velocity_per_hr,
            "night_txn_ratio": night_txn_ratio,
            "unique_senders": unique_senders,
            "unique_receivers": unique_receivers,
        })
    
    return pd.DataFrame(rows)


def silver_layer_preprocessing(df_bronze):
    """
    Silver layer: Build graph and compute node features (from BBv4 notebook)
    """
    # Build directed weighted graph
    G = nx.MultiDiGraph()
    
    for _, row in df_bronze.iterrows():
        G.add_edge(
            row["sender"],
            row["receiver"],
            txn_id=row["txn_id"],
            amount=row["amount"],
            txn_ts=row["txn_ts"],
            issue_type=row["issue_type"],
        )
    
    # Compute node features
    features_df = compute_node_features(G, df_bronze)
    
    return features_df, G


def assign_tier(score):
    """Assign risk tier based on score thresholds"""
    if score >= 75:
        return "High"
    elif score >= 45:
        return "Medium"
    else:
        return "Low"


def get_top_contributing_features(features_row, feature_cols, z_scores_row, top_n=3):
    """
    Get top contributing features based on Z-scores
    """
    # Get absolute Z-scores
    abs_z_scores = {col: abs(z_scores_row[col]) for col in feature_cols if col in z_scores_row.index}
    
    # Sort by absolute Z-score
    sorted_features = sorted(abs_z_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Get top N features
    top_features = []
    for feat, z_score in sorted_features[:top_n]:
        if feat in FEATURE_LABELS:
            label = FEATURE_LABELS[feat]
            value = features_row[feat]
            top_features.append(f"{label} (Z={z_score:.2f}, val={value:.2f})")
        else:
            value = features_row[feat]
            top_features.append(f"{feat} (Z={z_score:.2f}, val={value:.2f})")
    
    return " | ".join(top_features)


@st.cache_resource
def load_model():
    """Load the upi_v1 model from Unity Catalog"""
    try:
        model_uri = "models:/workspace.default.upi_v1/latest"
        model = mlflow.sklearn.load_model(model_uri)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.info("Make sure the model 'upi_v1' is registered in workspace.default catalog")
        return None


# File upload section
st.header("📤 Upload CSV File")
st.markdown("""
Upload a CSV file with UPI transaction data. Required columns:
- Transaction ID, Date, Time, Issue Type, Description, Amount
- Sender UPI ID, Receiver UPI ID, Bank (Sender), Bank (Receiver), Resolution
""")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    try:
        # Read CSV
        with st.spinner("Reading CSV file..."):
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded {len(df_raw)} transactions")
        
        # Show raw data preview
        with st.expander("View Raw Data"):
            st.dataframe(df_raw.head(10))
        
        # Bronze layer preprocessing
        with st.spinner("Applying Bronze layer preprocessing (column renaming, timestamp parsing)..."):
            df_bronze = bronze_layer_preprocessing(df_raw)
            st.success(f"✅ Bronze layer complete: {len(df_bronze)} rows")
        
        # Silver layer preprocessing
        with st.spinner("Applying Silver layer preprocessing (graph construction, feature computation)..."):
            features_df, G = silver_layer_preprocessing(df_bronze)
            st.success(f"✅ Silver layer complete: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            st.info(f"Computed 16 features for {len(features_df)} UPI IDs")
        
        # Show feature preview
        with st.expander("View Computed Features"):
            st.dataframe(features_df.head(10))
        
        # Load model
        with st.spinner("Loading upi_v1 model from workspace.default.models..."):
            model = load_model()
        
        if model is not None:
            st.success("✅ Model loaded successfully")
            
            # Prepare features for prediction
            with st.spinner("Preparing features and making predictions..."):
                # Extract feature matrix
                X_raw = features_df[FEATURE_COLS].values
                
                # Impute missing values (median strategy)
                imputer = SimpleImputer(strategy="median")
                X = imputer.fit_transform(X_raw)
                
                # Scale features
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                
                # Make predictions
                raw_scores = model.decision_function(X_scaled)
                
                # Convert to risk scores (0-100)
                min_s, max_s = raw_scores.min(), raw_scores.max()
                risk_score_100 = 100 * (1 - (raw_scores - min_s) / (max_s - min_s + 1e-9))
                risk_score_100 = np.clip(risk_score_100, 0, 100)
                
                features_df["risk_score"] = np.round(risk_score_100, 2)
                features_df["risk_tier"] = features_df["risk_score"].apply(assign_tier)
                
                # Compute Z-scores for feature importance
                z_scores_df = pd.DataFrame(
                    X_scaled,
                    columns=FEATURE_COLS,
                    index=features_df.index
                )
                
                # Get top contributing features for each account
                features_df["top_contributing_features"] = features_df.apply(
                    lambda row: get_top_contributing_features(
                        row, FEATURE_COLS, z_scores_df.loc[row.name]
                    ),
                    axis=1
                )
            
            st.success("✅ Predictions complete!")
            
            # Display summary statistics
            st.header("📊 Risk Summary")
            col1, col2, col3, col4 = st.columns(4)
            
            high_count = (features_df["risk_tier"] == "High").sum()
            medium_count = (features_df["risk_tier"] == "Medium").sum()
            low_count = (features_df["risk_tier"] == "Low").sum()
            avg_risk = features_df["risk_score"].mean()
            
            col1.metric("High Risk Accounts", high_count, delta_color="inverse")
            col2.metric("Medium Risk Accounts", medium_count)
            col3.metric("Low Risk Accounts", low_count, delta_color="normal")
            col4.metric("Average Risk Score", f"{avg_risk:.2f}")
            
            # Display results
            st.header("🎯 Detection Results")
            
            # Prepare display dataframe
            display_cols = [
                "entity_id", "risk_score", "risk_tier", "top_contributing_features",
                "in_degree", "out_degree", "relay_score", "retention_ratio",
                "avg_forward_time_sec", "txn_velocity_per_hr", "night_txn_ratio"
            ]
            
            results_df = features_df[display_cols].copy()
            results_df = results_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
            
            # Add filter for risk tier
            tier_filter = st.multiselect(
                "Filter by Risk Tier:",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"]
            )
            
            filtered_df = results_df[results_df["risk_tier"].isin(tier_filter)]
            
            # Style the dataframe with conditional formatting
            def highlight_risk(row):
                if row["risk_tier"] == "High":
                    return ['background-color: #ffcccc'] * len(row)
                elif row["risk_tier"] == "Medium":
                    return ['background-color: #fff4cc'] * len(row)
                else:
                    return [''] * len(row)
            
            styled_df = filtered_df.style.apply(highlight_risk, axis=1)
            
            st.dataframe(
                styled_df,
                use_container_width=True,
                height=600
            )
            
            # Download results
            st.header("💾 Download Results")
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"upi_fraud_detection_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
            
            # Show high-risk accounts details
            st.header("⚠️ High-Risk Accounts Details")
            high_risk_df = results_df[results_df["risk_tier"] == "High"]
            
            if len(high_risk_df) > 0:
                st.dataframe(
                    high_risk_df,
                    use_container_width=True
                )
                
                # Show detailed analysis for top account
                st.subheader("🔍 Top Risk Account Analysis")
                top_account = high_risk_df.iloc[0]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Entity ID", top_account["entity_id"])
                    st.metric("Risk Score", f"{top_account['risk_score']:.2f}")
                    st.metric("In Degree", int(top_account["in_degree"]))
                    st.metric("Out Degree", int(top_account["out_degree"]))
                
                with col2:
                    st.metric("Risk Tier", top_account["risk_tier"])
                    st.metric("Relay Score", f"{top_account['relay_score']:.2f}")
                    st.metric("Retention Ratio", f"{top_account['retention_ratio']:.4f}")
                    st.metric("Night Txn Ratio", f"{top_account['night_txn_ratio']:.4f}")
                
                st.info("**Top Contributing Features:**")
                st.write(top_account["top_contributing_features"])
            else:
                st.info("No high-risk accounts detected in the uploaded data.")
        
    except Exception as e:
        st.error(f"Error processing file: {str(e)}")
        st.exception(e)

else:
    st.info("👆 Please upload a CSV file to begin analysis")

# Footer
st.markdown("---")
st.markdown("""
**About this system:**
- Uses graph-based analysis to detect mule account patterns
- Analyzes 16 features including degree, amount, time, and velocity metrics
- Model: IsolationForest trained on UPI transaction patterns
- Risk Tiers: High (≥75), Medium (≥45), Low (<45)
""")
