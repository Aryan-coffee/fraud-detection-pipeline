import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import create_engine
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    page_icon="🚨",
    layout="wide"
)

# Database connection
@st.cache_resource
def get_engine():
    return create_engine(
        'postgresql://postgres:Aryan%402003@localhost:5432/frauddb'
    )

@st.cache_data(ttl=30)
def load_data():
    engine = get_engine()
    df = pd.read_sql("SELECT * FROM transactions", engine)
    return df

# Header
st.title("🚨 Real-Time Fraud Detection Dashboard")
st.markdown("---")

# Load data
try:
    df = load_data()

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="📊 Total Transactions",
            value=f"{len(df):,}"
        )

    with col2:
        fraud_rate = df['is_fraud'].mean() * 100
        st.metric(
            label="⚠️ Fraud Rate",
            value=f"{fraud_rate:.2f}%"
        )

    with col3:
        fraud_amount = df[df['is_fraud']==True]['amount'].sum()
        st.metric(
            label="💰 Fraud Amount",
            value=f"${fraud_amount:,.2f}"
        )

    with col4:
        high_risk = len(df[df['fraud_flag']=='HIGH'])
        st.metric(
            label="🔴 High Risk",
            value=f"{high_risk:,}"
        )

    st.markdown("---")

    # Row 2 - Charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📈 Fraud Flag Distribution")
        flag_counts = df['fraud_flag'].value_counts().reset_index()
        flag_counts.columns = ['Flag', 'Count']
        colors = {'HIGH': '#E24B4A', 'MEDIUM': '#F5A623', 'LOW': '#378ADD'}
        fig = px.pie(
            flag_counts,
            values='Count',
            names='Flag',
            color='Flag',
            color_discrete_map=colors,
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("💵 Amount by Fraud Flag")
        amt_by_flag = df.groupby('fraud_flag')['amount'].sum().reset_index()
        fig2 = px.bar(
            amt_by_flag,
            x='fraud_flag',
            y='amount',
            color='fraud_flag',
            color_discrete_map=colors,
            labels={'amount': 'Total Amount ($)', 'fraud_flag': 'Risk Level'}
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")

    # Row 3 - Charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🕐 Fraud by Hour of Day")
        hourly = df.groupby('hour_of_day')['is_fraud'].mean().reset_index()
        hourly['fraud_rate'] = hourly['is_fraud'] * 100
        fig3 = px.line(
            hourly,
            x='hour_of_day',
            y='fraud_rate',
            labels={'hour_of_day': 'Hour', 'fraud_rate': 'Fraud Rate (%)'},
            line_shape='spline'
        )
        fig3.update_traces(line_color='#E24B4A')
        st.plotly_chart(fig3, use_container_width=True)

    with col2:
        st.subheader("📊 Fraud Probability Distribution")
        fig4 = px.histogram(
            df,
            x='fraud_prob',
            color='fraud_flag',
            color_discrete_map=colors,
            nbins=50,
            labels={'fraud_prob': 'Fraud Probability', 'count': 'Count'}
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")

    # High Risk Alerts Table
    st.subheader("🚨 High Risk Alerts")
    high_risk_df = df[df['fraud_flag']=='HIGH'][[
        'transaction_id', 'amount', 'fraud_prob',
        'card1', 'p_emaildomain', 'processed_at'
    ]].sort_values('fraud_prob', ascending=False)

    st.dataframe(
        high_risk_df.style.background_gradient(
            subset=['fraud_prob'],
            cmap='Reds'
        ),
        use_container_width=True,
        height=400
    )

    st.markdown("---")

    # Filters
    st.subheader("🔍 Filter Transactions")
    col1, col2 = st.columns(2)

    with col1:
        flag_filter = st.selectbox(
            "Risk Level:",
            ['ALL', 'HIGH', 'MEDIUM', 'LOW']
        )

    with col2:
        min_prob = st.slider(
            "Minimum Fraud Probability:",
            0.0, 1.0, 0.0, 0.01
        )

    filtered_df = df.copy()
    if flag_filter != 'ALL':
        filtered_df = filtered_df[filtered_df['fraud_flag'] == flag_filter]
    filtered_df = filtered_df[filtered_df['fraud_prob'] >= min_prob]

    st.write(f"Showing {len(filtered_df):,} transactions")
    st.dataframe(filtered_df[[
        'transaction_id', 'amount', 'fraud_prob',
        'fraud_flag', 'is_fraud', 'processed_at'
    ]], use_container_width=True, height=300)

except Exception as e:
    st.error(f"Database connection error: {e}")
    st.info("Please make sure PostgreSQL is running!")