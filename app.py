import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import LabelEncoder
from groq import Groq
import io

st.set_page_config(
    page_title="AI Data Analyzer",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    .stApp { 
        background: linear-gradient(135deg, #0f1117 0%, #1a1a2e 50%, #16213e 100%);
        font-family: 'Inter', sans-serif;
    }
    h1 { 
        background: linear-gradient(90deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        font-size: 2.5em !important;
        font-weight: 700 !important;
    }
    h2 { color: #00d4ff !important; }
    h3 { color: #7b2ff7 !important; }
    p { color: #888; }
    .metric-box {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid rgba(0, 212, 255, 0.2);
        text-align: center;
        margin: 5px 0;
    }
    .stButton button {
        border-radius: 12px !important;
        font-weight: 600 !important;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>📊 AI Data Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:16px'>Upload any CSV dataset — AI analyzes, visualizes and builds ML models automatically</p>", unsafe_allow_html=True)
st.divider()

api_key = st.secrets["GROQ_API_KEY"]
client = Groq(api_key=api_key)

uploaded_file = st.file_uploader("📂 Upload your CSV dataset:", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    st.success(f"✅ Dataset loaded! {df.shape[0]} rows and {df.shape[1]} columns")
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Overview", "📊 Visualizations", "🤖 ML Model", "💬 Ask AI"])

    with tab1:
        st.markdown("## 📋 Data Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""<div class="metric-box">
                <p style="color:#00d4ff; font-size:24px; font-weight:700; margin:0">{df.shape[0]}</p>
                <p style="margin:0">Rows</p></div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="metric-box">
                <p style="color:#00d4ff; font-size:24px; font-weight:700; margin:0">{df.shape[1]}</p>
                <p style="margin:0">Columns</p></div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""<div class="metric-box">
                <p style="color:#00d4ff; font-size:24px; font-weight:700; margin:0">{df.isnull().sum().sum()}</p>
                <p style="margin:0">Missing Values</p></div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""<div class="metric-box">
                <p style="color:#00d4ff; font-size:24px; font-weight:700; margin:0">{df.duplicated().sum()}</p>
                <p style="margin:0">Duplicates</p></div>""", unsafe_allow_html=True)

        st.markdown("### 👀 First 10 rows")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("### 📈 Statistics")
        st.dataframe(df.describe(), use_container_width=True)

        st.markdown("### 🔍 Missing Values")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            st.dataframe(missing.reset_index().rename(columns={"index": "Column", 0: "Missing Count"}))
        else:
            st.success("No missing values found!")

        st.markdown("### 📊 Data Types")
        st.dataframe(df.dtypes.reset_index().rename(columns={"index": "Column", 0: "Type"}))

    with tab2:
        st.markdown("## 📊 Visualizations")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

        if numeric_cols:
            st.markdown("### 📈 Distribution of Numeric Columns")
            selected_col = st.selectbox("Select column:", numeric_cols)

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            fig.patch.set_facecolor('#1e1e2e')

            axes[0].set_facecolor('#1e1e2e')
            axes[0].hist(df[selected_col].dropna(), bins=30, color='#00d4ff', alpha=0.8)
            axes[0].set_title(f"Distribution of {selected_col}", color='white')
            axes[0].tick_params(colors='white')

            axes[1].set_facecolor('#1e1e2e')
            axes[1].boxplot(df[selected_col].dropna(), patch_artist=True,
                          boxprops=dict(facecolor='#7b2ff7', color='white'),
                          whiskerprops=dict(color='white'),
                          capprops=dict(color='white'),
                          medianprops=dict(color='#00d4ff'))
            axes[1].set_title(f"Box Plot of {selected_col}", color='white')
            axes[1].tick_params(colors='white')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        if len(numeric_cols) >= 2:
            st.markdown("### 🔵 Scatter Plot")
            col1, col2 = st.columns(2)
            with col1:
                x_col = st.selectbox("X axis:", numeric_cols, key="x")
            with col2:
                y_col = st.selectbox("Y axis:", numeric_cols, key="y", index=1)

            fig, ax = plt.subplots(figsize=(10, 5))
            fig.patch.set_facecolor('#1e1e2e')
            ax.set_facecolor('#1e1e2e')
            ax.scatter(df[x_col], df[y_col], color='#00d4ff', alpha=0.6)
            ax.set_xlabel(x_col, color='white')
            ax.set_ylabel(y_col, color='white')
            ax.set_title(f"{x_col} vs {y_col}", color='white')
            ax.tick_params(colors='white')
            st.pyplot(fig)
            plt.close()

        if categorical_cols:
            st.markdown("### 📊 Categorical Column Analysis")
            cat_col = st.selectbox("Select categorical column:", categorical_cols)

            fig, ax = plt.subplots(figsize=(10, 4))
            fig.patch.set_facecolor('#1e1e2e')
            ax.set_facecolor('#1e1e2e')
            value_counts = df[cat_col].value_counts().head(10)
            ax.bar(value_counts.index, value_counts.values, color='#7b2ff7', alpha=0.8)
            ax.set_title(f"Top values in {cat_col}", color='white')
            ax.tick_params(colors='white')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()

    with tab3:
        st.markdown("## 🤖 ML Model Builder")
        st.markdown("Select your target column and features to train a model automatically!")

        target_col = st.selectbox("🎯 Target column (what you want to predict):", df.columns.tolist())
        
        feature_cols = st.multiselect(
            "📊 Feature columns (inputs):",
            [col for col in df.columns if col != target_col],
            default=[col for col in df.columns if col != target_col][:3]
        )

        if feature_cols and st.button("🚀 Train ML Model", use_container_width=True):
            try:
                ml_df = df[feature_cols + [target_col]].dropna()

                le = LabelEncoder()
                for col in ml_df.select_dtypes(include=["object"]).columns:
                    ml_df[col] = le.fit_transform(ml_df[col].astype(str))

                X = ml_df[feature_cols]
                y = ml_df[target_col]

                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                is_classification = y.nunique() <= 10

                if is_classification:
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)
                    accuracy = accuracy_score(y_test, predictions)

                    st.markdown(f"""
                    <div class="metric-box">
                        <p style="color:#00d4ff; font-size:14px; font-weight:600; margin:0">MODEL ACCURACY</p>
                        <p style="color:#ffffff; font-size:48px; font-weight:700; margin:8px 0">{accuracy*100:.1f}%</p>
                        <p style="color:#888; font-size:13px; margin:0">Random Forest Classifier</p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("### 🎯 Feature Importance")
                    importance_df = pd.DataFrame({
                        "Feature": feature_cols,
                        "Importance": model.feature_importances_
                    }).sort_values("Importance", ascending=False)

                    fig, ax = plt.subplots(figsize=(10, 4))
                    fig.patch.set_facecolor('#1e1e2e')
                    ax.set_facecolor('#1e1e2e')
                    ax.barh(importance_df["Feature"], importance_df["Importance"], color='#00d4ff')
                    ax.set_title("Feature Importance", color='white')
                    ax.tick_params(colors='white')
                    st.pyplot(fig)
                    plt.close()

                else:
                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)
                    mse = mean_squared_error(y_test, predictions)
                    rmse = np.sqrt(mse)

                    st.markdown(f"""
                    <div class="metric-box">
                        <p style="color:#00d4ff; font-size:14px; font-weight:600; margin:0">RMSE (lower is better)</p>
                        <p style="color:#ffffff; font-size:48px; font-weight:700; margin:8px 0">{rmse:.2f}</p>
                        <p style="color:#888; font-size:13px; margin:0">Linear Regression</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.success("✅ Model trained successfully!")

            except Exception as e:
                st.error(f"Error: {str(e)}")

    with tab4:
        st.markdown("## 💬 Ask AI About Your Data")
        st.markdown("Ask anything about your dataset and AI will answer!")

        data_summary = f"""
        Dataset has {df.shape[0]} rows and {df.shape[1]} columns.
        Columns: {df.columns.tolist()}
        Data types: {df.dtypes.to_dict()}
        Missing values: {df.isnull().sum().to_dict()}
        Basic stats: {df.describe().to_string()}
        """

        if "data_messages" not in st.session_state:
            st.session_state.data_messages = []

        for msg in st.session_state.data_messages:
            st.chat_message(msg["role"]).write(msg["content"])

        question = st.chat_input("Ask about your data...")
        if question:
            st.session_state.data_messages.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            with st.spinner("Analyzing..."):
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": f"You are a data science expert. Answer questions about this dataset:\n{data_summary}"},
                        {"role": "user", "content": question}
                    ]
                )
                answer = response.choices[0].message.content

            st.session_state.data_messages.append({"role": "assistant", "content": answer})
            st.chat_message("assistant").write(answer)

else:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1e1e2e, #2a2a3e); border-radius: 20px; padding: 40px; text-align: center; border: 1px solid rgba(0,212,255,0.2);">
        <p style="font-size: 48px; margin:0">📊</p>
        <p style="color:#00d4ff; font-size:20px; font-weight:600; margin:10px 0">Upload a CSV file to get started!</p>
        <p style="color:#888; font-size:14px">Supports any CSV dataset — sales data, student marks, medical data, anything!</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<p style='text-align:center; margin-top:20px'>Built by Rohit • Powered by Groq + Scikit-learn</p>", unsafe_allow_html=True)
