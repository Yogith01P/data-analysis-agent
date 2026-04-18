import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional
from datetime import datetime
import io
import json
import os
from dotenv import load_dotenv
import base64
import time
from PIL import Image
import requests
from io import BytesIO

# LangChain imports
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

# For RAG
from sentence_transformers import SentenceTransformer
import faiss
import pickle

load_dotenv()

# ==================== CUSTOM MODERN CSS ====================
def load_custom_css():
    st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        /* Global Styles */
        * {
            font-family: 'Inter', sans-serif;
        }
        
        /* Main container styling */
        .stApp {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        
        /* Main content area */
        .main > div {
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            padding: 1rem 2rem;
            margin: 0;
            backdrop-filter: blur(10px);
        }
        
        /* Remove default Streamlit side padding */
        .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-top: 1rem !important;
            max-width: 100% !important;
        }
        
        /* Custom header */
        .modern-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 20px;
            margin-bottom: 2rem;
            text-align: center;
            color: white;
            box-shadow: 0 10px 40px rgba(0,0,0,0.1);
            animation: fadeInDown 0.8s ease-out;
        }
        
        .modern-header h1 {
            font-size: 3rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(135deg, #fff 0%, #e0e0e0 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .modern-header p {
            font-size: 1.2rem;
            margin-top: 0.5rem;
            opacity: 0.95;
        }
        
        /* Card styles */
        .modern-card {
            background: white;
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 4px 6px rgba(0,0,0,0.07);
            transition: all 0.3s ease;
            border: 1px solid rgba(102, 126, 234, 0.1);
        }
        
        .modern-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        }
        
        /* Stat cards */
        .stat-card-modern {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 15px;
            padding: 1.5rem;
            color: white;
            text-align: center;
            transition: transform 0.3s ease;
        }
        
        .stat-card-modern:hover {
            transform: scale(1.05);
        }
        
        .stat-number {
            font-size: 2.5rem;
            font-weight: 800;
            margin: 0.5rem 0;
        }
        
        .stat-label {
            font-size: 1rem;
            opacity: 0.95;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        /* Button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.5rem;
            font-weight: 600;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
        }
        
        /* Chat message styling */
        .chat-message-user {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1rem;
            border-radius: 15px;
            margin: 0.5rem 0;
            animation: slideInRight 0.5s ease-out;
        }
        
        .chat-message-assistant {
            background: #f0f0f0;
            color: #333;
            padding: 1rem;
            border-radius: 15px;
            margin: 0.5rem 0;
            animation: slideInLeft 0.5s ease-out;
        }
        
        /* Sidebar styling */
        .css-1d391kg {
            background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
        }
        
        .sidebar .sidebar-content {
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
        }
        
        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 2rem;
            background-color: transparent;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: transparent;
            border-radius: 10px;
            padding: 0.5rem 1rem;
            font-weight: 600;
            color: #000000;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        /* Animations */
        @keyframes fadeInDown {
            from {
                opacity: 0;
                transform: translateY(-20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes slideInRight {
            from {
                opacity: 0;
                transform: translateX(20px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        @keyframes slideInLeft {
            from {
                opacity: 0;
                transform: translateX(-20px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        @keyframes pulse {
            0%, 100% {
                transform: scale(1);
            }
            50% {
                transform: scale(1.05);
            }
        }
        
        /* Loading animation */
        .loading-spinner {
            text-align: center;
            padding: 2rem;
        }
        
        .loading-spinner div {
            width: 50px;
            height: 50px;
            margin: 0 auto;
            border: 5px solid #f3f3f3;
            border-top: 5px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        /* Metric cards */
        .metric-card {
            background: white;
            border-radius: 15px;
            padding: 1rem;
            text-align: center;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
            border-left: 4px solid #667eea;
        }
        
        /* Custom scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f1f1;
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
        }
        
        /* File uploader styling */
        .uploadedFile {
            border: 2px dashed #667eea;
            border-radius: 15px;
            padding: 2rem;
            text-align: center;
            background: rgba(102, 126, 234, 0.05);
        }
        
        /* Progress bar */
        .stProgress > div > div {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        }
        
        /* Success message */
        .stAlert {
            border-radius: 10px;
            border-left: 4px solid #00ff00;
        }
        
        /* Floating animation for cards */
        @keyframes float {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-10px); }
        }
        
        .floating {
            animation: float 3s ease-in-out infinite;
        }
    </style>
    """, unsafe_allow_html=True)

# ==================== INITIALIZE SESSION STATE ====================
def init_session_state():
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'data_info' not in st.session_state:
        st.session_state.data_info = {}
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'rag_index' not in st.session_state:
        st.session_state.rag_index = None
    if 'rag_model' not in st.session_state:
        st.session_state.rag_model = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'uploaded_file_name' not in st.session_state:
        st.session_state.uploaded_file_name = None

# ==================== TOOLS FOR THE AGENT ====================
@tool
def load_csv_data(file_content: str, file_name: str) -> str:
    """Load and analyze CSV data structure."""
    try:
        df = st.session_state.data
        if df is None:
            return "No data loaded. Please upload a CSV file first."
        
        column_types = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                column_types[col] = "numeric"
            elif pd.api.types.is_datetime64_dtype(df[col]):
                column_types[col] = "datetime"
            else:
                column_types[col] = "categorical"
        
        st.session_state.data_info = {
            "shape": df.shape,
            "columns": list(df.columns),
            "column_types": column_types,
            "missing_values": df.isnull().sum().to_dict(),
            "file_name": file_name
        }
        
        summary = f"""
        ✅ **Data Loaded Successfully!**
        - 📁 File: {file_name}
        - 📊 Dimensions: {df.shape[0]} rows × {df.shape[1]} columns
        - 📋 Columns: {', '.join(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}
        - 🔍 Missing Values: {sum(df.isnull().sum())} total
        """
        return summary
    except Exception as e:
        return f"Error loading data: {str(e)}"

@tool
def get_statistical_summary() -> str:
    """Generate comprehensive statistical summary."""
    df = st.session_state.data
    if df is None:
        return "No data loaded. Please upload a CSV file first."
    
    summary_parts = ["## 📊 Statistical Summary\n"]
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        summary_parts.append("### Numeric Columns\n")
        for col in numeric_cols[:5]:
            stats = {
                "Mean": df[col].mean(),
                "Median": df[col].median(),
                "Std Dev": df[col].std(),
                "Min": df[col].min(),
                "Max": df[col].max(),
                "Missing": df[col].isnull().sum()
            }
            summary_parts.append(f"**{col}:**")
            for stat_name, stat_value in stats.items():
                if isinstance(stat_value, float):
                    summary_parts.append(f"  - {stat_name}: {stat_value:.2f}")
                else:
                    summary_parts.append(f"  - {stat_name}: {stat_value}")
            summary_parts.append("")
    
    return "\n".join(summary_parts)

@tool
def get_distributions(column_name: str = None) -> str:
    """Generate distribution information."""
    df = st.session_state.data
    if df is None:
        return "No data loaded. Please upload a CSV file first."
    
    if column_name and column_name not in df.columns:
        return f"Column '{column_name}' not found."
    
    columns_to_analyze = [column_name] if column_name else df.select_dtypes(include=[np.number]).columns[:3]
    
    results = []
    for col in columns_to_analyze:
        if col in df.select_dtypes(include=[np.number]).columns:
            data = df[col].dropna()
            if len(data) > 0:
                skewness = data.skew()
                kurtosis = data.kurtosis()
                
                results.append(f"""
### 📈 Distribution of {col}
- **Skewness**: {skewness:.3f} ({'Right-skewed' if skewness > 0 else 'Left-skewed' if skewness < 0 else 'Symmetric'})
- **Kurtosis**: {kurtosis:.3f} ({'Heavy-tailed' if kurtosis > 0 else 'Light-tailed' if kurtosis < 0 else 'Normal-like'})
- **Range**: [{data.min():.2f}, {data.max():.2f}]
- **IQR**: {data.quantile(0.75) - data.quantile(0.25):.2f}
""")
    
    return "\n".join(results) if results else "No numeric columns found."

@tool
def find_relationships(column1: str, column2: str) -> str:
    """Find relationships between two columns."""
    df = st.session_state.data
    if df is None:
        return "No data loaded."
    
    if column1 not in df.columns or column2 not in df.columns:
        return f"Columns not found. Available: {list(df.columns)}"
    
    if pd.api.types.is_numeric_dtype(df[column1]) and pd.api.types.is_numeric_dtype(df[column2]):
        correlation = df[column1].corr(df[column2])
        strength = "strong" if abs(correlation) > 0.7 else "moderate" if abs(correlation) > 0.3 else "weak"
        direction = "positive" if correlation > 0 else "negative"
        
        return f"""
### 🔗 Relationship Analysis: {column1} ↔ {column2}
- **Correlation**: {correlation:.3f}
- **Strength**: {strength} {direction} correlation
- **Interpretation**: {'Variables move together' if correlation > 0 else 'Variables move opposite'}
"""
    else:
        return "Analysis for mixed types available in advanced mode."

@tool
def generate_insights_report() -> str:
    """Generate comprehensive insights report."""
    df = st.session_state.data
    if df is None:
        return "No data loaded."
    
    insights = []
    
    # Data quality
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    columns_with_missing = missing_percent[missing_percent > 0]
    
    insights.append("## 🔍 Key Insights\n")
    
    if len(columns_with_missing) > 0:
        insights.append(f"### Data Quality Alert")
        for col, pct in columns_with_missing.items():
            insights.append(f"- ⚠️ {col}: {pct:.1f}% missing")
    else:
        insights.append("### ✅ Data Quality: No missing values")
    
    # Numeric insights
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        insights.append(f"\n### 📊 Numeric Analysis")
        for col in numeric_cols[:3]:
            skew = df[col].skew()
            if abs(skew) > 1:
                insights.append(f"- 📉 {col}: Highly skewed ({skew:.2f})")
    
    # Recommendations
    insights.append("\n### 💡 Recommendations")
    insights.append("1. Handle missing values appropriately")
    insights.append("2. Consider feature engineering for skewed data")
    insights.append("3. Explore correlations for feature selection")
    
    return "\n".join(insights)

@tool
def answer_question(question: str) -> str:
    """Answer natural language questions."""
    df = st.session_state.data
    if df is None:
        return "No data loaded."
    
    question_lower = question.lower()
    
    if "how many rows" in question_lower:
        return f"📊 The dataset contains **{df.shape[0]}** rows."
    elif "how many columns" in question_lower:
        return f"📋 The dataset contains **{df.shape[1]}** columns."
    elif "missing" in question_lower:
        missing_total = df.isnull().sum().sum()
        return f"🔍 Total missing values: **{missing_total}**"
    elif "average" in question_lower:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            return f"📈 Averages: {', '.join([f'{col}: {df[col].mean():.2f}' for col in numeric_cols[:3]])}"
    else:
        return f"""💡 **Analysis Result**

I understand you're asking: "{question}"

To get specific insights, try asking:
- "What is the average of [column]?"
- "Show missing values"
- "How many rows?"
- "Correlation between X and Y"

Available columns: {', '.join(df.columns[:8])}"""

# ==================== RAG IMPLEMENTATION ====================
class ModernDataRAG:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = None
        self.documents = []
        self.dimension = 384
        
    def create_index(self, df: pd.DataFrame):
        """Create FAISS index from dataframe"""
        self.documents = []
        for idx, row in df.iterrows():
            doc_text = f"Row {idx}: " + " | ".join([f"{col}: {val}" for col, val in row.items()])
            self.documents.append(doc_text)
        
        # Show progress
        progress_bar = st.progress(0)
        for i in range(0, len(self.documents), 100):
            batch = self.documents[i:i+100]
            embeddings = self.model.encode(batch)
            if self.index is None:
                self.index = faiss.IndexFlatL2(self.dimension)
            self.index.add(embeddings.astype('float32'))
            progress_bar.progress(min(1.0, (i+100)/len(self.documents)))
        progress_bar.empty()
        
        return len(self.documents)
    
    def search(self, query: str, k: int = 5):
        """Search similar documents"""
        if self.index is None:
            return []
        
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), k)
        
        results = [(self.documents[idx], distances[0][i]) for i, idx in enumerate(indices[0]) if idx != -1]
        return results

# ==================== AGENT SETUP ====================
def setup_agent():
    """Initialize LangGraph ReAct agent"""
    llm = ChatGroq(
        temperature=0.1,
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )
    
    tools = [
        load_csv_data,
        get_statistical_summary,
        get_distributions,
        find_relationships,
        generate_insights_report,
        answer_question
    ]
    
    memory = MemorySaver()
    agent = create_react_agent(model=llm, tools=tools, checkpointer=memory)
    return agent

# ==================== VISUALIZATION FUNCTIONS ====================
def create_advanced_visualizations(df):
    """Create modern visualizations"""
    
    # Distribution plot with Plotly
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Distribution', 'Box Plot', 'Density', 'Violin Plot'),
            specs=[[{'type': 'histogram'}, {'type': 'box'}],
                   [{'type': 'scatter'}, {'type': 'violin'}]]
        )
        
        col = numeric_cols[0]
        
        # Histogram
        fig.add_trace(go.Histogram(x=df[col].dropna(), name='Histogram', marker_color='#667eea'), row=1, col=1)
        
        # Box plot
        fig.add_trace(go.Box(y=df[col].dropna(), name='Box Plot', marker_color='#764ba2'), row=1, col=2)
        
        # Density
        fig.add_trace(go.Histogram(x=df[col].dropna(), histnorm='probability density', name='Density', marker_color='#f093fb'), row=2, col=1)
        
        # Violin
        fig.add_trace(go.Violin(y=df[col].dropna(), name='Violin', box_visible=True, line_color='#4facfe'), row=2, col=2)
        
        fig.update_layout(height=600, showlegend=False, title_text=f"Advanced Analysis: {col}")
        fig.update_layout(template='plotly_white')
        
        return fig
    return None

def create_correlation_network(df):
    """Create correlation network graph"""
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) >= 2:
        corr_matrix = numeric_df.corr()
        
        # Create network graph
        fig = go.Figure()
        
        # Add correlation heatmap
        fig.add_trace(go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='Viridis',
            text=corr_matrix.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 10},
            hoverongaps=False
        ))
        
        fig.update_layout(
            title="Correlation Matrix Heatmap",
            width=800,
            height=600,
            template='plotly_white'
        )
        
        return fig
    return None

# ==================== MAIN APPLICATION ====================
def main():
    st.set_page_config(layout="wide", page_title="AI Data Analysis Agent", page_icon="🤖")
    # Load custom CSS
    load_custom_css()
    
    # Initialize session state
    init_session_state()
    
    # Modern Header with animation
    st.markdown("""
    <div class="modern-header floating">
        <h1>🤖 AI Data Analysis Agent</h1>
        <p>Intelligent Data Analysis Powered by Groq Llama 3.3 & LangGraph</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar with modern styling
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 1rem;">
            <div style="font-size: 3rem;">📊</div>
            <h3 style="color: white;">Data Studio</h3>
        </div>
        """, unsafe_allow_html=True)
        
        # File upload section
        st.markdown("### 📁 Upload Dataset")
        uploaded_file = st.file_uploader(
            "Choose CSV file",
            type=['csv'],
            help="Upload CSV for instant analysis",
            key="file_uploader"
        )
        
        if uploaded_file is not None:
            try:
                with st.spinner("Loading data..."):
                    df = pd.read_csv(uploaded_file)
                    # Deduplicate column names
                    seen = {}
                    new_cols = []
                    for col in df.columns:
                        if col in seen:
                            seen[col] += 1
                            new_cols.append(f"{col}_{seen[col]}")
                        else:
                            seen[col] = 0
                            new_cols.append(col)
                    df.columns = new_cols
                    st.session_state.data = df
                    st.session_state.uploaded_file_name = uploaded_file.name
                    
                    # Initialize RAG
                    if st.session_state.rag_index is None:
                        with st.spinner("Building RAG index..."):
                            rag = ModernDataRAG()
                            num_docs = rag.create_index(df)
                            st.session_state.rag_index = rag.index
                            st.session_state.rag_model = rag
                    
                    st.success(f"✅ Loaded {df.shape[0]} rows, {df.shape[1]} columns")
                    
                    # Quick stats in sidebar
                    st.markdown("### 📊 Quick Stats")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Rows", df.shape[0])
                    with col2:
                        st.metric("Columns", df.shape[1])
                    
                    # Initialize agent
                    if st.session_state.agent is None:
                        with st.spinner("Initializing AI Agent..."):
                            st.session_state.agent = setup_agent()
                            st.success("✅ AI Ready!")
                            
            except Exception as e:
                st.error(f"Error: {str(e)}")
        
        # Features section
        st.markdown("---")
        st.markdown("### 🚀 Features")
        features = [
            "🧠 AI-Powered Analysis",
            "📊 Auto Visualizations",
            "💬 Natural Language Chat",
            "🔍 RAG Semantic Search",
            "📈 Statistical Insights",
            "🎨 Modern UI/UX"
        ]
        for feature in features:
            st.markdown(f"- {feature}")
    
    # Main content area
    if st.session_state.data is not None:
        df = st.session_state.data
        
        # Modern tabs with icons
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Dashboard", 
            "💬 AI Chat", 
            "📈 Visualizations", 
            "🔍 Semantic Search",
            "📝 Insights"
        ])
        
        with tab1:
            st.markdown("## 📊 Interactive Dashboard")
            
            # Metric cards
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown(f"""
                <div class="stat-card-modern">
                    <div class="stat-label">Total Records</div>
                    <div class="stat-number">{df.shape[0]:,}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
                st.markdown(f"""
                <div class="stat-card-modern">
                    <div class="stat-label">Data Completeness</div>
                    <div class="stat-number">{100 - missing_pct:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div class="stat-card-modern">
                    <div class="stat-label">Numeric Features</div>
                    <div class="stat-number">{len(df.select_dtypes(include=[np.number]).columns)}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="stat-card-modern">
                    <div class="stat-label">Categorical Features</div>
                    <div class="stat-number">{len(df.select_dtypes(include=['object']).columns)}</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Data preview
            st.markdown("### 📋 Data Preview")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Quick analysis buttons
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("🔍 Show Statistical Summary", use_container_width=True):
                    with st.spinner("Analyzing..."):
                        summary = get_statistical_summary.invoke({})
                        st.markdown(summary)
            
            with col2:
                if st.button("📈 Generate Insights", use_container_width=True):
                    with st.spinner("Generating insights..."):
                        insights = generate_insights_report.invoke({})
                        st.markdown(insights)
            
            with col3:
                if st.button("🎨 Create Dashboard", use_container_width=True):
                    with st.spinner("Creating visualizations..."):
                        fig = create_advanced_visualizations(df)
                        if fig:
                            st.plotly_chart(fig, use_container_width=True)
        
        with tab2:
            st.markdown("## 💬 AI Assistant Chat")
            st.markdown("Ask anything about your data in natural language!")
            
            # Chat container with custom styling
            chat_container = st.container()
            
            with chat_container:
                for message in st.session_state.messages:
                    if message["role"] == "user":
                        st.markdown(f"""
                        <div class="chat-message-user">
                            <strong>👤 You:</strong><br>{message["content"]}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="chat-message-assistant">
                            <strong>🤖 AI Assistant:</strong><br>{message["content"]}
                        </div>
                        """, unsafe_allow_html=True)
            
            # Chat input
            if prompt := st.chat_input("Ask a question about your data..."):
                st.session_state.messages.append({"role": "user", "content": prompt})
                
                with st.spinner("AI is thinking..."):
                    response = answer_question.invoke({"question": prompt})
                    st.session_state.messages.append({"role": "assistant", "content": response})
                
                st.rerun()
            
            # Example questions
            st.markdown("### 💡 Example Questions")
            example_cols = st.columns(3)
            examples = [
                "How many rows are there?",
                "Show missing values",
                "What's the average?",
                "Column names?",
                "Data quality check",
                "Generate insights"
            ]
            for idx, example in enumerate(examples):
                with example_cols[idx % 3]:
                    if st.button(f"🔍 {example}", key=f"ex_{idx}"):
                        st.session_state.messages.append({"role": "user", "content": example})
                        with st.spinner("Analyzing..."):
                            response = answer_question.invoke({"question": example})
                            st.session_state.messages.append({"role": "assistant", "content": response})
                        st.rerun()
        
        with tab3:
            st.markdown("## 📈 Advanced Visualizations")
            
            # Visualization type selector
            viz_type = st.selectbox(
                "Select Visualization Type",
                ["Distribution Analysis", "Correlation Analysis", "Time Series", "Comparative Analysis"]
            )
            
            if viz_type == "Distribution Analysis":
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    selected_col = st.selectbox("Select Column", numeric_cols)
                    
                    # Interactive plotly chart
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(x=df[selected_col].dropna(), nbinsx=30, marker_color='#667eea'))
                    fig.add_trace(go.Box(y=df[selected_col].dropna(), marker_color='#764ba2', visible=False))
                    
                    fig.update_layout(
                        title=f"Distribution of {selected_col}",
                        xaxis_title=selected_col,
                        yaxis_title="Frequency",
                        template='plotly_white',
                        hovermode='closest'
                    )
                    
                    # Add range slider
                    fig.update_xaxes(rangeslider_visible=True)
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Statistics
                    with st.expander("📊 Statistical Details"):
                        stats_df = pd.DataFrame({
                            'Statistic': ['Mean', 'Median', 'Std Dev', 'Skewness', 'Kurtosis'],
                            'Value': [
                                df[selected_col].mean(),
                                df[selected_col].median(),
                                df[selected_col].std(),
                                df[selected_col].skew(),
                                df[selected_col].kurtosis()
                            ]
                        })
                        st.dataframe(stats_df, use_container_width=True)
            
            elif viz_type == "Correlation Analysis":
                fig = create_correlation_network(df)
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("Need at least 2 numeric columns for correlation analysis")
            
            # Additional plots
            st.markdown("### 🎨 Custom Visualizer")
            plot_type = st.selectbox("Plot Type", ["Scatter Plot", "Line Plot", "Bar Chart", "Area Chart"])
            
            if plot_type == "Scatter Plot":
                x_col = st.selectbox("X-axis", df.columns)
                y_col_options = [col for col in df.columns if col != x_col]
                y_col = st.selectbox("Y-axis", y_col_options) if y_col_options else None
                if x_col and y_col:
                    is_numeric = pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col])
                    fig = px.scatter(df[[x_col, y_col]].dropna(), x=x_col, y=y_col, title=f"{y_col} vs {x_col}",
                                    color_discrete_sequence=['#667eea'], trendline="ols" if is_numeric else None)
                    st.plotly_chart(fig, use_container_width=True)
                elif x_col and not y_col:
                    st.warning("Please select a different column for the Y-axis when using the same X-axis column.")
        
        with tab4:
            st.markdown("## 🔍 Semantic Search")
            st.markdown("Search through your data using natural language queries")
            
            if st.session_state.rag_model:
                search_query = st.text_area("Enter your search query:", 
                                          placeholder="e.g., Find records with high values...",
                                          height=100)
                k = st.slider("Number of results", 1, 20, 5)
                
                if st.button("🔍 Search", use_container_width=True):
                    if search_query:
                        with st.spinner("Searching..."):
                            results = st.session_state.rag_model.search(search_query, k)
                            if results:
                                for i, (doc, score) in enumerate(results, 1):
                                    similarity = 1 - score
                                    color = "green" if similarity > 0.7 else "orange" if similarity > 0.5 else "red"
                                    with st.expander(f"Result {i} - Similarity: {similarity:.2%}"):
                                        st.markdown(f"📄 {doc}")
                            else:
                                st.warning("No results found")
            else:
                st.info("Please upload a CSV file to enable semantic search")
        
        with tab5:
            st.markdown("## 📝 Comprehensive Insights Report")
            
            if st.button("🚀 Generate Full Report", use_container_width=True):
                with st.spinner("Generating comprehensive report..."):
                    report = generate_insights_report.invoke({})
                    st.markdown(report)
                    
                    # Download option
                    report_data = f"""
                    # Data Analysis Report
                    Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    Dataset: {st.session_state.uploaded_file_name}
                    Records: {df.shape[0]}
                    Features: {df.shape[1]}
                    
                    {report}
                    """
                    
                    st.download_button(
                        label="📥 Download Report (TXT)",
                        data=report_data,
                        file_name=f"data_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
    
    else:
        # Welcome screen with animations
        st.markdown("""
        <div style="text-align: center; padding: 3rem;">
            <div style="font-size: 5rem; animation: pulse 2s infinite;">🚀</div>
            <h2>Welcome to AI Data Analysis Agent</h2>
            <p style="font-size: 1.2rem; color: #666;">Upload a CSV file to start your data journey</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Features grid
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="modern-card">
                <div style="font-size: 2rem; text-align: center;">🤖</div>
                <h3 style="text-align: center;">AI-Powered</h3>
                <p style="text-align: center; color: #666;">Natural language queries and intelligent insights</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="modern-card">
                <div style="font-size: 2rem; text-align: center;">📊</div>
                <h3 style="text-align: center;">Rich Visualizations</h3>
                <p style="text-align: center; color: #666;">Interactive charts and graphs for deeper understanding</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="modern-card">
                <div style="font-size: 2rem; text-align: center;">🔍</div>
                <h3 style="text-align: center;">Semantic Search</h3>
                <p style="text-align: center; color: #666;">RAG-powered search through your data</p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()