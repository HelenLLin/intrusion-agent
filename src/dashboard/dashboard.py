import streamlit as st
import pandas as pd
import numpy as np
import requests
import json
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not available, will use system env vars

# Try to import Gemini AI (optional)
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from models.model_detector import load_detector, detect_anomalies

def get_ai_explanation(anomaly_data):
    """Get AI explanation for an anomaly using Gemini API"""
    if not GEMINI_AVAILABLE:
        return "AI explanations require google-generativeai package. Install with: pip install google-generativeai"
    
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        return "AI explanations require GEMINI_API_KEY environment variable. Get your API key from: https://makersuite.google.com/app/apikey"
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-pro-latest')
        
        prompt = f"""
You are a cybersecurity expert analyzing network intrusion detection results.

ANOMALY DETAILS:
- Protocol: {anomaly_data.get('protocol', 'unknown')}
- Duration: {anomaly_data.get('duration', 0)} seconds
- Packets: {anomaly_data.get('packets', 0)}
- Bytes Transferred: {anomaly_data.get('bytes', 0)}
- Anomaly Score: {anomaly_data.get('anomaly_score', 0):.3f}
- Detection Method: {anomaly_data.get('explanation', 'No explanation available')}

Please provide a clear, concise explanation of why this network connection was flagged as anomalous. Keep the explanation professional and short (a few sentences or less).
"""
        
        response = model.generate_content(prompt)
        return response.text.strip()
        
    except Exception as e:
        return f"AI explanation failed: {str(e)}"

def map_to_model_features(data):
    """Map dashboard inputs to minimal UNSW feature names and let the model preprocessor handle the rest.

    Only pass through the user's actual inputs:
      - dur (duration)
      - proto (protocol)
      - spkts (packets)
      - sbytes (bytes)
    The model's saved preprocessor will fill missing features and scale consistently.
    """
    df = data.copy()

    # Map common fields to UNSW-NB15 names
    feature_mapping = {
        'duration': 'dur',
        'protocol': 'proto',
        'packets': 'spkts',
        'bytes': 'sbytes',
    }
    df = df.rename(columns=feature_mapping)

    # Keep only the user-provided core fields
    keep = [c for c in ['dur', 'proto', 'spkts', 'sbytes'] if c in df.columns]
    if not keep:
        # If none present, return empty frame to trigger rule-based fallback upstream
        return pd.DataFrame(columns=['dur','proto','spkts','sbytes'])

    return df[keep]

# Page config
st.set_page_config(
    page_title="Intrusion Detection Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("Intrusion Detection Dashboard")
st.markdown("Upload network logs or enter data manually to detect anomalies")

# Load the trained model
if 'model_loaded' not in st.session_state:
    with st.spinner("Loading trained model..."):
        model_loaded = load_detector()
        st.session_state.model_loaded = model_loaded
        if model_loaded:
            st.success("Trained autoencoder model loaded successfully!")
        else:
            st.warning("Could not load trained model, using rule-based detection")

# Sidebar for input
st.sidebar.header("Input Data")

# AI Explanation Settings
enable_ai_explanations = st.sidebar.checkbox("AI Explanations", value=False, 
                                           help="Use Gemini AI to explain anomalies (requires API key)")

# Sample data generator (centered near training distribution)
if st.sidebar.button("Generate Sample Data"):
    sample_data = {
        "duration": np.random.uniform(0.05, 2.0, 10),
        "protocol": np.random.choice(["tcp", "udp", "icmp"], 10),
        "packets": np.random.randint(10, 80, 10),
        "bytes": np.random.randint(0, 200, 10),
        "source_port": np.random.randint(1024, 65535, 10),
        "dest_port": np.random.randint(1024, 65535, 10)
    }
    st.session_state.sample_data = pd.DataFrame(sample_data)

# Manual data input
st.sidebar.subheader("Manual Entry")
with st.sidebar.form("manual_input"):
    duration = st.number_input("Duration (seconds)", 0.01, 100.0, 0.3)
    protocol = st.selectbox("Protocol", ["tcp", "udp", "icmp", "http", "https"], index=0)
    packets = st.number_input("Packets", 1, 10000, 30)
    bytes_transferred = st.number_input("Bytes", 0, 100000, 50)
    source_port = st.number_input("Source Port", 1, 65535, 49152)
    dest_port = st.number_input("Dest Port", 1, 65535, 49153)
    
    if st.form_submit_button("Add to Analysis"):
        new_row = {
            "duration": duration,
            "protocol": protocol,
            "packets": packets,
            "bytes": bytes_transferred,
            "source_port": source_port,
            "dest_port": dest_port
        }
        if "manual_data" not in st.session_state:
            st.session_state.manual_data = []
        st.session_state.manual_data.append(new_row)
        st.success("Data added!")

# File upload
uploaded_file = st.sidebar.file_uploader("Upload CSV/JSON", type=['csv', 'json'])
if uploaded_file:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_json(uploaded_file)
    st.session_state.uploaded_data = df
    st.sidebar.success(f"Uploaded {len(df)} records")

# Combine all data
all_data = []
if "sample_data" in st.session_state:
    all_data.append(st.session_state.sample_data)
if "manual_data" in st.session_state:
    all_data.append(pd.DataFrame(st.session_state.manual_data))
if "uploaded_data" in st.session_state:
    all_data.append(st.session_state.uploaded_data)

if all_data:
    df = pd.concat(all_data, ignore_index=True)
    
    # Display data
    st.subheader("Network Log Data")
    st.dataframe(df, use_container_width=True)
    
    # Anomaly detection using trained model or rules
    st.subheader("Anomaly Analysis")
    
    if st.session_state.model_loaded:
        # Use trained model
        st.info("Using trained autoencoder model for detection")
        
        # Map to exact model features (42 features)
        df_mapped = map_to_model_features(df)
        
        # Convert DataFrame to list of records
        records = df_mapped.to_dict('records')
        
        # Detect anomalies using the model
        model_results = detect_anomalies(records)
        
        if 'error' in model_results:
            st.error(f"Model detection failed: {model_results['error']}")
            # Fall back to rule-based detection
            use_rules = True
        else:
            # Use a minimum effective threshold to avoid flagging very low scores as anomalies
            model_threshold = model_results.get('threshold', 0.0) or 0.0
            effective_threshold = max(model_threshold, 0.20)
            df['anomaly_score'] = model_results['anomaly_scores']
            df['is_anomaly'] = df['anomaly_score'] > effective_threshold
            df['explanation'] = [
                "Model-based detection" if score > effective_threshold else "Normal traffic"
                for score in df['anomaly_score']
            ]
            use_rules = False
    else:
        use_rules = True
    
    if use_rules:
        # Fallback to rule-based detection
        st.info("Using rule-based detection")
        
        anomalies = []
        explanations = []
        
        for idx, row in df.iterrows():
            anomaly_score = 0
            reasons = []
            
            # Rule 1: Very long duration
            if row['duration'] > 10:
                anomaly_score += 0.3
                reasons.append(f"Long duration ({row['duration']:.1f}s)")
            
            # Rule 2: High packet count
            if row['packets'] > 500:
                anomaly_score += 0.3
                reasons.append(f"High packet count ({row['packets']})")
            
            # Rule 3: Unusual protocol
            if row['protocol'] in ['icmp']:
                anomaly_score += 0.2
                reasons.append(f"Unusual protocol ({row['protocol']})")
            
            # Rule 4: High byte transfer
            if row['bytes'] > 5000:
                anomaly_score += 0.2
                reasons.append(f"High data transfer ({row['bytes']} bytes)")
            
            # Rule 5: Suspicious port combinations
            if row['source_port'] < 1024 and row['dest_port'] < 1024:
                anomaly_score += 0.1
                reasons.append("System port to system port")
            
            anomalies.append(anomaly_score)
            explanations.append("; ".join(reasons) if reasons else "Normal traffic")
        
        df['anomaly_score'] = anomalies
        df['explanation'] = explanations
        df['is_anomaly'] = df['anomaly_score'] > 0.5
    
    # Results summary
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        anomaly_count = df['is_anomaly'].sum()
        st.metric("Anomalies Detected", anomaly_count)
    with col3:
        st.metric("Anomaly Rate", f"{anomaly_count/len(df)*100:.1f}%")
    
    # Anomaly details
    st.subheader("Detected Anomalies")
    anomaly_df = df[df['is_anomaly']].copy()
    
    if len(anomaly_df) > 0:
        # Individual anomaly details
        for idx, row in anomaly_df.iterrows():
            with st.expander(f"Anomaly #{idx+1} - Score: {row['anomaly_score']:.2f}"):
                st.write(f"**Protocol:** {row['protocol']}")
                st.write(f"**Duration:** {row['duration']:.1f}s")
                st.write(f"**Packets:** {row['packets']}")
                st.write(f"**Bytes:** {row['bytes']}")
                st.write(f"**Ports:** {row['source_port']} → {row['dest_port']}")
                st.write(f"**Explanation:** {row['explanation']}")
                
                # AI Explanation for individual anomaly
                if enable_ai_explanations:
                    st.markdown("---")
                    st.markdown("**AI Analysis:**")
                    with st.spinner("Generating AI explanation..."):
                        anomaly_data = {
                            'protocol': row['protocol'],
                            'duration': row['duration'],
                            'packets': row['packets'],
                            'bytes': row['bytes'],
                            'anomaly_score': row['anomaly_score'],
                            'explanation': row['explanation']
                        }
                        ai_explanation = get_ai_explanation(anomaly_data)
                        st.markdown(ai_explanation)
                
                # Risk assessment
                if row['anomaly_score'] > 0.8:
                    st.error("HIGH RISK - Immediate investigation recommended")
                elif row['anomaly_score'] > 0.6:
                    st.warning("MEDIUM RISK - Monitor closely")
                else:
                    st.info("LOW RISK - Review when possible")
    else:
        st.success("No anomalies detected in the current data")
    
    # Visualizations
    st.subheader("Data Visualizations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Anomaly score distribution
        fig1 = px.histogram(df, x='anomaly_score', color='is_anomaly',
                           title="Anomaly Score Distribution",
                           labels={'anomaly_score': 'Anomaly Score', 'count': 'Count'})
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Protocol distribution
        protocol_counts = df['protocol'].value_counts()
        fig2 = px.pie(values=protocol_counts.values, names=protocol_counts.index,
                      title="Protocol Distribution")
        st.plotly_chart(fig2, use_container_width=True)
    
    # Scatter plot
    fig3 = px.scatter(df, x='duration', y='packets', color='is_anomaly',
                      size='bytes', hover_data=['protocol', 'anomaly_score'],
                      title="Duration vs Packets (Size = Bytes)")
    st.plotly_chart(fig3, use_container_width=True)
    
    # Export results
    st.subheader("Export Results")
    csv = df.to_csv(index=False)
    st.download_button(
        label="Download Results as CSV",
        data=csv,
        file_name=f"anomaly_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

else:
    st.info("Use the sidebar to add data for analysis")
    
    # Demo section
    st.subheader("How This Works")
    st.markdown("""    
    **Scoring:**
    - Model: Reconstruction error compared to learned normal patterns
    - Rules: Each rule adds to the anomaly score (0-1)
    - Score >threshold = Anomaly detected
    - Higher scores = Higher risk
    """)

    st.subheader("Feature Guidelines")

    st.markdown("""
    **Duration (seconds):**
    - Normal: 0.001 - 10 seconds
    - Suspicious: >10s (data exfiltration), <0.001s (rapid scanning)
    
    **Protocol:**
    - Normal: TCP (web traffic), UDP (DNS, video)
    - Suspicious: ICMP (network scanning), unusual combinations
    
    **Packets:**
    - Normal: 1 - 500 packets per connection
    - Suspicious: >500 packets (DDoS), very low counts (scanning)
    
    **Bytes Transferred:**
    - Normal: 0 - 5000 bytes per connection
    - Suspicious: >5000 bytes (data theft), unusual patterns
    """)
