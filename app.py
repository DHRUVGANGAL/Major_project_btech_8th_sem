import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .fraud {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
    }
    .legitimate {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
    }
    .metric-card {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 5px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Model classes (must match project.py)
class ANN(nn.Module):
    def __init__(self, input_dim):
        super(ANN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = torch.sigmoid(self.fc4(x))
        return x

class TDA(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(TDA, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = torch.sigmoid(self.fc(out[:, -1, :]))
        return out

@st.cache_resource
def load_models():
    """Load all trained models and preprocessors"""
    try:
        # Load metadata
        with open('models/input_dim.pkl', 'rb') as f:
            input_dim = pickle.load(f)
        with open('models/categorical_cols.pkl', 'rb') as f:
            categorical_cols = pickle.load(f)
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        with open('models/meta_model.pkl', 'rb') as f:
            meta_model = pickle.load(f)
        with open('models/feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        
        # Load ANN model
        ann_model = ANN(input_dim)
        ann_model.load_state_dict(torch.load('models/ann_model.pth', map_location='cpu'))
        ann_model.eval()
        
        # Load TDA model
        tda_model = TDA(input_dim, 64)
        tda_model.load_state_dict(torch.load('models/tda_model.pth', map_location='cpu'))
        tda_model.eval()
        
        return ann_model, tda_model, meta_model, scaler, input_dim, categorical_cols, feature_columns
    except FileNotFoundError as e:
        st.error(f"❌ Model files not found. Please run project.py first to train and save models.")
        st.stop()

def preprocess_input(amount, frequency, duration, merchant_type, transaction_channel, categorical_cols, feature_columns):
    """Preprocess user input to match training data format"""
    # Create DataFrame
    data = pd.DataFrame({
        'amount': [amount],
        'frequency': [frequency],
        'duration': [duration],
        'merchant_type': [merchant_type],
        'transaction_channel': [transaction_channel]
    })
    
    # One-hot encode categorical variables
    data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
    
    # Ensure all training columns are present
    for col in feature_columns:
        if col not in data.columns:
            data[col] = 0

    data = data[feature_columns]

    return data.values

def predict_fraud(ann_model, tda_model, meta_model, scaler, input_data, input_dim):
    """Make prediction using ensemble of models"""
    # Scale the input
    input_scaled = scaler.transform(input_data)
    
    # ANN prediction
    with torch.no_grad():
        ann_input = torch.FloatTensor(input_scaled)
        ann_pred = ann_model(ann_input).item()
        
        # TDA prediction (needs sequence format)
        tda_input = torch.FloatTensor(input_scaled.reshape(1, 1, input_dim))
        tda_pred = tda_model(tda_input).item()
    
    # Create ensemble input (using ANN, TDA, and their average like training)
    ensemble_feature = (ann_pred + tda_pred) / 2
    ensemble_input = np.array([[ann_pred, tda_pred, ensemble_feature]])
    
    # Meta model prediction
    final_pred = meta_model.predict_proba(ensemble_input)[0, 1]
    
    return final_pred, ann_pred, tda_pred

# Main app
def main():
    st.markdown('<h1 class="main-header">🔒 Fraud Detection System</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load models
    try:
        ann_model, tda_model, meta_model, scaler, input_dim, categorical_cols, feature_columns = load_models()
    except:
        return
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Choose a page", ["Transaction Prediction", "Model Performance", "About"])
    
    if page == "Transaction Prediction":
        st.header("📝 Enter Transaction Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=100000.0, value=1000.0, step=100.0)
            frequency = st.number_input("Transaction Frequency (per month)", min_value=1, max_value=100, value=10, step=1)
            duration = st.number_input("Transaction Duration (hours)", min_value=0.1, max_value=24.0, value=1.0, step=0.1)
        
        with col2:
            merchant_type = st.selectbox("Merchant Type", ["retail", "crypto", "transfer", "other"])
            transaction_channel = st.selectbox("Transaction Channel", ["online", "atm", "branch"])
        
        if st.button("🔍 Predict Fraud", type="primary"):
            # Preprocess input
            input_data = preprocess_input(
                amount,
                frequency,
                duration,
                merchant_type,
                transaction_channel,
                categorical_cols,
                feature_columns
            )
            
            # Make prediction
            final_prob, ann_prob, tda_prob = predict_fraud(ann_model, tda_model, meta_model, scaler, input_data, input_dim)
            
            # Display results
            st.markdown("---")
            st.subheader("🎯 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Final Fraud Probability", f"{final_prob*100:.2f}%")
            with col2:
                st.metric("ANN Prediction", f"{ann_prob*100:.2f}%")
            with col3:
                st.metric("TDA Prediction", f"{tda_prob*100:.2f}%")
            
            # Visual indicator
            threshold = 0.5
            is_fraud = final_prob > threshold
            
            if is_fraud:
                st.markdown(f"""
                <div class="prediction-box fraud">
                    <h2>⚠️ FRAUD DETECTED</h2>
                    <p>This transaction has a <strong>{final_prob*100:.2f}%</strong> probability of being fraudulent.</p>
                    <p>⚠️ <strong>Recommendation:</strong> Review this transaction carefully before approval.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="prediction-box legitimate">
                    <h2>✅ LEGITIMATE TRANSACTION</h2>
                    <p>This transaction has a <strong>{final_prob*100:.2f}%</strong> probability of being legitimate.</p>
                    <p>✅ <strong>Recommendation:</strong> Transaction appears safe to proceed.</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Probability bar
            st.subheader("Risk Level")
            st.progress(min(max(final_prob, 0.0), 1.0))
            
            # Model confidence breakdown
            st.subheader("Model Confidence Breakdown")
            fig, ax = plt.subplots(figsize=(10, 6))
            models = ['ANN', 'TDA', 'Ensemble']
            probs = [ann_prob*100, tda_prob*100, final_prob*100]
            colors = ['#3498db', '#9b59b6', '#e74c3c']
            bars = ax.bar(models, probs, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
            ax.set_ylabel('Fraud Probability (%)', fontsize=12)
            ax.set_title('Model Predictions Comparison', fontsize=14, fontweight='bold')
            ax.set_ylim(0, 100)
            ax.axhline(y=50, color='red', linestyle='--', linewidth=2, label='Threshold (50%)')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, prob in zip(bars, probs):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{prob:.2f}%',
                       ha='center', va='bottom', fontweight='bold')
            
            st.pyplot(fig)
    
    elif page == "Model Performance":
        st.header("📊 Model Performance Metrics")
        
        try:
            # Load evaluation metrics
            metrics_df = pd.read_csv('outputs/evaluation_summary.csv')
            
            st.subheader("Evaluation Metrics")
            col1, col2, col3, col4, col5 = st.columns(5)
            
            with col1:
                st.metric("Accuracy", f"{metrics_df['Accuracy'].iloc[0]*100:.2f}%")
            with col2:
                st.metric("Precision", f"{metrics_df['Precision'].iloc[0]*100:.2f}%")
            with col3:
                st.metric("Recall", f"{metrics_df['Recall'].iloc[0]*100:.2f}%")
            with col4:
                st.metric("F1-Score", f"{metrics_df['F1-score'].iloc[0]*100:.2f}%")
            with col5:
                st.metric("AUC-ROC", f"{metrics_df['AUC'].iloc[0]*100:.2f}%")
            
            # Display ROC curve
            st.subheader("ROC Curve")
            try:
                from PIL import Image
                roc_image = Image.open('outputs/roc_curve.png')
                st.image(roc_image, caption='ROC Curve - Hybrid Ensemble Model', width=None)
            except:
                st.info("ROC curve image not found. Run project.py to generate it.")
            
            # Metrics explanation
            st.subheader("📖 Metrics Explanation")
            st.markdown("""
            - **Accuracy**: Overall correctness of predictions
            - **Precision**: Proportion of predicted frauds that are actually frauds
            - **Recall**: Proportion of actual frauds that are correctly identified
            - **F1-Score**: Harmonic mean of precision and recall
            - **AUC-ROC**: Area under the ROC curve (higher is better, max = 1.0)
            """)
            
        except FileNotFoundError:
            st.warning("⚠️ Performance metrics not found. Please run project.py first.")
    
    elif page == "About":
        st.header("ℹ️ About This System")
        
        st.markdown("""
        ### 🔒 Fraud Detection System
        
        This application uses a **Hybrid Ensemble Model** combining multiple deep learning approaches:
        
        #### 🧠 Models Used:
        1. **Artificial Neural Network (ANN)**: Deep feedforward network with dropout regularization
        2. **Temporal Drift Adaptation (TDA)**: GRU-based model for temporal pattern detection
        3. **Ensemble Meta-Model**: Logistic regression combining predictions from multiple models
        
        #### 📊 Features Analyzed:
        - Transaction Amount
        - Transaction Frequency
        - Transaction Duration
        - Merchant Type (retail, crypto, transfer, other)
        - Transaction Channel (online, ATM, branch)
        
        #### 🎯 How It Works:
        1. Input transaction details through the UI
        2. Preprocess and normalize the data
        3. Get predictions from multiple models
        4. Combine predictions using ensemble meta-model
        5. Display fraud probability and recommendation
        
        #### ⚠️ Important Notes:
        - This is a demonstration system using synthetic data
        - For production use, train on real transaction data
        - Always review high-risk transactions manually
        - Model performance may vary with different data distributions
        """)
        
        st.markdown("---")
        st.markdown("**Built with:** Streamlit, PyTorch, Scikit-learn")

if __name__ == "__main__":
    main()

