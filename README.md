# 🔒 Fraud Detection System

A machine learning-based fraud detection system with a user-friendly web interface.

## Features

- **Hybrid Ensemble Model** combining:
  - Artificial Neural Network (ANN)
  - Temporal Drift Adaptation (TDA) with GRU
  - Meta-model ensemble fusion
- **Interactive Web UI** built with Streamlit
- **Real-time Predictions** with detailed risk analysis
- **Model Performance Dashboard** with metrics and visualizations

## Setup

1. **Create and activate virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train models (first time only):**
   ```bash
   python project.py
   ```
   This will:
   - Generate synthetic transaction data
   - Train all models (ANN, GNN, TDA)
   - Save models to `./models/` directory
   - Generate evaluation metrics and ROC curve

## Running the UI

1. **Activate virtual environment:**
   ```bash
   source venv/bin/activate
   ```

2. **Launch Streamlit app:**
   ```bash
   streamlit run app.py
   ```

3. **Open your browser:**
   The app will automatically open at `http://localhost:8501`

## Usage

### Transaction Prediction
1. Navigate to "Transaction Prediction" page
2. Enter transaction details:
   - Transaction Amount ($)
   - Transaction Frequency (per month)
   - Transaction Duration (hours)
   - Merchant Type (retail, crypto, transfer, other)
   - Transaction Channel (online, ATM, branch)
3. Click "🔍 Predict Fraud"
4. View results:
   - Fraud probability percentage
   - Risk level indicator
   - Model confidence breakdown
   - Visual charts

### Model Performance
- View evaluation metrics (Accuracy, Precision, Recall, F1-Score, AUC-ROC)
- See ROC curve visualization
- Understand metric definitions

## Project Structure

```
MiniProject/
├── project.py          # Main training script
├── app.py              # Streamlit UI application
├── requirements.txt    # Python dependencies
├── models/            # Saved trained models
│   ├── ann_model.pth
│   ├── tda_model.pth
│   ├── scaler.pkl
│   ├── meta_model.pkl
│   └── ...
├── outputs/           # Evaluation results
│   ├── roc_curve.png
│   └── evaluation_summary.csv
└── README.md          # This file
```

## Technologies Used

- **PyTorch**: Deep learning models
- **Scikit-learn**: Machine learning utilities
- **Streamlit**: Web UI framework
- **Pandas & NumPy**: Data processing
- **Matplotlib**: Visualizations

## Notes

- This system uses synthetic data for demonstration
- For production use, train on real transaction datasets
- Always review high-risk transactions manually
- Model performance may vary with different data distributions

## Troubleshooting

**Models not found error:**
- Run `python project.py` first to train and save models

**Port already in use:**
- Use `streamlit run app.py --server.port 8502` to use a different port

**Import errors:**
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

