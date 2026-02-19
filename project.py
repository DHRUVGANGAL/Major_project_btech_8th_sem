import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import networkx as nx
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==============================================
# 📦 1. Setup and Data Generation
# ==============================================
os.makedirs('outputs', exist_ok=True)
os.makedirs('models', exist_ok=True)
np.random.seed(42)

# Synthetic dataset generator
def generate_synthetic_data(n_samples=10000):
    data = pd.DataFrame({
        'amount': np.random.exponential(scale=2000, size=n_samples),
        'frequency': np.random.randint(1, 50, n_samples),
        'duration': np.random.uniform(0.1, 10, n_samples),
        'merchant_type': np.random.choice(['retail', 'crypto', 'transfer', 'other'], n_samples),
        'transaction_channel': np.random.choice(['online', 'atm', 'branch'], n_samples),
        'is_fraud': np.random.choice([0, 1], n_samples, p=[0.9, 0.1])
    })
    return data

data = generate_synthetic_data()
print("Data generated:", data.shape)

# ==============================================
# 🧹 2. Data Preprocessing
# ==============================================
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

# Handle categorical encoding
categorical_cols = ['merchant_type', 'transaction_channel']
data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

X = data.drop('is_fraud', axis=1)
y = data['is_fraud']
feature_columns = X.columns.tolist()

# Handle imbalance
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

# Normalize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_res)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_res, test_size=0.2, random_state=42)

# ==============================================
# 🧠 3. Artificial Neural Network (ANN)
# ==============================================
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

input_dim = X_train.shape[1]
model_ann = ANN(input_dim)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model_ann.parameters(), lr=0.001)

train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train.values)), batch_size=64, shuffle=True)

for epoch in range(10):
    model_ann.train()
    total_loss = 0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        preds = model_ann(xb).squeeze()
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}: Loss = {total_loss/len(train_loader):.4f}")

model_ann.eval()
with torch.no_grad():
    y_pred_ann = model_ann(torch.FloatTensor(X_test)).squeeze().numpy()
    y_pred_ann_label = (y_pred_ann > 0.5).astype(int)

# ==============================================
# 🌐 4. Graph Neural Network (Simplified)
# ==============================================
# Create synthetic transaction graph
G = nx.erdos_renyi_graph(200, 0.05, seed=42)
A = nx.to_numpy_array(G)
features = np.random.rand(200, X_train.shape[1])

class SimpleGCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(SimpleGCN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, A, X):
        H = F.relu(self.fc1(torch.matmul(A, X)))
        H = torch.sigmoid(self.fc2(torch.matmul(A, H)))
        return H

model_gnn = SimpleGCN(X_train.shape[1], 64, 1)
optimizer_gnn = torch.optim.Adam(model_gnn.parameters(), lr=0.001)

X_torch = torch.FloatTensor(features)
A_torch = torch.FloatTensor(A)
y_torch = torch.FloatTensor(np.random.choice([0, 1], 200, p=[0.8, 0.2]))

for epoch in range(10):
    optimizer_gnn.zero_grad()
    out = model_gnn(A_torch, X_torch).squeeze()
    loss = criterion(out, y_torch)
    loss.backward()
    optimizer_gnn.step()
    print(f"GNN Epoch {epoch+1}: Loss = {loss.item():.4f}")

# ==============================================
# 🕒 5. Temporal Drift Adaptation (TDA)
# ==============================================
class TDA(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(TDA, self).__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = torch.sigmoid(self.fc(out[:, -1, :]))
        return out

tda_model = TDA(input_dim, 64)
optimizer_tda = torch.optim.Adam(tda_model.parameters(), lr=0.001)

X_seq = torch.FloatTensor(X_train.reshape(X_train.shape[0], 1, X_train.shape[1]))
y_seq = torch.FloatTensor(y_train.values)

for epoch in range(5):
    optimizer_tda.zero_grad()
    preds = tda_model(X_seq).squeeze()
    loss = criterion(preds, y_seq)
    loss.backward()
    optimizer_tda.step()
    print(f"TDA Epoch {epoch+1}: Loss = {loss.item():.4f}")

# Generate TDA predictions for evaluation/ensemble
tda_model.eval()
with torch.no_grad():
    X_test_seq = torch.FloatTensor(X_test.reshape(X_test.shape[0], 1, X_test.shape[1]))
    y_pred_tda = tda_model(X_test_seq).squeeze().numpy()

# ==============================================
# 🔗 6. Ensemble Fusion
# ==============================================
stack_feature_3 = (y_pred_ann + y_pred_tda) / 2
stack_X = np.vstack([y_pred_ann, y_pred_tda, stack_feature_3]).T
meta_model = LogisticRegression()
meta_model.fit(stack_X, y_test)
y_pred_final = meta_model.predict_proba(stack_X)[:, 1]
y_pred_label = (y_pred_final > 0.5).astype(int)

# ==============================================
# 📊 7. Evaluation
# ==============================================
metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_label),
    'Precision': precision_score(y_test, y_pred_label),
    'Recall': recall_score(y_test, y_pred_label),
    'F1-score': f1_score(y_test, y_pred_label),
    'AUC': roc_auc_score(y_test, y_pred_final)
}

print("\nEvaluation Metrics:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

fpr, tpr, _ = roc_curve(y_test, y_pred_final)
plt.figure()
plt.plot(fpr, tpr, label=f"Hybrid Ensemble (AUC={metrics['AUC']:.2f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig('outputs/roc_curve.png')
plt.close()

pd.DataFrame([metrics]).to_csv('outputs/evaluation_summary.csv', index=False)

# Save models and preprocessor for UI
import pickle
torch.save(model_ann.state_dict(), 'models/ann_model.pth')
torch.save(tda_model.state_dict(), 'models/tda_model.pth')
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('models/meta_model.pkl', 'wb') as f:
    pickle.dump(meta_model, f)
with open('models/input_dim.pkl', 'wb') as f:
    pickle.dump(input_dim, f)
with open('models/categorical_cols.pkl', 'wb') as f:
    pickle.dump(categorical_cols, f)
with open('models/feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

print("\n✅ Results saved in ./outputs/")
print("✅ Models saved in ./models/")
# ==============================================