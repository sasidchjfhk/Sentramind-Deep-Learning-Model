import pickle
import pandas as pd
import torch
from malware_detector import create_model

# Load preprocessor snapshot
with open('models/preprocessor.pkl', 'rb') as f:
    snap = pickle.load(f)
scaler = snap['scaler']
feature_names = snap['feature_names']
class_names = list(snap['class_names'])

# Load input CSV and prepare features
df = pd.read_csv('Obfuscated-MalMem2022.csv')
drop_cols = [c for c in ['Filename','Class','Category','label'] if c in df.columns]
X_df = df.drop(columns=drop_cols, errors='ignore').apply(pd.to_numeric, errors='coerce')
X_df = X_df.reindex(columns=feature_names, fill_value=0.0).fillna(0.0)

# Scale and tensor
X_scaled = scaler.transform(X_df.values)
X_tensor = torch.FloatTensor(X_scaled)

# Recreate model with same architecture flags used in training
model = create_model(
    input_dim=X_scaled.shape[1],
    num_classes=len(class_names),
    model_type='single',
    hidden_dims=[512, 256, 128],
    dropout_rate=0.3,
    use_attention=True,
    use_batch_norm=True
)
ckpt = torch.load('models/best_model.pth', map_location='cpu')
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

with torch.no_grad():
    probs = torch.softmax(model(X_tensor), dim=1).numpy()
    preds = probs.argmax(axis=1)
pred_labels = [class_names[i] for i in preds]