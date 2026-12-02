# hybrid_kinematics_net.py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
import st_kinematics_cpp as st

# ============================================================================
# 1. FEATURE EXTRACTION (DISENTANGLING PARAMETER X AND PARAMETER Y)
# ============================================================================
def build_disentangled_dataset(correct_csv='Data_Correct.csv', incorrect_csv='Data_Incorrect.csv'):
    df_corr = pd.read_csv(correct_csv, header=None).values
    df_inc = pd.read_csv(incorrect_csv, header=None).values

    # Lower-body chain indices in UI-PRMD: Left Hip (48:51), Left Knee (51:54), Left Ankle (54:57)
    joints = [(48, 51), (51, 54), (54, 57)]
    
    # Gold-standard reference for SE(3) alignment
    refs = [np.mean([df_corr[i*117:(i+1)*117][s:e, :].T for i in range(10)], axis=0) for s, e in joints]

    X_spatial_list, Y_temporal_list, labels = [], [], []

    for label, mat in [(1, df_corr), (0, df_inc)]:
        num_ep = mat.shape[0] // 117
        for e in range(num_ep):
            ep_mat = mat[e*117 : (e+1)*117]
            
            spatial_feats = []
            for idx, (s, end) in enumerate(joints):
                raw_traj = ep_mat[s:end, :].T  # Shape: (T, 3)
                # Pass through C++ Adaptive EKF & SE(3) Alignment
                smooth_traj = st.STKinematicsEngine.apply_ekf(raw_traj, 0.016)
                aligned_traj = st.STKinematicsEngine.align_se3(smooth_traj, refs[idx])
                spatial_feats.append(aligned_traj)

            # Parameter Set X: Concatenated 3D Spatial Coordinates (T, 9)
            X_ep = np.hstack(spatial_feats)

            # Parameter Set Y: Temporal Dynamics (Velocities + Accelerations + Knee Angle)
            vel = np.gradient(X_ep, axis=0)          # (T, 9)
            acc = np.gradient(vel, axis=0)           # (T, 9)
            
            # Compute knee flexion angle over time
            v_thigh = spatial_feats[0] - spatial_feats[1]
            v_shin = spatial_feats[2] - spatial_feats[1]
            cos_ang = np.sum(v_thigh * v_shin, axis=1) / (
                np.linalg.norm(v_thigh, axis=1) * np.linalg.norm(v_shin, axis=1) + 1e-6
            )
            knee_angle = np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))[:, None] # (T, 1)
            
            Y_ep = np.hstack([vel, acc, knee_angle]) # Shape: (T, 19)

            X_spatial_list.append(X_ep)
            Y_temporal_list.append(Y_ep)
            labels.append(label)

    return np.array(X_spatial_list, dtype=np.float32), np.array(Y_temporal_list, dtype=np.float32), np.array(labels, dtype=np.float32)

class DualStreamDataset(Dataset):
    def __init__(self, X, Y, labels):
        self.X = torch.tensor(X)
        self.Y = torch.tensor(Y)
        self.labels = torch.tensor(labels).unsqueeze(1)

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.X[idx], self.Y[idx], self.labels[idx]

# ============================================================================
# 2. TWO INDEPENDENT NEURAL NETWORKS
# ============================================================================
class SpatialPostureNet(nn.Module):
    """Network A: 1D-CNN trained exclusively on Spatial Parameter Set X."""
    def __init__(self, in_channels=9, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, latent_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(latent_dim, 1)

    def extract_features(self, x):
        # x: (B, T, C) -> (B, C, T)
        return self.encoder(x.transpose(1, 2)).squeeze(-1)

    def forward(self, x):
        return self.classifier(self.extract_features(x))

class TemporalDynamicsNet(nn.Module):
    """Network B: Bi-GRU trained exclusively on Temporal Parameter Set Y."""
    def __init__(self, in_features=19, latent_dim=32):
        super().__init__()
        self.gru = nn.GRU(in_features, latent_dim // 2, num_layers=2, 
                          batch_first=True, bidirectional=True, dropout=0.2)
        self.classifier = nn.Linear(latent_dim, 1)

    def extract_features(self, y):
        out, _ = self.gru(y)
        return out.mean(dim=1) # Temporal global average pooling

    def forward(self, y):
        return self.classifier(self.extract_features(y))

# ============================================================================
# 3. HYBRID FUSION NETWORK (COLLECTS WEIGHTS OF BOTH)
# ============================================================================
class HybridBiomechanicalNet(nn.Module):
    """Loads pre-trained weights of Net A and Net B and tests X & Y jointly."""
    def __init__(self, spatial_net, temporal_net, latent_dim=32):
        super().__init__()
        self.spatial_net = spatial_net
        self.temporal_net = temporal_net

        # Freeze base weights so each branch preserves its specialized parameter knowledge
        for param in self.spatial_net.parameters(): param.requires_grad = False
        for param in self.temporal_net.parameters(): param.requires_grad = False

        # Learned Gated Fusion Head
        self.fusion = nn.Sequential(
            nn.Linear(latent_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )

    def forward(self, x, y):
        feat_x = self.spatial_net.extract_features(x)
        feat_y = self.temporal_net.extract_features(y)
        combined = torch.cat([feat_x, feat_y], dim=1)
        return self.fusion(combined)

# ============================================================================
# 4. INDEPENDENT TRAINING & HYBRID EVALUATION PIPELINE
# ============================================================================
def train_and_evaluate():
    print("[1/4] Extracting Disentangled Parameters X (Spatial) and Y (Temporal)...")
    X, Y, labels = build_disentangled_dataset()
    
    X_tr, X_te, Y_tr, Y_te, y_tr, y_te = train_test_split(X, Y, labels, test_size=0.25, random_state=42, stratify=labels)
    train_loader = DataLoader(DualStreamDataset(X_tr, Y_tr, y_tr), batch_size=16, shuffle=True)
    test_loader = DataLoader(DualStreamDataset(X_te, Y_te, y_te), batch_size=16, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()

    # --- Train Network A (Spatial X) ---
    print("[2/4] Training Network A (SpatialPostureNet) on Parameter X...")
    net_A = SpatialPostureNet()
    opt_A = torch.optim.Adam(net_A.parameters(), lr=1e-3)
    for epoch in range(40):
        net_A.train()
        for bx, _, bl in train_loader:
            opt_A.zero_grad()
            loss = criterion(net_A(bx), bl)
            loss.backward()
            opt_A.step()
    torch.save(net_A.state_dict(), "net_spatial_X.pt")

    # --- Train Network B (Temporal Y) ---
    print("[3/4] Training Network B (TemporalDynamicsNet) on Parameter Y...")
    net_B = TemporalDynamicsNet()
    opt_B = torch.optim.Adam(net_B.parameters(), lr=1e-3)
    for epoch in range(40):
        net_B.train()
        for _, by, bl in train_loader:
            opt_B.zero_grad()
            loss = criterion(net_B(by), bl)
            loss.backward()
            opt_B.step()
    torch.save(net_B.state_dict(), "net_temporal_Y.pt")

    # --- Load Weights into Hybrid Network & Train Fusion Head ---
    print("[4/4] Collecting Weights into HybridBiomechanicalNet & Testing Together...")
    loaded_A = SpatialPostureNet()
    loaded_A.load_state_dict(torch.load("net_spatial_X.pt", weights_only=True))
    
    loaded_B = TemporalDynamicsNet()
    loaded_B.load_state_dict(torch.load("net_temporal_Y.pt", weights_only=True))

    hybrid_net = HybridBiomechanicalNet(loaded_A, loaded_B)
    opt_H = torch.optim.Adam(hybrid_net.fusion.parameters(), lr=1e-3)
    for epoch in range(30):
        hybrid_net.train()
        for bx, by, bl in train_loader:
            opt_H.zero_grad()
            loss = criterion(hybrid_net(bx, by), bl)
            loss.backward()
            opt_H.step()
    torch.save(hybrid_net.state_dict(), "hybrid_fusion_net.pt")

    # --- Comparative Evaluation ---
    net_A.eval(); net_B.eval(); hybrid_net.eval()
    preds_A, preds_B, preds_H, truth = [], [], [], []
    with torch.no_grad():
        for bx, by, bl in test_loader:
            preds_A.extend(torch.sigmoid(net_A(bx)).numpy().flatten())
            preds_B.extend(torch.sigmoid(net_B(by)).numpy().flatten())
            preds_H.extend(torch.sigmoid(hybrid_net(bx, by)).numpy().flatten())
            truth.extend(bl.numpy().flatten())

    print("\n================ DUAL-STREAM HYBRID BENCHMARK ================")
    print(f"Network A (Spatial X Only)   | ROC-AUC: {roc_auc_score(truth, preds_A):.4f} | Acc: {accuracy_score(truth, np.array(preds_A)>0.5):.4f}")
    print(f"Network B (Temporal Y Only)  | ROC-AUC: {roc_auc_score(truth, preds_B):.4f} | Acc: {accuracy_score(truth, np.array(preds_B)>0.5):.4f}")
    print(f"Hybrid Network (X + Y Fused) | ROC-AUC: {roc_auc_score(truth, preds_H):.4f} | Acc: {accuracy_score(truth, np.array(preds_H)>0.5):.4f}")
    print("==============================================================")

if __name__ == "__main__":
    train_and_evaluate()