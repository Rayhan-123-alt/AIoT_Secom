# models/anomaly.py

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# =========================
# ATTENTION LAYER
# =========================
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (batch, seq_len, hidden)
        weights = torch.softmax(self.attn(x), dim=1)
        context = torch.sum(weights * x, dim=1)
        return context


# =========================
# LSTM AUTOENCODER
# =========================
class LSTMAutoEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()

        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True)
        self.attention = Attention(hidden_dim)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        enc_out, _ = self.encoder(x)

        context = self.attention(enc_out)  # (batch, hidden)
        context = context.unsqueeze(1).repeat(1, x.size(1), 1)

        dec_out, _ = self.decoder(context)

        out = self.output_layer(dec_out)
        return out


# =========================
# MAIN CLASS
# =========================
class AnomalyDetector:

    def __init__(self,
                 seq_len=30,
                 pca_dim=24,
                 hidden_dim=128,
                 lr=1e-3,
                 epochs=50,
                 threshold_sigma=2.0):  # BARU: adjustable threshold sigma

        self.seq_len = seq_len
        self.pca_dim = pca_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.threshold_sigma = threshold_sigma  # default 2 sigma (lebih longgar)

        self.scaler = StandardScaler()
        self.pca = None

        self.model = None
        self.threshold = None

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.buffer_seq = []
        self.max_buffer_size = seq_len * 10  # Maksimal buffer untuk efisiensi

    # =========================
    # PREPARE FEATURES
    # =========================
    def _prepare(self, df: pd.DataFrame):
        df = df.drop(columns=["row_id", "timestamp", "label"], errors="ignore")

        # numeric-only
        df = df.select_dtypes(include=["number"])

        # Same as FEATURE TRAINING
        if hasattr(self, "feature_names"):
            df = df.reindex(columns=self.feature_names, fill_value=0)

        return df.to_numpy(dtype=np.float32)

    # =========================
    # CREATE SEQUENCE
    # =========================
    def _create_sequences(self, X):
        if len(X) < self.seq_len:
            return np.array([])
        
        seqs = []
        for i in range(len(X) - self.seq_len + 1):
            seqs.append(X[i:i + self.seq_len])
        return np.array(seqs)

    # =========================
    # TRAIN
    # =========================
    def fit(self, df: pd.DataFrame):
        print("[ANOMALY] Training...")

        # SAVE FEATURE NAMES
        df_features = df.drop(columns=["row_id", "timestamp", "label"], errors="ignore")
        df_features = df_features.select_dtypes(include=["number"])

        self.feature_names = df_features.columns.tolist()

        # GET NUMPY AFTER CLEAN
        X = df_features.values
        n_samples, n_features = X.shape

        # Validasi minimum sample
        if n_samples < self.seq_len + 10:
            print(f"[ANOMALY] Warning: Only {n_samples} samples, need at least {self.seq_len + 10}")
            return

        self.pca_dim = min(self.pca_dim, n_samples - 1, n_features)
        self.pca_dim = max(self.pca_dim, 2)  # Minimal 2 komponen

        print(f"[ANOMALY] PCA dim: {self.pca_dim}")

        self.pca = PCA(n_components=self.pca_dim)

        self.input_dim = X.shape[1]

        # scaling
        X_scaled = self.scaler.fit_transform(X)

        # PCA
        X_pca = self.pca.fit_transform(X_scaled)

        # sequences
        seqs = self._create_sequences(X_pca)

        if len(seqs) == 0:
            print("[ANOMALY] Not enough data for sequence")
            return

        # ADD NOISE untuk robustness
        noise = np.random.normal(0, 0.005, seqs.shape)
        seqs_noisy = seqs + noise

        X_tensor = torch.tensor(seqs_noisy, dtype=torch.float32).to(self.device)
        target_tensor = torch.tensor(seqs, dtype=torch.float32).to(self.device)

        self.model = LSTMAutoEncoder(
            input_dim=self.pca_dim,
            hidden_dim=self.hidden_dim
        ).to(self.device)

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            recon = self.model(X_tensor)
            loss = criterion(recon, target_tensor)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 10 == 0:  # Print setiap 10 epoch
                print(f"[ANOMALY][Epoch {epoch+1}] Loss={loss.item():.6f}")

        # threshold calculation
        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_tensor).cpu().numpy()

        errors = np.mean((seqs - recon) ** 2, axis=(1, 2))

        if len(errors) == 0:
            print("[ANOMALY] Warning: No errors calculated")
            self.threshold = 1.0
        else:
            mean_err = np.mean(errors)
            std_err = np.std(errors)
            
            # Menggunakan threshold_sigma yang bisa diatur (default 2.0)
            self.threshold = mean_err + self.threshold_sigma * std_err
            print(f"[ANOMALY] Ready. Mean error: {mean_err:.6f}, Std: {std_err:.6f}")
            print(f"[ANALOMY] Threshold: {self.threshold:.6f} (sigma={self.threshold_sigma})")

        # Reset buffer setelah training
        self.buffer_seq = []

    # =========================
    # DETECT
    # =========================
    def detect(self, df: pd.DataFrame):
        if self.model is None:
            print("[ANOMALY] Model not trained yet")
            return None

        X = self._prepare(df)
        
        if len(X) == 0:
            return None

        try:
            X_scaled = self.scaler.transform(X)
            X_pca = self.pca.transform(X_scaled)
        except Exception as e:
            print(f"[ANOMALY] Transform error: {e}")
            return None

        # update buffer dengan batasan ukuran
        self.buffer_seq.extend(X_pca)
        if len(self.buffer_seq) > self.max_buffer_size:
            self.buffer_seq = self.buffer_seq[-self.max_buffer_size:]

        # sequence not enough
        if len(self.buffer_seq) < self.seq_len:
            return None

        # =========================
        # CREATE ALL SEQUENCE
        # =========================
        sequences = []
        for i in range(len(self.buffer_seq) - self.seq_len + 1):
            sequences.append(self.buffer_seq[i:i+self.seq_len])

        sequences = np.array(sequences)

        X_tensor = torch.tensor(sequences, dtype=torch.float32).to(self.device)

        # =========================
        # PREDICT ALL SEQUENCE
        # =========================
        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_tensor).cpu().numpy()

        # =========================
        # ESTIMATE ERROR / SEQUENCE
        # =========================
        errors = np.mean((sequences - recon) ** 2, axis=(1, 2))

        # =========================
        # GET THE LAST ERROR ACCORDING TO NEW ROW
        # =========================
        needed = len(df)
        
        if len(errors) >= needed:
            # Ambil error terbaru yang sesuai dengan jumlah row
            recent_errors = errors[-needed:]
        else:
            # Jika error kurang, gunakan interpolasi linear
            if len(errors) > 0:
                # Interpolasi untuk padding yang lebih smooth
                last_error = errors[-1]
                prev_error = errors[-2] if len(errors) >= 2 else last_error
                step = (last_error - prev_error) / needed if needed > 0 else 0
                
                pad_values = []
                for j in range(needed - len(errors)):
                    pad_values.append(last_error + step * (j + 1))
                recent_errors = np.concatenate([errors, pad_values])
            else:
                # Fallback jika tidak ada error sama sekali
                recent_errors = np.full(needed, self.threshold if self.threshold else 1.0)

        # Clamp errors ke range reasonable
        recent_errors = np.clip(recent_errors, 0, self.threshold * 2 if self.threshold else 10)
        
        labels = (recent_errors > self.threshold).astype(int)

        return {
            "labels": labels,
            "errors": recent_errors
        }

    def save(self, path="models/anomaly_model.pth"):
        import torch

        torch.save({
            "model_state": self.model.state_dict(),
            "scaler": self.scaler,
            "pca": self.pca,
            "threshold": self.threshold,
            "threshold_sigma": self.threshold_sigma,  # SAVE juga sigma
            "input_dim": self.input_dim,
            "feature_names": self.feature_names,
            "seq_len": self.seq_len,  # SAVE konfigurasi
            "hidden_dim": self.hidden_dim
        }, path)
        print(f"[ANOMALY] Model saved to {path}")

    def load(self, path="models/anomaly_model.pth"):
        import torch

        checkpoint = torch.load(path, weights_only=False)

        # LOAD PREPROCESSING
        self.scaler = checkpoint["scaler"]
        self.pca = checkpoint["pca"]
        self.threshold = checkpoint["threshold"]
        self.feature_names = checkpoint["feature_names"]
        
        # Load optional parameters
        if "threshold_sigma" in checkpoint:
            self.threshold_sigma = checkpoint["threshold_sigma"]
        if "seq_len" in checkpoint:
            self.seq_len = checkpoint["seq_len"]

        # GET DIM FROM PCA
        pca_dim = self.pca.n_components_

        # BUILD MODEL
        self.model = LSTMAutoEncoder(
            input_dim=pca_dim,
            hidden_dim=self.hidden_dim
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

        self.trained = True

        print(f"[ANOMALY] Model loaded with PCA dim: {pca_dim}, threshold: {self.threshold:.6f}")