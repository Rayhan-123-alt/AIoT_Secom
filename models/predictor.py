# models/predictor.py

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# =========================
# ATTENTION
# =========================
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        context = torch.sum(weights * x, dim=1)
        return context


# =========================
# LSTM + ATTENTION MODEL
# =========================
class LSTMPredictorModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()

        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.attention = Attention(hidden_dim)
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        context = self.attention(out)
        return self.fc(context)


# =========================
# MAIN CLASS
# =========================
class Predictor:

    def __init__(self,
                 seq_len=40,
                 pca_dim=24,
                 hidden_dim=128,
                 lr=1e-3,
                 epochs=50,
                 max_buffer_factor=3):  # BARU: buffer size factor

        self.seq_len = seq_len
        self.pca_dim = pca_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.max_buffer_factor = max_buffer_factor  # buffer = seq_len * factor

        self.scaler = StandardScaler()
        self.pca = None  # Inisialisasi nanti setelah fit
        self.pca_dim_actual = None

        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.buffer_seq = []
        self.max_buffer_size = seq_len * max_buffer_factor

        # Untuk tracking training
        self.trained = False

    # =========================
    # PREPARE
    # =========================
    def _prepare(self, df: pd.DataFrame):
        df = df.drop(columns=["row_id", "timestamp", "label"], errors="ignore")

        df = df.select_dtypes(include=["number"])
        df = df.astype(float)

        # ALIGN FEATURE WITH TRAINING
        if hasattr(self, "feature_names"):
            df = df.reindex(columns=self.feature_names, fill_value=0)

        return df.to_numpy(dtype=np.float32)

    # =========================
    # CREATE SEQUENCE
    # =========================
    def _create_sequences(self, X):
        seqs, targets = [], []

        for i in range(len(X) - self.seq_len):
            seqs.append(X[i:i + self.seq_len])
            targets.append(X[i + self.seq_len])

        return np.array(seqs), np.array(targets)

    # =========================
    # VALIDATE BEFORE PREDICT
    # =========================
    def _is_ready(self) -> bool:
        """Cek apakah model siap digunakan"""
        if self.model is None:
            return False
        if self.pca is None:
            return False
        if not hasattr(self, "feature_names"):
            return False
        return True

    # =========================
    # TRAIN
    # =========================
    def fit(self, df: pd.DataFrame):
        print("[PREDICTOR] Training...")

        # get numeric features
        df_features = df.drop(columns=["row_id", "timestamp", "label"], errors="ignore")
        df_features = df_features.select_dtypes(include=["number"])

        # save feature's name
        self.feature_names = df_features.columns.tolist()

        # convert to numpy
        X = df_features.values
        n_samples, n_features = X.shape

        # Validasi minimum sample
        min_samples = self.seq_len + 10
        if n_samples < min_samples:
            print(f"[PREDICTOR] Warning: Only {n_samples} samples, need at least {min_samples}")
            return

        self.input_dim = n_features

        # Adjust PCA dimension
        actual_pca_dim = min(self.pca_dim, n_samples - 1, n_features)
        actual_pca_dim = max(actual_pca_dim, 2)  # Minimal 2 komponen
        
        print(f"[PREDICTOR] PCA dim: {actual_pca_dim} (from {self.pca_dim})")
        self.pca_dim_actual = actual_pca_dim
        
        # Inisialisasi PCA dengan dimensi yang benar
        self.pca = PCA(n_components=actual_pca_dim)

        # scaling
        X_scaled = self.scaler.fit_transform(X)

        # PCA
        X_pca = self.pca.fit_transform(X_scaled)

        # sequences
        seqs, targets = self._create_sequences(X_pca)

        if len(seqs) == 0:
            print("[PREDICTOR] Not enough data for sequences")
            return

        X_tensor = torch.tensor(seqs, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(targets, dtype=torch.float32).to(self.device)

        self.model = LSTMPredictorModel(
            input_dim=actual_pca_dim,
            hidden_dim=self.hidden_dim
        ).to(self.device)

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            pred = self.model(X_tensor)
            loss = criterion(pred, y_tensor)
            loss.backward()
            optimizer.step()

            # Print setiap 10 epoch untuk mengurangi spam
            if (epoch + 1) % 10 == 0:
                print(f"[PREDICTOR][Epoch {epoch+1}/{self.epochs}] Loss={loss.item():.6f}")

        self.trained = True
        print(f"[PREDICTOR] Ready. Input dim: {self.input_dim}, PCA dim: {actual_pca_dim}")

    # =========================
    # PREDICT
    # =========================
    def predict(self, df: pd.DataFrame):
        """Predict next step untuk setiap row di df"""
        
        if not self._is_ready():
            print("[PREDICTOR] Model not ready yet")
            return None

        # =========================
        # PREPARE DATA
        # =========================
        X = self._prepare(df)
        
        if len(X) == 0:
            return None

        try:
            X_scaled = self.scaler.transform(X)
            X_pca = self.pca.transform(X_scaled)
        except Exception as e:
            print(f"[PREDICTOR] Transform error: {e}")
            return None

        # =========================
        # UPDATE BUFFER (dengan batasan ukuran)
        # =========================
        self.buffer_seq.extend(X_pca)
        
        # Batasi buffer size (lebih besar dari seq_len untuk sliding window)
        if len(self.buffer_seq) > self.max_buffer_size:
            self.buffer_seq = self.buffer_seq[-self.max_buffer_size:]

        # =========================
        # CEK KESIAPAN
        # =========================
        if len(self.buffer_seq) < self.seq_len:
            return None

        # =========================
        # PREDICT UNTUK SETIAP ROW DI DF
        # =========================
        predictions = []
        
        # Gunakan sliding window untuk setiap row
        for i in range(len(X)):
            # Hitung start index untuk window terakhir yang berisi row ke-i
            window_end = len(self.buffer_seq) - len(X) + i
            
            if window_end < self.seq_len:
                # Belum cukup data untuk row ini
                if len(predictions) > 0:
                    # Gunakan prediksi terakhir sebagai fallback
                    predictions.append(predictions[-1])
                else:
                    predictions.append(np.zeros(self.pca_dim_actual))
                continue
            
            # Ambil sequence terakhir sebelum row ini
            seq = self.buffer_seq[window_end - self.seq_len:window_end]
            seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(self.device)

            # =========================
            # PREDICT
            # =========================
            self.model.eval()
            with torch.no_grad():
                pred_pca = self.model(seq_tensor).cpu().numpy()[0]

            # =========================
            # INVERSE TRANSFORM
            # =========================
            try:
                p_scaled = self.pca.inverse_transform(pred_pca.reshape(1, -1))
                p_final = self.scaler.inverse_transform(p_scaled)[0]
                predictions.append(p_final)
            except Exception as e:
                print(f"[PREDICTOR] Inverse transform error: {e}")
                if len(predictions) > 0:
                    predictions.append(predictions[-1])
                else:
                    predictions.append(np.zeros(self.input_dim))

        # Konversi ke numpy array
        predictions = np.array(predictions)
        
        # Jika hanya 1 row, return 1D array untuk kompatibilitas
        if len(predictions) == 1:
            return predictions[0]
        
        return predictions

    def predict_single(self, df: pd.DataFrame):
        """Legacy method untuk kompatibilitas - hanya return prediksi pertama"""
        result = self.predict(df)
        if result is None:
            return None
        if result.ndim == 1:
            return result
        return result[0]  # Return prediksi untuk row pertama

    def save(self, path="models/predictor_model.pth"):
        import torch

        if self.model is None:
            print("[PREDICTOR] Nothing to save")
            return

        torch.save({
            "model_state": self.model.state_dict(),
            "scaler": self.scaler,
            "pca": self.pca,
            "seq_len": self.seq_len,
            "input_dim": self.input_dim,
            "feature_names": self.feature_names,
            "pca_dim_actual": self.pca_dim_actual,
            "hidden_dim": self.hidden_dim
        }, path)
        print(f"[PREDICTOR] Model saved to {path}")

    def load(self, path="models/predictor_model.pth"):
        import torch

        checkpoint = torch.load(path, weights_only=False)

        # LOAD PREPROCESSING
        self.scaler = checkpoint["scaler"]
        self.pca = checkpoint["pca"]
        self.seq_len = checkpoint["seq_len"]
        self.feature_names = checkpoint["feature_names"]
        
        # Load optional params
        if "hidden_dim" in checkpoint:
            self.hidden_dim = checkpoint["hidden_dim"]
        
        # GET DIM FROM PCA
        pca_dim = self.pca.n_components_
        self.pca_dim_actual = pca_dim

        # BUILD MODEL
        self.model = LSTMPredictorModel(
            input_dim=pca_dim,
            hidden_dim=self.hidden_dim
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.trained = True

        print(f"[PREDICTOR] Model loaded with PCA dim: {pca_dim}")


# =========================
# DEBUG / TEST
# =========================
if __name__ == "__main__":
    # Test code
    print("Predictor module loaded successfully")