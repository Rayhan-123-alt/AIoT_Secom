# services/pipeline.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any
from collections import deque
import warnings
warnings.filterwarnings("ignore")

from models.collect import stream_data
from models.anomaly import AnomalyDetector
from models.predictor import Predictor

try:
    from influx.writer import write_to_influx
    INFLUX_AVAILABLE = True
    print("[PIPELINE] InfluxDB writer loaded")
except ImportError as e:
    INFLUX_AVAILABLE = False
    print(f"[PIPELINE] InfluxDB writer not available: {e}")
except Exception as e:
    INFLUX_AVAILABLE = False
    print(f"[PIPELINE] InfluxDB init error: {e}")


class Pipeline:

    def __init__(self,
                 warmup_anomaly=200,
                 warmup_predictor=500,
                 retrain_interval=500,
                 buffer_size=5000,
                 health_decay=0.95,
                 error_smoothing_window=50):

        import os
        os.makedirs("models", exist_ok=True)

        self.warmup_anomaly = warmup_anomaly
        self.warmup_predictor = warmup_predictor
        self.retrain_interval = retrain_interval
        self.buffer_size = buffer_size
        self.health_decay = health_decay
        self.error_smoothing_window = error_smoothing_window

        self.buffer = []
        self.total_seen = 0

        # history for analytics - menggunakan deque untuk efisiensi
        self.error_history = deque(maxlen=1000)
        self.health_history = deque(maxlen=1000)
        self.smoothed_errors = deque(maxlen=1000)

        # Metrics untuk monitoring
        self.metrics = {
            'anomaly_count': 0,
            'total_processed': 0,
            'avg_health': 0.5,
            'last_anomaly_timestamp': None
        }

        # Models
        self.anomaly = AnomalyDetector()
        self.predictor = Predictor()

        # Status flags
        self.anomaly_ready = False
        self.predictor_ready = False
        self.anomaly_trained = False
        self.predictor_trained = False

        # LOAD ANOMALY MODEL
        if os.path.exists("models/anomaly_model.pth"):
            print("[PIPELINE] Loading anomaly model...")
            try:
                self.anomaly.load()
                self.anomaly_ready = True
                self.anomaly_trained = True
                print("[PIPELINE] Anomaly model loaded")
            except Exception as e:
                print("[PIPELINE] Failed to load anomaly model:", e)
                self.anomaly_ready = False
                self.anomaly_trained = False
        else:
            self.anomaly_ready = False

        # LOAD PREDICTOR MODEL
        if os.path.exists("models/predictor_model.pth"):
            print("[PIPELINE] Loading predictor model...")
            try:
                self.predictor.load()
                self.predictor_ready = True
                self.predictor_trained = True
                print("[PIPELINE] Predictor model loaded")
            except Exception as e:
                print("[PIPELINE] Failed to load predictor model:", e)
                self.predictor_ready = False
                self.predictor_trained = False
        else:
            self.predictor_ready = False

    def _update_buffer(self, df: pd.DataFrame):
        """Tambahkan data ke buffer - copy untuk hindari referensi"""
        # Deep copy untuk hindari side effect
        self.buffer.append(df.copy(deep=True))

        # limit buffer
        if len(self.buffer) > self.buffer_size:
            self.buffer.pop(0)

    def _exponential_smoothing(self, errors: List[float]) -> List[float]:
        """Exponential smoothing untuk mengurangi noise error"""
        if not errors:
            return errors
        
        smoothed = []
        alpha = 0.3  # smoothing factor
        
        for i, err in enumerate(errors):
            if i == 0:
                smoothed.append(err)
            else:
                smoothed.append(alpha * err + (1 - alpha) * smoothed[-1])
        
        return smoothed

    def _compute_adaptive_threshold(self) -> float:
        """Hitung threshold adaptif berdasarkan error history"""
        if len(self.error_history) < self.error_smoothing_window:
            return getattr(self.anomaly, 'threshold', 5.0)
        
        recent_errors = list(self.error_history)[-self.error_smoothing_window:]
        mean_err = np.mean(recent_errors)
        std_err = np.std(recent_errors)
        
        # Adaptive threshold = mean + 2*std (statistical approach)
        adaptive_thresh = mean_err + 2 * std_err
        
        # Clamp to reasonable range
        base_thresh = getattr(self.anomaly, 'threshold', 5.0)
        return max(base_thresh * 0.5, min(adaptive_thresh, base_thresh * 1.5))

    def _compute_health_scores(self, errors: np.ndarray) -> List[float]:
        """
        Hitung health score dengan pendekatan yang lebih stabil.
        Menggunakan kombinasi exponential decay + rolling baseline.
        """
        health_scores = []
        
        # first phase → not enough data
        if len(self.error_history) < 30:
            for _ in errors:
                health_scores.append(0.85)
            return health_scores

        # Get adaptive threshold
        adaptive_thresh = self._compute_adaptive_threshold()
        
        # Rolling baseline untuk normalisasi
        recent_errors = list(self.error_history)[-self.error_smoothing_window:]
        baseline_mean = np.mean(recent_errors)
        baseline_std = np.std(recent_errors) + 1e-6
        
        for err in errors:
            # Method 1: Exponential decay (original but with adaptive threshold)
            health_exp = np.exp(-err / adaptive_thresh)
            
            # Method 2: Z-score based (statistical approach)
            z_score = abs(err - baseline_mean) / baseline_std
            health_zscore = 1 / (1 + np.exp(z_score - 1.5))  # sigmoid
            
            # Kombinasi weighted (70% exponential, 30% z-score untuk stabilitas)
            health = 0.7 * health_exp + 0.3 * health_zscore
            
            # Apply decay smoothing dari health sebelumnya
            if self.health_history:
                prev_health = self.health_history[-1]
                health = self.health_decay * prev_health + (1 - self.health_decay) * health
            
            # Clamp ke range [0, 1]
            health = np.clip(health, 0.0, 1.0)
            health_scores.append(health)
        
        return health_scores

    def _get_health_label(self, h: float) -> str:
        """Label health score"""
        if h > 0.7:
            return "GOOD"
        elif h > 0.3:
            return "WARNING"
        else:
            return "CRITICAL"

    def _update_metrics(self, anomaly_label: bool, health: float, timestamp: str):
        """Update internal metrics"""
        self.metrics['total_processed'] += 1
        if anomaly_label:
            self.metrics['anomaly_count'] += 1
            self.metrics['last_anomaly_timestamp'] = timestamp
        
        # Exponential moving average for health
        self.metrics['avg_health'] = (0.95 * self.metrics['avg_health'] + 
                                       0.05 * health)

    def _print_debug_summary(self):
        """Print debug summary setiap 100 iterasi"""
        if self.total_seen % 100 == 0 and self.total_seen > 0:
            print(f"\n[DEBUG SUMMARY] Total: {self.total_seen} | "
                  f"Anomalies: {self.metrics['anomaly_count']} | "
                  f"Avg Health: {self.metrics['avg_health']:.2f} | "
                  f"Buffer: {len(self.buffer)}")

    def _train_models(self):
        """Train model saat warmup terpenuhi - OPTIMIZED"""
        
        # =========================
        # ANOMALY TRAIN
        # =========================
        if not self.anomaly_ready and len(self.buffer) >= self.warmup_anomaly:
            print("[PIPELINE] Training Anomaly Model...")

            try:
                # OPTIMIZATION: Gunakan sample untuk training besar
                df_all = pd.concat(self.buffer, ignore_index=True)
                
                # Jika data terlalu besar, sample untuk training
                if len(df_all) > 5000:
                    df_all = df_all.sample(n=5000, random_state=42)

                # HARD CLEAN
                df_all = df_all.drop(columns=["timestamp"], errors="ignore")
                df_all = df_all.select_dtypes(include=["number"])
                df_all = df_all.astype(float)
                
                # Handle missing values
                df_all = df_all.fillna(df_all.mean())

                self.anomaly.fit(df_all)

                # SAVE MODEL
                self.anomaly.save()

                self.anomaly_ready = True
                self.anomaly_trained = True
                
                # Reset error history after training
                self.error_history.clear()

                print("[PIPELINE] Anomaly model ready & saved")

            except Exception as e:
                print(f"[ERROR] Training anomaly failed: {e}")

        # =========================
        # PREDICTOR TRAIN
        # =========================
        if not self.predictor_ready and len(self.buffer) >= self.warmup_predictor:
            print("[PIPELINE] Training Predictor Model...")

            try:
                # OPTIMIZATION: Gunakan sample untuk training besar
                df_all = pd.concat(self.buffer, ignore_index=True)
                
                if len(df_all) > 5000:
                    df_all = df_all.sample(n=5000, random_state=42)

                self.predictor.fit(df_all)

                # SAVE MODEL
                self.predictor.save()

                self.predictor_ready = True
                self.predictor_trained = True

                print("[PIPELINE] Predictor model ready & saved")

            except Exception as e:
                print(f"[ERROR] Training predictor failed: {e}")

    def _retrain_models(self):
        """Retrain model dengan data terbaru - INCREMENTAL"""
        if len(self.buffer) == 0:
            return

        try:
            # Gunakan data dari buffer untuk retrain
            df = pd.concat(self.buffer[-500:], ignore_index=True)  # Last 500 samples

            df = df.drop(columns=["timestamp"], errors="ignore")
            df = df.select_dtypes(include=["number"])
            df = df.astype(float)

            if len(df) < 50:
                return

            print("[PIPELINE] Retraining Anomaly...")
            self.anomaly.fit(df)
            self.anomaly.save()

            print("[PIPELINE] Retraining Predictor...")
            self.predictor.fit(df)
            self.predictor.save()

            print("[PIPELINE] Retraining selesai")

        except Exception as e:
            print(f"[ERROR] Retraining failed: {e}")

    def run(self, poll_interval=1.0, verbose=True):
        """
        Main pipeline loop
        
        Args:
            poll_interval: Interval polling data (seconds)
            verbose: Print output atau tidak
        """
        print("=== START PIPELINE STREAMING ===")
        print(f"[CONFIG] Warmup anomaly: {self.warmup_anomaly}, predictor: {self.warmup_predictor}")
        print(f"[CONFIG] Buffer size: {self.buffer_size}, Health decay: {self.health_decay}\n")

        for df in stream_data(poll_interval=poll_interval):

            if df.empty:
                continue

            self.total_seen += 1

            # Update buffer
            self._update_buffer(df)

            # Train models if needed
            self._train_models()

            # Skip if not ready
            if not self.anomaly_ready:
                if verbose and self.total_seen % 50 == 0:
                    print(f"[PIPELINE] Warmup... ({len(self.buffer)}/{self.warmup_anomaly})")
                continue

            # =========================
            # ANOMALY DETECTION
            # =========================
            anomaly_result = self.anomaly.detect(df)

            if anomaly_result is None:
                if verbose:
                    print("[PIPELINE] Waiting for enough data...")
                continue

            errors = anomaly_result["errors"]
            labels = anomaly_result["labels"]
            
            # Apply exponential smoothing to errors
            smoothed_errors = self._exponential_smoothing(errors.tolist())
            
            # Save error history
            for err in smoothed_errors:
                self.error_history.append(err)

            # =========================
            # HEALTH SCORE (ENHANCED)
            # =========================
            health_scores = self._compute_health_scores(np.array(smoothed_errors))
            
            # Update health history
            for h in health_scores:
                self.health_history.append(h)

            # =========================
            # PREDICTION
            # =========================
            prediction_result = None
            if self.predictor_ready:
                try:
                    prediction_result = self.predictor.predict(df)
                except Exception as e:
                    if verbose:
                        print(f"[WARNING] Prediction failed: {e}")
                    prediction_result = None

            # =========================
            # OUTPUT (PRESERVED ORIGINAL FORMAT)
            # =========================
            for i in range(len(df)):
                from datetime import datetime

                ts = df.iloc[i].get("timestamp")

                if ts is None or ts == "-" or str(ts) == "nan":
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                anomaly_flag = labels[i]
                error = errors[i]
                health = health_scores[i]
                label = self._get_health_label(health)
                
                # Update metrics
                self._update_metrics(anomaly_flag, health, ts)

                if verbose:
                    print(f"\n[{ts}]")
                    print(f"ANOMALY: {'ANOMALY' if anomaly_flag else 'NORMAL'}")
                    print(f"ERROR: {error:.6f}")
                    print(f"HEALTH: {health:.2f} ({label})")

                    if prediction_result is not None:
                        # Handle prediction output format
                        if hasattr(prediction_result, 'shape') and len(prediction_result.shape) > 1:
                            if i < len(prediction_result):
                                print(f"PRED (first 5): {prediction_result[i][:5]}")
                            else:
                                print(f"PRED (first 5): {prediction_result[:5]}")
                        else:
                            print(f"PRED (first 5): {prediction_result[:5]}")
                
                # =========================
                # INFLUXDB WRITE
                # =========================
                if INFLUX_AVAILABLE:
                    try:
                        # Ambil row_id jika ada
                        row_id_val = None
                        if "row_id" in df.columns:
                            rid = df.iloc[i].get("row_id")
                            if rid is not None:
                                row_id_val = int(rid)
                        
                        # =========================
                        # 🔥 VALIDASI PREDICTION (Hanya kirim jika lengkap)
                        # =========================
                        pred_value = None
                        
                        if prediction_result is not None:
                            # Cek apakah prediction_result berbentuk 1D atau 2D
                            if hasattr(prediction_result, 'ndim'):
                                if prediction_result.ndim == 1:
                                    # Kasus 1D: langsung ambil 5 nilai pertama
                                    if len(prediction_result) >= 5:
                                        pred_value = prediction_result[:5]
                                    else:
                                        pred_value = None  # Tidak lengkap, skip
                                        
                                elif i < len(prediction_result):
                                    # Kasus 2D: ambil baris ke-i
                                    pred_val_row = prediction_result[i]
                                    if len(pred_val_row) >= 5:
                                        pred_value = pred_val_row[:5]
                                    else:
                                        pred_value = None  # Tidak lengkap, skip
                            
                            elif isinstance(prediction_result, (list, np.ndarray)):
                                # Fallback untuk list biasa
                                if len(prediction_result) >= 5:
                                    pred_value = prediction_result[:5]
                                else:
                                    pred_value = None
                        
                        # 🔥 PERBAIKAN: indentasi baris ini harus rata dengan if di atas
                        is_all_zero = False
                        if pred_value is not None:
                            is_all_zero = all(v == 0 for v in pred_value[:5])
                        
                        # =========================
                        # KIRIM HANYA JIKA PREDICTION LENGKAP (5 NILAI) DAN BUKAN SEMUA 0
                        # =========================
                        if pred_value is not None and len(pred_value) == 5 and not is_all_zero:
                            write_to_influx(
                                timestamp=ts,
                                anomaly=anomaly_flag,
                                error=float(error),
                                health=float(health),
                                prediction=pred_value,
                                row_id=row_id_val
                            )
                        # else: silent skip, data tidak masuk InfluxDB
                        
                    except Exception as e:
                        # Silent fail - tidak mengganggu pipeline
                        pass
            
            # Periodic debug summary (optional)
            if verbose and self.total_seen % 100 == 0:
                self._print_debug_summary()
            
            # Optional: Periodic retraining (disabled by default)
            # if self.total_seen % self.retrain_interval == 0 and self.total_seen > self.warmup_predictor:
            #     self._retrain_models()


if __name__ == "__main__":
    pipeline = Pipeline()
    pipeline.run()