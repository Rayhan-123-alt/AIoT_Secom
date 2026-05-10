# influx/writer.py

import os
import time
import threading
import datetime
from typing import Optional, Dict, Any, List
from queue import Queue, Empty

from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from dotenv import load_dotenv

load_dotenv()


class InfluxWriter:
    """Thread-safe InfluxDB writer dengan buffering"""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.url = os.getenv("INFLUX_URL", "http://localhost:8086")
        self.token = os.getenv("INFLUX_TOKEN")
        self.org = os.getenv("INFLUX_ORG", "aiot")
        self.bucket = os.getenv("INFLUX_BUCKET", "secom_metrics")
        self.enabled = os.getenv("INFLUX_ENABLED", "true").lower() == "true"

        self.queue: Queue = Queue(maxsize=5000)
        self._running = False
        self._worker_thread = None
        self.client = None
        self.write_api = None

        self._initialized = True

        if self.enabled and self.token:
            self._connect()
            self._start_worker()

    def _connect(self) -> bool:
        try:
            self.client = InfluxDBClient(
                url=self.url,
                token=self.token,
                org=self.org
            )
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            print(f"[INFLUX] Connected to {self.url}")
            return True
        except Exception as e:
            print(f"[INFLUX] Connection failed: {e}")
            self.enabled = False
            return False

    def _start_worker(self):
        self._running = True
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def _worker_loop(self):
        batch = []
        last_flush = time.time()

        while self._running:
            try:
                point = self.queue.get(timeout=1)
                batch.append(point)

                if len(batch) >= 100 or (time.time() - last_flush) >= 5:
                    self._flush_batch(batch)
                    batch = []
                    last_flush = time.time()
            except Empty:
                if batch:
                    self._flush_batch(batch)
                    batch = []
                    last_flush = time.time()
                continue
            except Exception as e:
                print(f"[INFLUX] Worker error: {e}")

    def _flush_batch(self, batch: List[Point]):
        if not self.enabled or not self.write_api:
            return
        try:
            self.write_api.write(bucket=self.bucket, org=self.org, record=batch)
        except Exception as e:
            print(f"[INFLUX] Batch write failed: {e}")

    def write_point(self, point: Point):
        if not self.enabled:
            return
        try:
            self.queue.put(point, timeout=0.1)
        except Exception:
            pass

    # influx/writer.py - tambahkan validasi di awal write_prediction()
    def write_prediction(self,
                    timestamp: str,
                    anomaly: bool,
                    error: float,
                    health: float,
                    prediction: Optional[List[float]] = None,
                    row_id: Optional[int] = None):
    
        print(f"[INFLUX DEBUG] write_prediction DIPANGGIL!")
        
        if not self.enabled:
            print(f"[INFLUX DEBUG] SKIP: disabled")
            return

        try:
            # Parse timestamp
            if 'T' in timestamp:
                ts = datetime.datetime.fromisoformat(timestamp)
            else:
                ts = datetime.datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
        except:
            ts = datetime.datetime.now()

        print(f"[INFLUX DEBUG] Membuat point untuk waktu: {ts}")  # <== TAMBAHKAN INI
        
        # Buat point
        point = Point("secom_predictions") \
            .time(ts) \
            .tag("source", "aiot_pipeline") \
            .field("anomaly", 1 if anomaly else 0) \
            .field("error", float(error)) \
            .field("health", float(health))

        # Tambahkan prediksi
        if prediction:
            for i, val in enumerate(prediction[:5]):
                point = point.field(f"pred_{i+1}", float(val))
            print(f"[INFLUX DEBUG] Prediksi ditambahkan: {prediction[:5]}")  # <== TAMBAHKAN INI
        else:
            for i in range(5):
                point = point.field(f"pred_{i+1}", 0.0)
            print(f"[INFLUX DEBUG] Prediksi KOSONG, pakai default 0")  # <== TAMBAHKAN INI

        if row_id is not None:
            point = point.tag("row_id", str(row_id))

        print(f"[INFLUX DEBUG] Memanggil write_point...")  # <== TAMBAHKAN INI
        self.write_point(point)
        print(f"[INFLUX] ✅ Data written: row_id={row_id}, health={health:.2f}")

    def close(self):
        """Tutup koneksi InfluxDB dan flush data yang tersisa"""
        print("[INFLUX] Menutup writer dan mem-flush data tersisa...")
        
        # 1. Hentikan worker loop
        self._running = False
        
        # 2. Tunggu worker thread selesai (dengan timeout)
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=10)
        
        # 3. Flush sisa data di queue
        remaining_points = []
        while not self.queue.empty():
            try:
                remaining_points.append(self.queue.get_nowait())
            except Empty:
                break
        
        if remaining_points:
            print(f"[INFLUX] Mem-flush {len(remaining_points)} data tersisa...")
            self._flush_batch(remaining_points)
        
        # 4. Tutup write_api
        if self.write_api:
            try:
                self.write_api.close()
            except:
                pass
        
        # 5. Tutup client
        if self.client:
            try:
                self.client.close()
            except:
                pass
        
        print("[INFLUX] Writer ditutup")

_writer = None


def get_writer() -> InfluxWriter:
    global _writer
    if _writer is None:
        _writer = InfluxWriter()
    return _writer


def write_to_influx(timestamp: str,
                    anomaly: bool,
                    error: float,
                    health: float,
                    prediction=None,
                    row_id: int = None):
    
    writer = get_writer()

    # =========================
    # 🔥 VALIDASI KETAT
    # =========================
    
    # 1. Cek prediction harus ada
    if prediction is None:
        print(f"[INFLUX] SKIP: prediction is None for row_id={row_id}")
        return
    
    # Extract prediction values
    pred_list = None
    if hasattr(prediction, 'tolist'):
        pred_list = prediction.tolist()
    elif isinstance(prediction, (list, tuple)):
        pred_list = list(prediction)
    elif isinstance(prediction, (int, float)):
        pred_list = [prediction]
    elif hasattr(prediction, '__len__') and len(prediction) > 0:
        pred_list = prediction[:5] if len(prediction) > 5 else list(prediction)
    
    # 2. Validasi panjang minimal 5
    if not pred_list or len(pred_list) < 5:
        print(f"[INFLUX] SKIP: prediction incomplete (got {len(pred_list) if pred_list else 0}/5) for row_id={row_id}")
        return
    
    # 3. 🔥 BARU: Validasi tidak boleh semua 0 atau nilai wajar
    all_zero = True
    for i, val in enumerate(pred_list[:5]):
        # Cek None atau NaN
        if val is None:
            print(f"[INFLUX] SKIP: pred_{i+1} is None for row_id={row_id}")
            return
        if isinstance(val, float) and (val != val):
            print(f"[INFLUX] SKIP: pred_{i+1} is NaN for row_id={row_id}")
            return
        
        # Cek nilai 0 (masih dianggap valid, tapi kita catat)
        if val != 0:
            all_zero = False
    
    # 🔥 TOLAK jika semua prediksi bernilai 0
    if all_zero:
        print(f"[INFLUX] SKIP: all predictions are ZERO for row_id={row_id} (model not ready?)")
        return
    
    # 4. Validasi error tidak NaN
    if error is None or (isinstance(error, float) and error != error):
        print(f"[INFLUX] SKIP: error is NaN for row_id={row_id}")
        return
    
    # 5. Validasi health tidak NaN
    if health is None or (isinstance(health, float) and health != health):
        print(f"[INFLUX] SKIP: health is NaN for row_id={row_id}")
        return
    
    # =========================
    # DATA VALID, LANJUTKAN
    # =========================
    
    writer.write_prediction(
        timestamp=timestamp,
        anomaly=anomaly,
        error=error,
        health=health,
        prediction=pred_list,
        row_id=row_id
    )


def close_influx():
    global _writer
    if _writer:
        _writer.close()
        _writer = None


import atexit
atexit.register(close_influx)