# supabase_app/writer.py

import os
import time
import logging
from typing import Dict, Any, Optional
from queue import Queue, Empty, Full
from threading import Thread
from datetime import datetime

from dotenv import load_dotenv
from supabase import create_client, Client


# ============================================================
# LOGGING SETUP
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# Supress noisy HTTP logs
logging.getLogger("httpx").setLevel(logging.WARNING)


# ============================================================
# SUPABASE WRITER
# ============================================================

class SupabaseWriter:
    """
    Non-blocking Supabase writer with:
    - queue buffer
    - background worker
    - retry mechanism
    - batch insert (configurable)
    """

    def __init__(
        self,
        url: str,
        key: str,
        table: str = "secom_stream",
        max_retries: int = 3,
        retry_delay: float = 2.0,
        queue_size: int = 10000,
        batch_size: int = 1,
        batch_timeout: float = 1.0
    ) -> None:

        self.url = url
        self.key = key
        self.table = table

        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout

        self.queue: Queue = Queue(maxsize=queue_size)

        self.client: Optional[Client] = None
        self.worker_thread: Optional[Thread] = None
        self.running = False

        # Statistics
        self.stats = {
            "inserted": 0,
            "failed": 0,
            "dropped": 0,
            "queued": 0
        }

    # --------------------------------------------------------
    # INIT CONNECTION
    # --------------------------------------------------------

    def connect(self) -> None:
        """Initialize Supabase connection"""
        try:
            self.client = create_client(self.url, self.key)
            logging.info(f"[SUPABASE] Connected (table: {self.table})")
        except Exception as e:
            logging.error(f"[SUPABASE] Connection failed: {e}")
            raise

    # --------------------------------------------------------
    # PUBLIC INSERT (NON-BLOCKING)
    # --------------------------------------------------------

    def insert(self, payload: Dict[str, Any]) -> None:
        """Push data to queue (non-blocking)"""
        try:
            self.queue.put_nowait(payload)
            self.stats["queued"] += 1
        except Full:
            self.stats["dropped"] += 1
            logging.warning(f"[SUPABASE] Queue full, dropped (total: {self.stats['dropped']})")
        except Exception as e:
            logging.error(f"[SUPABASE] Queue error: {e}")

    # --------------------------------------------------------
    # BATCH INSERT WITH RETRY
    # --------------------------------------------------------

    def _batch_insert(self, batch: list) -> bool:
        """Insert multiple records with retry"""
        if not batch:
            return True

        # Clean internal fields
        clean_batch = []
        for data in batch:
            clean = {k: v for k, v in data.items() if not k.startswith("_")}
            clean_batch.append(clean)

        for attempt in range(self.max_retries):
            try:
                if self.client is None:
                    raise RuntimeError("Client not initialized")

                self.client.table(self.table).insert(clean_batch).execute()
                self.stats["inserted"] += len(batch)
                return True

            except Exception as e:
                logging.error(f"[SUPABASE] Insert failed (attempt {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)

        self.stats["failed"] += len(batch)
        logging.error(f"[SUPABASE] Failed after {self.max_retries} attempts")
        return False

    # --------------------------------------------------------
    # WORKER LOOP
    # --------------------------------------------------------

    def _worker(self) -> None:
        """Background worker thread"""
        logging.info("[SUPABASE] Worker started")
        
        batch = []
        last_flush = time.time()

        while self.running:
            try:
                # Get data with timeout
                try:
                    data = self.queue.get(timeout=1)
                    batch.append(data)
                    self.queue.task_done()
                except Empty:
                    pass

                # Flush conditions
                flush = False
                if len(batch) >= self.batch_size:
                    flush = True
                elif batch and (time.time() - last_flush) >= self.batch_timeout:
                    flush = True

                if flush:
                    self._batch_insert(batch)
                    batch = []
                    last_flush = time.time()

            except Exception as e:
                logging.error(f"[SUPABASE] Worker error: {e}")
                time.sleep(1)

        # Final flush on shutdown
        if batch:
            self._batch_insert(batch)

        logging.info("[SUPABASE] Worker stopped")

    # --------------------------------------------------------
    # START/STOP
    # --------------------------------------------------------

    def start(self) -> None:
        """Start background worker"""
        if self.client is None:
            raise RuntimeError("Call connect() first")

        if self.running:
            return

        self.running = True
        self.worker_thread = Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        logging.info("[SUPABASE] Writer started")

    def stop(self) -> None:
        """Stop background worker gracefully"""
        logging.info("[SUPABASE] Stopping writer...")
        logging.info(f"[SUPABASE] Stats: inserted={self.stats['inserted']}, failed={self.stats['failed']}, dropped={self.stats['dropped']}")
        
        self.running = False
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=5)
        
        logging.info("[SUPABASE] Writer stopped")

    # --------------------------------------------------------
    # TRANSFORM PAYLOAD
    # --------------------------------------------------------

    @staticmethod
    def transform(payload: Dict[str, Any]) -> Dict[str, Any]:
        """Transform MQTT payload to Supabase row"""
        features = payload.get("features", {})
        row_id = features.get("row_id") if isinstance(features, dict) else None

        result = {
            "timestamp": payload.get("timestamp"),
            "features": features,
            "label": payload.get("label"),
        }

        if row_id is not None:
            result["row_id"] = row_id

        return result


# ============================================================
# FACTORY FUNCTION
# ============================================================

def init_supabase_writer(
    batch_size: int = 1,
    batch_timeout: float = 1.0
) -> SupabaseWriter:
    """Initialize and start Supabase writer"""
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("SUPABASE_URL and SUPABASE_KEY required")

    writer = SupabaseWriter(
        url=url,
        key=key,
        batch_size=batch_size,
        batch_timeout=batch_timeout
    )

    writer.connect()
    writer.start()

    return writer


# ============================================================
# MAIN (TEST)
# ============================================================

if __name__ == "__main__":
    print("=" * 40)
    print("Testing Supabase Writer")
    print("=" * 40)

    writer = init_supabase_writer()

    test_payload = {
        "timestamp": "2026-05-09T12:00:00Z",
        "features": {"test": 123, "row_id": 9999},
        "label": 0
    }

    print("\n[TEST] Inserting test data...")
    writer.insert(writer.transform(test_payload))

    time.sleep(2)
    writer.stop()
    print("[TEST] Done")