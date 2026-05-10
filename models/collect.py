# models/collect.py

import os
import time
from typing import Dict, Any, Generator, Optional, Set

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client

# GLOBAL schema - tetap pakai untuk kompatibilitas
ALL_FEATURES = None
_SENT_ROW_IDS: Set[int] = set()  # Track row IDs yang sudah dikirim


def init_client() -> Client:
    """Inisialisasi client Supabase dari environment variables"""
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("Supabase credentials not set")

    return create_client(url, key)


def flatten_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten fitur JSON menjadi kolom biasa"""
    flat = {
        "row_id": row.get("row_id"),
        "timestamp": row.get("timestamp"),
        "label": row.get("label"),
    }

    features = row.get("features") or {}

    if isinstance(features, dict):
        for k, v in features.items():
            flat[k] = v

    return flat


def fetch_all() -> pd.DataFrame:
    """
    Ambil semua data dari Supabase sekaligus.
    Return: DataFrame sudah di-flatten, aligned, cleaned, dan sorted.
    """
    global ALL_FEATURES

    client = init_client()

    response = (
        client.table("secom_stream")
        .select("*")
        .limit(1000)
        .execute()
    )

    data = getattr(response, "data", []) or []
    rows = [flatten_row(r) for r in data]

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Timestamp parsing
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Handle NaN
    df = df.fillna(0)

    # DROP COLUMNS NON-NUMERIC EXCEPT TIMESTAMP
    non_numeric = df.select_dtypes(exclude=["number"]).columns.tolist()
    non_numeric = [c for c in non_numeric if c != "timestamp"]

    df = df.drop(columns=non_numeric, errors="ignore")

    # Feature alignment
    if ALL_FEATURES is None:
        ALL_FEATURES = sorted([
            col for col in df.columns
            if col not in ["timestamp"]
        ])

    timestamp_col = df["timestamp"] if "timestamp" in df.columns else None

    df = df.reindex(columns=ALL_FEATURES, fill_value=0)

    # GET BACK timestamp
    if timestamp_col is not None:
        df["timestamp"] = timestamp_col

    # Sorting
    if "row_id" in df.columns:
        df = df.sort_values("row_id")

    return df.reset_index(drop=True)


def _process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Process raw DataFrame menjadi format standar"""
    global ALL_FEATURES
    
    if df.empty:
        return df
    
    # Timestamp parsing
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    # Handle NaN
    df = df.fillna(0)

    # DROP NON-NUMERIC (kecuali timestamp)
    non_numeric = df.select_dtypes(exclude=["number"]).columns.tolist()
    non_numeric = [c for c in non_numeric if c != "timestamp"]
    df = df.drop(columns=non_numeric, errors="ignore")

    # FEATURE ALIGNMENT
    if ALL_FEATURES is None:
        ALL_FEATURES = sorted([
            col for col in df.columns
            if col != "timestamp"
        ])

    timestamp_col = df["timestamp"] if "timestamp" in df.columns else None

    df = df.reindex(columns=ALL_FEATURES, fill_value=0)

    if timestamp_col is not None:
        df["timestamp"] = timestamp_col
    
    return df


def get_latest_row_id(client) -> int:
    """Ambil row_id terbaru dari Supabase"""
    response = client.table("secom_stream").select("row_id").order("row_id", desc=True).limit(1).execute()
    data = getattr(response, "data", []) or []
    if data:
        return data[0].get("row_id", 0)
    return 0
    

def stream_data(poll_interval: float = 1.0, 
                batch_size: int = 15,
                start_from_latest: bool = True,  # ← tambah parameter ini
                verbose: bool = True) -> Generator[pd.DataFrame, None, None]:
    """
    Generator incremental polling dari Supabase.
    
    Args:
        poll_interval: Interval polling dalam detik
        batch_size: Maksimal rows per batch
        start_from_latest: Jika True, mulai dari data terbaru (skip historical)
        verbose: Print status atau tidak
    
    Yields:
        DataFrame berisi row baru (belum pernah di-yield sebelumnya)
    """
    global ALL_FEATURES, _SENT_ROW_IDS

    client = init_client()
    last_id: Optional[int] = None
    consecutive_empty = 0
    max_empty_before_sleep_increase = 5

    # =========================
    # 🔥 KRITICAL: Mulai dari data terbaru
    # =========================
    if start_from_latest:
        last_id = get_latest_row_id(client)
        if verbose:
            print(f"[STREAM] Starting from latest row_id: {last_id} (skipping historical data)")

    while True:
        try:
            # Build query
            query = client.table("secom_stream").select("*").order("row_id").limit(batch_size)

            if last_id is not None:
                query = query.gt("row_id", last_id)

            response = query.execute()
            data = getattr(response, "data", []) or []

            # Filter out rows that have already been sent
            new_data = [r for r in data if r.get("row_id") not in _SENT_ROW_IDS]

            if new_data:
                # Reset empty counter
                consecutive_empty = 0
                
                rows = [flatten_row(r) for r in new_data]
                df = pd.DataFrame(rows)

                if not df.empty:
                    # Process DataFrame
                    df = _process_dataframe(df)

                    # Update tracking
                    if "row_id" in df.columns:
                        new_ids = set(df["row_id"].tolist())
                        _SENT_ROW_IDS.update(new_ids)
                        last_id = max(new_ids) if new_ids else last_id
                        
                        # Optional: Cleanup old IDs to prevent memory bloat
                        if len(_SENT_ROW_IDS) > 10000:
                            # Keep only last 5000 IDs
                            _SENT_ROW_IDS = set(list(_SENT_ROW_IDS)[-5000:])

                    if verbose:
                        print(f"[STREAM] {len(df)} rows fetched (new)")

                    # YIELD NEW DATA
                    yield df
                else:
                    if verbose:
                        print("[STREAM] Empty DataFrame after processing")
            else:
                consecutive_empty += 1
                
                # Adaptive polling: jika sering kosong, kurangi frekuensi (opsional)
                current_interval = poll_interval
                if consecutive_empty > max_empty_before_sleep_increase:
                    current_interval = min(poll_interval * 2, 5.0)  # Max 5 detik
                else:
                    current_interval = poll_interval
                
                if verbose and consecutive_empty % 10 == 0:
                    print(f"[STREAM] No new data (empty x{consecutive_empty})")
                
                time.sleep(current_interval)
                continue

        except Exception as e:
            print(f"[ERROR] Streaming error: {e}")
            time.sleep(poll_interval * 2)  # Backoff on error
            continue

        time.sleep(poll_interval)


def stream_data_simple(poll_interval: float = 1.0) -> Generator[pd.DataFrame, None, None]:
    """
    Versi sederhana dari stream_data (original behavior tapi tanpa duplikasi).
    Hanya yield jika benar ada data baru.
    """
    global ALL_FEATURES, _SENT_ROW_IDS

    client = init_client()
    last_id = None

    while True:
        try:
            query = client.table("secom_stream").select("*").order("row_id").limit(15)

            if last_id is not None:
                query = query.gt("row_id", last_id)

            response = query.execute()
            data = getattr(response, "data", []) or []

            if data:
                # Cek apakah data benar-benar baru
                new_ids = [r.get("row_id") for r in data]
                if last_id is not None and all(rid <= last_id for rid in new_ids):
                    # Tidak ada data baru
                    time.sleep(poll_interval)
                    continue
                
                rows = [flatten_row(r) for r in data]
                df = pd.DataFrame(rows)

                if not df.empty:
                    df = _process_dataframe(df)

                    if "row_id" in df.columns:
                        last_id = df["row_id"].max()

                    print(f"[STREAM] {len(df)} rows fetched")
                    yield df

        except Exception as e:
            print(f"[ERROR] Streaming error: {e}")

        time.sleep(poll_interval)


# Untuk kompatibilitas dengan kode existing, stream_data tetap tersedia
# dengan perilaku yang lebih baik (tanpa duplikasi)


if __name__ == "__main__":
    print("=== Streaming data dari Supabase (CTRL+C untuk stop) ===")
    print("Mode: Enhanced (no duplicate rows)")

    try:
        for new_df in stream_data(poll_interval=1.0, verbose=True):
            for idx, row in new_df.iterrows():
                print(f"  Row ID: {row.get('row_id')}, Timestamp: {row.get('timestamp')}")
    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user")