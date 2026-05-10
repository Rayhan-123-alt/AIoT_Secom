# mqtt/publisher.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import time
import signal
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

import pandas as pd
import paho.mqtt.client as mqtt
from dotenv import load_dotenv
import os


# ============================================================
# CONFIGURATION
# ============================================================

def load_env() -> Dict[str, Any]:
    """Load environment variables from .env"""
    load_dotenv()

    broker = os.getenv("MQTT_BROKER")
    topic = os.getenv("MQTT_TOPIC")
    username = os.getenv("MQTT_USERNAME")
    password = os.getenv("MQTT_PASSWORD")

    try:
        port = int(os.getenv("MQTT_PORT", 1883))
    except (TypeError, ValueError):
        port = 1883

    return {
        "broker": broker,
        "port": port,
        "topic": topic,
        "username": username,
        "password": password,
    }


def load_stream_data() -> Optional[pd.DataFrame]:
    """Load streaming data from CSV file"""
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "streaming_simulation" / "secom_stream.csv"

    print(f"[DATA] Loading from {data_path}")

    if not data_path.exists():
        print(f"[ERROR] File not found: {data_path}")
        return None

    df = pd.read_csv(data_path)
    print(f"[DATA] Loaded {len(df)} rows")
    return df


def build_payload(row: pd.Series) -> Dict[str, Any]:
    """Build MQTT payload from data row"""
    features = row.drop("label", errors="ignore").to_dict()

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "features": features,
        "label": row.get("label"),
    }


# ============================================================
# MQTT CONNECTION
# ============================================================

def connect_mqtt(config: Dict[str, Any]) -> Optional[mqtt.Client]:
    """Connect to MQTT broker"""
    client = mqtt.Client()
    client.tls_set()

    if config.get("username") and config.get("password"):
        client.username_pw_set(config["username"], config["password"])

    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print(f"[MQTT] Connected to {config['broker']}:{config['port']}")
        else:
            print(f"[MQTT] Connection failed (rc={rc})")

    def on_disconnect(client, userdata, rc):
        print(f"[MQTT] Disconnected (rc={rc})")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect

    try:
        client.connect(config["broker"], config["port"])
        client.loop_start()
        return client
    except Exception as e:
        print(f"[ERROR] Connection failed: {e}")
        return None


# ============================================================
# PUBLISHER
# ============================================================

def publish_stream(
    client: mqtt.Client,
    df: pd.DataFrame,
    topic: str,
    delay: float = 1.0
) -> None:
    """Publish data stream to MQTT broker"""
    total = len(df)
    sent = 0

    print(f"\n[PUBLISH] Starting stream to '{topic}'")
    print(f"[PUBLISH] Delay: {delay}s, Total: {total} messages\n")

    for idx, row in df.iterrows():
        payload = build_payload(row)
        result = client.publish(topic, json.dumps(payload), qos=1)

        if result[0] == mqtt.MQTT_ERR_SUCCESS:
            sent += 1
            print(f"[SENT] [{sent}/{total}]")
        else:
            print(f"[ERROR] Failed to send")

        time.sleep(delay)

    print(f"\n[PUBLISH] Completed: {sent}/{total} messages sent")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("=" * 50)
    print("MQTT PUBLISHER")
    print("=" * 50)

    # Load configuration
    config = load_env()

    # Load data
    df = load_stream_data()
    if df is None:
        sys.exit(1)

    # Connect to MQTT
    print("\n[INIT] Connecting to MQTT broker...")
    client = connect_mqtt(config)
    if client is None:
        sys.exit(1)

    # Wait for connection
    time.sleep(1)

    # Publish stream
    topic = config.get("topic")
    if not topic:
        print("[ERROR] MQTT_TOPIC not configured")
        sys.exit(1)

    try:
        publish_stream(client, df, topic, delay=1.0)
    except KeyboardInterrupt:
        print("\n[STOP] Interrupted by user")
    finally:
        client.loop_stop()
        client.disconnect()
        print("[DONE] Publisher stopped")


if __name__ == "__main__":
    main()