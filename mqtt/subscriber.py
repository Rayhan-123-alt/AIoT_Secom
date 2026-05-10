# mqtt/subscriber.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import os
import signal
import sys
from typing import Dict, Any, Optional

import paho.mqtt.client as mqtt
from dotenv import load_dotenv

from supabase_app.writer import init_supabase_writer, SupabaseWriter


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


# ============================================================
# MQTT CONNECTION
# ============================================================

def connect_mqtt(config: Dict[str, Any]) -> mqtt.Client:
    """Connect to MQTT broker and set on_connect callback"""
    client = mqtt.Client()
    client.tls_set()

    if config.get("username") and config.get("password"):
        client.username_pw_set(config["username"], config["password"])

    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print(f"[MQTT] Connected to {config['broker']}:{config['port']}")

            topic = config.get("topic")
            if topic:
                client.subscribe(topic, qos=1)
                print(f"[MQTT] Subscribed to topic: {topic}")
            else:
                print("[MQTT] Warning: No topic configured")
        else:
            print(f"[MQTT] Connection failed (rc={rc})")

    client.on_connect = on_connect
    return client


# ============================================================
# MESSAGE HANDLER
# ============================================================

def on_message_factory(writer: SupabaseWriter):
    """Create message handler with injected SupabaseWriter"""
    
    message_count = 0

    def on_message(client, userdata, msg):
        nonlocal message_count
        message_count += 1

        try:
            payload_str = msg.payload.decode(errors="ignore")
            payload = json.loads(payload_str)

            timestamp = payload.get("timestamp")
            features = payload.get("features") or {}
            label = payload.get("label")

            print(f"\n[RECEIVED] #{message_count}")
            print(f"  Topic   : {msg.topic}")
            print(f"  Timestamp: {timestamp}")
            print(f"  Features : {len(features)} fields")
            print(f"  Label    : {label}")

            # Transform and insert to Supabase (non-blocking)
            data = writer.transform(payload)
            writer.insert(data)
            print(f"  Status   : Queued to Supabase")

        except json.JSONDecodeError as e:
            print(f"[ERROR] Invalid JSON: {e}")
        except Exception as e:
            print(f"[ERROR] Failed to process message: {e}")

    return on_message


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    print("=" * 50)
    print("MQTT SUBSCRIBER")
    print("=" * 50)

    # Load configuration
    config = load_env()

    # Initialize Supabase writer
    print("\n[INIT] Connecting to Supabase...")
    writer = init_supabase_writer()
    print("[INIT] Supabase writer ready")

    # Connect to MQTT
    print("[INIT] Connecting to MQTT broker...")
    client = connect_mqtt(config)
    client.on_message = on_message_factory(writer)

    if not config.get("broker"):
        raise ValueError("MQTT_BROKER not set in environment")

    client.connect(config["broker"], config["port"])

    print("\n[RUNNING] Subscriber is active")
    print(f"[RUNNING] Press Ctrl+C to stop\n")

    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\n[SHUTDOWN] Stopping subscriber...")
        writer.stop()
        client.disconnect()
        print("[SHUTDOWN] Done")


if __name__ == "__main__":
    main()