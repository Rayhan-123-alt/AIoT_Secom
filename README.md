# AIoT SECOM Pipeline

*Industrial IoT Anomaly Detection & Predictive Pipeline*

**End-to-end data pipeline for SECOM manufacturing sensor data with real-time anomaly detection and failure prediction.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![MQTT](https://img.shields.io/badge/MQTT-5.0-orange.svg)](https://mqtt.org/)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-3ECF8E.svg)](https://supabase.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.com/)
[![InfluxDB](https://img.shields.io/badge/InfluxDB-2.x-green.svg)](https://www.influxdata.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.68+-blue.svg)](https://fastapi.tiangolo.com/)

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Machine Learning Models](#machine-learning-models)
- [Inference Workflow](#inference-workflow)
- [Database Schema](#database-schema)
- [Getting Started](#getting-started)
- [API Documentation](#api-documentation)
- [License](#license)

## 🎯 Overview

AIoT SECOM Pipeline is an end-to-end industrial IoT data processing system that combines real-time data streaming, machine learning anomaly detection, and predictive analytics. The pipeline processes semiconductor manufacturing sensor data (SECOM dataset) through MQTT messaging, stores it in Supabase, performs LSTM-based anomaly detection and future prediction, then exposes insights through a RESTful API and time-series database.

## ✨ Key Features

- **Real-time Data Ingestion** - MQTT-based pub/sub architecture for streaming sensor data
- **Dual Database Architecture** - Time-series (InfluxDB) + Relational (Supabase/PostgreSQL)
- **RESTful API** - FastAPI endpoints with automatic OpenAPI documentation
- **Modular Pipeline** - Clean separation of concerns for maintainability
- **Data Versioning** - Raw, processed, and backup data management
- **Fault-tolerant Design** - Queue-based buffering, connection retries, graceful degradation

## 🏗️ System Architecture

<p align="center">
  <img src="assets/aiot_system_architecture.png" width="1000"/>
</p>

### Flow Description

**1. MQTT Publisher** streams preprocessed SECOM sensor data to the MQTT broker.

**2. MQTT Subscriber** consumes incoming MQTT messages and stores raw data into Supabase.

**3. Pipeline Service** continuously polls Supabase for new records and performs machine learning inference.

**4. InfluxDB Writer** stores prediction outputs, anomaly scores, and health metrics into InfluxDB.

**5. API Server** exposes REST API endpoints for querying predictions, metrics, and analytical results.

## 📁 Project Structure

```
AIoT_Secom/
├── api/                        # FastAPI REST endpoints
│   └── main.py
├── mqtt/                       # MQTT pub/sub clients
│   ├── publisher.py
│   └── subscriber.py
├── services/                   # Core pipeline service
│   └── pipeline.py
├── models/                     # ML models
│   ├── anomaly.py              # LSTM Autoencoder
│   ├── predictor.py            # LSTM Predictor
│   └── collect.py              # Supabase data streaming
├── influx/                     # InfluxDB integration
│   └── writer.py
├── supabase_app/               # Supabase client
│   └── writer.py
├── data/                       # Dataset & preprocessing
│   ├── cleaning.py
│   └── utils.py
│   └── raw/                    # Original SECOM Dataset
│   └── processed/              # Preprocessing Output Results
│   └── streaming_simulation/   # Output Dataset Shuffle for MQTT Streaming Simulation
│   └── backup_supabase/
└── requirements.txt
└── main.py                     # Orchestrator launcher
```

## 🧠 Machine Learning Models

### Anomaly Detector (`models/anomaly.py`)

| Component | Description |
|---|---|
| **Architecture** | LSTM Autoencoder with Attention Layer |
| **Input** | PCA-reduced features (24 components) |
| **Output** | Reconstruction error-based anomaly detection |
| **Threshold Strategy** | Adaptive threshold using `mean + 2σ` |
| **Configuration** | Configurable sigma sensitivity |

### Features

- Learns normal operational patterns from multivariate SECOM sensor data
- Uses reconstruction error to identify anomalous behavior
- Attention mechanism improves temporal feature representation
- Adaptive thresholding enables dynamic anomaly sensitivity

### Predictor (`models/predictor.py`)

| Component | Description |
|---|---|
| **Architecture** | LSTM + Attention + Fully Connected |
| **Sequence Length** | 40 time steps |
| **Output** | 5-step ahead feature forecasting |
| **Buffer Strategy** | Sliding window with bounded memory |

### Features

- Performs multivariate time-series forecasting
- Predicts future sensor behavior for predictive maintenance
- Attention layer captures important temporal dependencies
- Sliding window buffer maintains efficient real-time inference

## ⚙️ Inference Workflow

```
Sensor Stream
      │
      ▼
Feature Preprocessing
      │
      ▼
PCA Transformation
      │
      ├───────────────► Anomaly Detector
      │                         │
      │                         ▼
      │                Reconstruction Error
      │
      └───────────────► Predictor Model
                                │
                                ▼
                      Future Feature Prediction
```

## ⛃ Database Schema

#### Supabase Table Structure

Create the main streaming table:

```sql
CREATE TABLE secom_stream (
    row_id BIGSERIAL PRIMARY KEY,
    timestamp TIMESTAMP DEFAULT now(),
    features JSONB,
    label FLOAT
);
```

#### Reset & Clear Streaming Data

To remove all records and reset auto-increment IDs:

```sql
TRUNCATE TABLE secom_stream RESTART IDENTITY;
```

> HiveMQ and InfluxDB do not require manual schema creation because all topics, measurements, and metrics are generated dynamically by the application.


## 🚀 Getting Started

#### 1. Clone Repository
```
git clone https://github.com/Rayhan-123-alt/AIoT_Secom.git
cd AIoT_Secom
```

#### 2. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
# ============================================
# MQTT Broker Configuration
# ============================================
MQTT_BROKER=your-broker.emqx.io
MQTT_PORT=8883
MQTT_TOPIC=your_topic
MQTT_USERNAME=your_username
MQTT_PASSWORD=your_password

# ============================================
# Supabase Configuration
# ============================================
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-public-key

# ============================================
# InfluxDB Configuration
# ============================================
INFLUX_URL=http://localhost:8086
INFLUX_TOKEN=your-influxdb-token
INFLUX_ORG=your_org
INFLUX_BUCKET=your_bucket
INFLUX_ENABLED=true
```

#### 3. Install Project Dependencies

Install all required Python packages:

```bash
pip install -r requirements.txt
```

This will install dependencies for:

- MQTT communication
- Data preprocessing
- Machine learning inference
- Supabase integration
- InfluxDB metrics
- FastAPI services
- Time-series processing
- Visualization and utilities

#### 4. Download SECOM Dataset

Download the SECOM dataset from the UCI Machine Learning Repository:

- Dataset Source: https://archive.ics.uci.edu/dataset/179/secom

After downloading, extract the dataset files into:

```text
data/raw/
```

Final structure:

```text
data/
└── raw/
    ├── secom.data
    ├── secom_labels.data
    └── secom.names
```

Required files:

| File | Size |
|---|---|
| `secom.data` | 5.1 MB |
| `secom_labels.data` | 39.7 KB |
| `secom.names` | 4.1 KB |

#### 5. Run Data Preprocessing Pipeline

Execute the preprocessing pipeline:

```bash
python -m data.cleaning
```

Expected output:

```text
==================================================
SECOM DATA PREPROCESSING PIPELINE
==================================================
[INFO] Loading dataset...
[INFO] Data shape: (1567, 591)

[INFO] Data Profiling...
[INFO] Dropping columns with too many missing values...
[INFO] Imputing missing values with mean...
[INFO] Removing low variance features...
[INFO] Handling outliers with IQR clipping...
[INFO] Scaling features with StandardScaler...

[INFO] Final dataset shape: (1567, 298)

[INFO] Saved: data/processed/secom_clean.csv
[INFO] Saved: data/streaming_simulation/secom_stream.csv

[INFO] Pipeline completed successfully!
```

Generated outputs:

```text
data/
├── processed/
│   └── secom_clean.csv
│
└── streaming_simulation/
    └── secom_stream.csv
```

#### 6. Run the AIoT Pipeline System

Start the main orchestration service:

```bash
python main.py
```

This command will automatically initialize the complete AIoT streaming pipeline:

```text
Streaming Simulation CSV
        │
        ▼
mqtt/publisher.py
        │
        ▼  
    MQTT Broker
     (HiveMQ)
        │
        ▼
mqtt/subscriber.py
        │
        ▼
     Supabase
   (Raw Storage)
        │
        ▼
services/pipeline.py
        │
        ├── collect.py
        ├── anomaly.py
        └── predictor.py
        │
        ▼
     InfluxDB
(Predictions & Metrics)
        │
        ▼
    api/main.py
   (FastAPI Server)
```

#### Runtime Workflow

#### `1. publisher.py`
   - Reads streaming data from:

   ```text
   data/streaming_simulation/secom_stream.csv
   ```

   - Publishes sensor-like streaming messages to the configured MQTT topic.

#### `2. subscriber.py`
   - Subscribes to the MQTT topic using the configured HiveMQ broker.
   - Consumes incoming messages.
   - Stores raw streaming data into Supabase.

#### `3. pipeline.py`
   - Continuously polls new records from Supabase.
   - Executes:
     - anomaly detection (`anomaly.py`)
     - forecasting prediction (`predictor.py`)
   - Generates:
     - anomaly scores
     - health metrics
     - future predictions

#### `4. InfluxDB Writer`
   - Stores:
     - prediction outputs
     - anomaly metrics
     - health monitoring values

#### `5. FastAPI Server`
   - Exposes REST API endpoints for:
     - querying predictions
     - fetching metrics
     - dashboard integration
     - real-time monitoring

#### Expected Services

| Service | Purpose |
|---|---|
| MQTT Publisher | Stream SECOM simulation data |
| MQTT Subscriber | Consume MQTT messages |
| Supabase | Raw streaming data storage |
| Pipeline Service | ML inference processing |
| InfluxDB | Metrics & prediction storage |
| FastAPI | REST API access |

## 📚 API Documentation

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | API information |
| `/predictions` | `GET` | Query predictions with pagination (`limit` / `offset`) |
| `/predictions/latest` | `GET` | Retrieve the most recent prediction |
| `/predictions/health-summary` | `GET` | Get health score statistics |
| `/predictions/row/{row_id}` | `GET` | Filter predictions by row ID |
| `/health` | `GET` | System health check |

Once the FastAPI server is running:

```text
http://localhost:8000/docs
```

Interactive API documentation will be available through Swagger UI.

## License

This project is licensed under the MIT License.

See the [LICENSE](LICENSE) file for full license details.

---

### Third-Party Licenses

| Package | License |
|---|---|
| FastAPI | MIT |
| PyTorch | BSD-3-Clause |
| pandas | BSD-3-Clause |
| scikit-learn | BSD-3-Clause |
| InfluxDB Client | MIT |
| Supabase | MIT |
| Paho-MQTT | EPL-2.0 / EDL-1.0 |