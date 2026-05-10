# api/main.py

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import os
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field
from influxdb_client import InfluxDBClient
from dotenv import load_dotenv
import uvicorn

# Load environment variables
load_dotenv()

# =========================
# CONSTANTS
# =========================

# Range waktu yang WORKING dengan InfluxDB (sesuai test)
INFLUX_START_TIME = "1970-01-01T00:00:00Z"
INFLUX_STOP_TIME = "2030-01-01T00:00:00Z"


# =========================
# PYDANTIC MODELS (Response Schema)
# =========================

class PredictionData(BaseModel):
    """Single prediction record"""
    time: str
    anomaly: int
    error: float
    health: float
    pred_1: float
    pred_2: float
    pred_3: float
    pred_4: float
    pred_5: float
    row_id: Optional[str] = None
    source: str = "aiot_pipeline"


class PredictionResponse(BaseModel):
    """Response for list of predictions"""
    total: int
    data: List[PredictionData]


class HealthSummary(BaseModel):
    """Health summary statistics"""
    avg_health: float = Field(description="Average health score")
    min_health: float = Field(description="Minimum health score")
    max_health: float = Field(description="Maximum health score")
    avg_error: float = Field(description="Average error value")
    anomaly_count: int = Field(description="Total anomaly events detected")
    total_records: int = Field(description="Total records in time range")
    time_range_hours: float = Field(description="Time range in hours")


class HealthCheck(BaseModel):
    """Health check response"""
    status: str
    influxdb: str
    bucket: str
    timestamp: str


# =========================
# INFLUXDB CONNECTION
# =========================

def get_influx_config() -> Dict[str, str]:
    """Get InfluxDB configuration from environment"""
    config = {
        "url": os.getenv("INFLUX_URL"),
        "token": os.getenv("INFLUX_TOKEN"),
        "org": os.getenv("INFLUX_ORG"),
        "bucket": os.getenv("INFLUX_BUCKET", "secom")
    }
    
    missing = [k for k, v in config.items() if not v and k != "bucket"]
    if missing:
        raise ValueError(f"Missing InfluxDB credentials: {', '.join(missing)}")
    
    return config


def get_influx_client() -> InfluxDBClient:
    """Create InfluxDB client from environment variables"""
    config = get_influx_config()
    return InfluxDBClient(
        url=config["url"],
        token=config["token"],
        org=config["org"]
    )


# =========================
# FASTAPI APP
# =========================

app = FastAPI(
    title="AIoT SECOM Pipeline API",
    description="""
    ## REST API untuk Data Prediksi IoT
    
    API ini menyediakan akses ke data prediksi dari pipeline AIoT SECOM.
    
    ### Fitur:
    - Mengambil data prediksi dengan limit
    - Mendapatkan prediksi terbaru
    - Statistik ringkasan health score
    - Pencarian berdasarkan row_id
    
    ### Data yang Tersedia:
    - Error reconstruction error
    - Health score (0-1)
    - 5 nilai prediksi ke depan
    - Label anomali (0=normal, 1=anomaly)
    - Timestamp dan row_id
    """,
    version="2.0.0",
    contact={
        "name": "AIoT SECOM Team",
        "email": "support@aiot-secom.com",
    },
    license_info={
        "name": "MIT",
    }
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# CUSTOM OPENAPI
# =========================

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    
    openapi_schema["tags"] = [
        {"name": "Root", "description": "Root endpoints"},
        {"name": "Predictions", "description": "Get prediction data"},
        {"name": "Health", "description": "Health and status checks"},
    ]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# =========================
# API ENDPOINTS
# =========================

@app.get(
    "/",
    tags=["Root"],
    response_model=Dict[str, object],
    summary="Root endpoint",
    description="Get API information and available endpoints"
)
async def root():
    """Root endpoint - API information"""
    return {
        "message": "AIoT SECOM Pipeline API",
        "version": "2.0.0",
        "status": "operational",
        "total_records_available": 1911,  # Based on test
        "endpoints": [
            {"path": "/", "method": "GET", "description": "API information"},
            {"path": "/predictions", "method": "GET", "description": "Get predictions with limit"},
            {"path": "/predictions/latest", "method": "GET", "description": "Get latest prediction"},
            {"path": "/predictions/health-summary", "method": "GET", "description": "Get health statistics"},
            {"path": "/predictions/row/{row_id}", "method": "GET", "description": "Get predictions by row_id"},
            {"path": "/health", "method": "GET", "description": "Health check"},
        ]
    }


@app.get(
    "/predictions",
    tags=["Predictions"],
    response_model=PredictionResponse,
    summary="Get all predictions",
    description="Get predictions from InfluxDB - returns all data with pagination via limit"
)
async def get_predictions(
    limit: int = Query(default=100, ge=1, le=10000, description="Number of records to return"),
    offset: int = Query(default=0, ge=0, description="Skip N records (for pagination)")
):
    """
    Get predictions from InfluxDB.
    
    - **limit**: Maximum number of records to return (1-10000, default 100)
    - **offset**: Number of records to skip (for pagination)
    """
    config = get_influx_config()
    client = None
    
    try:
        client = get_influx_client()
        
        # Query dengan range waktu yang WORKING (1970-2030)
        # Skip + Limit menggunakan Flux language
        query = f'''
        from(bucket: "{config['bucket']}")
          |> range(start: {INFLUX_START_TIME}, stop: {INFLUX_STOP_TIME})
          |> filter(fn: (r) => r._measurement == "secom_predictions")
          |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> sort(columns: ["_time"], desc: true)
        '''
        
        # Execute query
        result = client.query_api().query(query)
        
        all_data = []
        for table in result:
            for record in table.records:
                values = record.values
                
                time_val = values.get("_time")
                if time_val is None:
                    continue
                
                all_data.append(PredictionData(
                    time=str(time_val),
                    anomaly=int(values.get("anomaly", 0)) if values.get("anomaly") is not None else 0,
                    error=float(values.get("error", 0)) if values.get("error") is not None else 0.0,
                    health=float(values.get("health", 0)) if values.get("health") is not None else 0.0,
                    pred_1=float(values.get("pred_1", 0)) if values.get("pred_1") is not None else 0.0,
                    pred_2=float(values.get("pred_2", 0)) if values.get("pred_2") is not None else 0.0,
                    pred_3=float(values.get("pred_3", 0)) if values.get("pred_3") is not None else 0.0,
                    pred_4=float(values.get("pred_4", 0)) if values.get("pred_4") is not None else 0.0,
                    pred_5=float(values.get("pred_5", 0)) if values.get("pred_5") is not None else 0.0,
                    row_id=str(values.get("row_id")) if values.get("row_id") else None,
                    source=str(values.get("source", "aiot_pipeline"))
                ))
        
        # Apply offset and limit
        total = len(all_data)
        paginated_data = all_data[offset:offset + limit]
        
        return PredictionResponse(
            total=total,
            data=paginated_data
        )
        
    except Exception as e:
        print(f"Error in /predictions: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
    finally:
        if client:
            client.close()


@app.get(
    "/predictions/latest",
    tags=["Predictions"],
    response_model=PredictionData,
    summary="Get latest prediction",
    description="Get the most recent prediction from InfluxDB"
)
async def get_latest_prediction():
    """Get the most recent prediction"""
    config = get_influx_config()
    client = None
    
    try:
        client = get_influx_client()
        
        query = f'''
        from(bucket: "{config['bucket']}")
          |> range(start: {INFLUX_START_TIME}, stop: {INFLUX_STOP_TIME})
          |> filter(fn: (r) => r._measurement == "secom_predictions")
          |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> sort(columns: ["_time"], desc: true)
          |> limit(n: 1)
        '''
        
        result = client.query_api().query(query)
        
        for table in result:
            for record in table.records:
                values = record.values
                return PredictionData(
                    time=str(values.get("_time")),
                    anomaly=int(values.get("anomaly", 0)),
                    error=float(values.get("error", 0)),
                    health=float(values.get("health", 0)),
                    pred_1=float(values.get("pred_1", 0)),
                    pred_2=float(values.get("pred_2", 0)),
                    pred_3=float(values.get("pred_3", 0)),
                    pred_4=float(values.get("pred_4", 0)),
                    pred_5=float(values.get("pred_5", 0)),
                    row_id=str(values.get("row_id")) if values.get("row_id") else None,
                    source=str(values.get("source", "aiot_pipeline"))
                )
        
        raise HTTPException(status_code=404, detail="No predictions found")
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
    finally:
        if client:
            client.close()


@app.get(
    "/predictions/health-summary",
    tags=["Predictions"],
    response_model=HealthSummary,
    summary="Get health summary",
    description="Get statistical summary of health scores and errors from all data"
)
async def get_health_summary():
    """
    Get health summary statistics from all data.
    """
    config = get_influx_config()
    client = None
    
    try:
        client = get_influx_client()
        
        # Query untuk mendapatkan semua data health, error, anomaly
        query = f'''
        from(bucket: "{config['bucket']}")
          |> range(start: {INFLUX_START_TIME}, stop: {INFLUX_STOP_TIME})
          |> filter(fn: (r) => r._measurement == "secom_predictions")
          |> filter(fn: (r) => r._field == "health" or r._field == "error" or r._field == "anomaly")
        '''
        
        result = client.query_api().query(query)
        
        health_values = []
        error_values = []
        anomaly_count = 0
        unique_times = set()
        
        for table in result:
            for record in table.records:
                field = record.get_field()
                value = record.get_value()
                time_key = str(record.get_time())
                
                unique_times.add(time_key)
                
                if field == "health" and value is not None:
                    health_values.append(float(value))
                elif field == "error" and value is not None:
                    error_values.append(float(value))
                elif field == "anomaly" and value == 1:
                    anomaly_count += 1
        
        total_records = len(unique_times)
        
        return HealthSummary(
            avg_health=round(sum(health_values) / len(health_values), 4) if health_values else 0.0,
            min_health=round(min(health_values), 4) if health_values else 0.0,
            max_health=round(max(health_values), 4) if health_values else 0.0,
            avg_error=round(sum(error_values) / len(error_values), 4) if error_values else 0.0,
            anomaly_count=anomaly_count,
            total_records=total_records,
            time_range_hours=876000.0  # ~100 years
        )
        
    except Exception as e:
        print(f"Error in /predictions/health-summary: {e}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
    finally:
        if client:
            client.close()


@app.get(
    "/predictions/row/{row_id}",
    tags=["Predictions"],
    response_model=List[PredictionData],
    summary="Get predictions by row_id",
    description="Get predictions for a specific row_id"
)
async def get_predictions_by_row_id(
    row_id: str,
    limit: int = Query(default=100, ge=1, le=1000, description="Max results")
):
    """
    Get predictions for a specific row_id.
    
    - **row_id**: The row_id to search for (string)
    - **limit**: Maximum number of records to return (1-1000, default 100)
    """
    config = get_influx_config()
    client = None
    
    try:
        client = get_influx_client()
        
        query = f'''
        from(bucket: "{config['bucket']}")
          |> range(start: {INFLUX_START_TIME}, stop: {INFLUX_STOP_TIME})
          |> filter(fn: (r) => r._measurement == "secom_predictions")
          |> filter(fn: (r) => r.row_id == "{row_id}")
          |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
          |> sort(columns: ["_time"], desc: true)
          |> limit(n: {limit})
        '''
        
        result = client.query_api().query(query)
        
        predictions = []
        for table in result:
            for record in table.records:
                values = record.values
                predictions.append(PredictionData(
                    time=str(values.get("_time")),
                    anomaly=int(values.get("anomaly", 0)),
                    error=float(values.get("error", 0)),
                    health=float(values.get("health", 0)),
                    pred_1=float(values.get("pred_1", 0)),
                    pred_2=float(values.get("pred_2", 0)),
                    pred_3=float(values.get("pred_3", 0)),
                    pred_4=float(values.get("pred_4", 0)),
                    pred_5=float(values.get("pred_5", 0)),
                    row_id=str(values.get("row_id")) if values.get("row_id") else None,
                    source=str(values.get("source", "aiot_pipeline"))
                ))
        
        if not predictions:
            raise HTTPException(status_code=404, detail=f"No predictions found for row_id: {row_id}")
        
        return predictions
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")
    finally:
        if client:
            client.close()


@app.get(
    "/health",
    tags=["Health"],
    response_model=HealthCheck,
    summary="Health check",
    description="Check API and InfluxDB connection status"
)
async def health_check():
    """Health check endpoint - verifies InfluxDB connection"""
    try:
        config = get_influx_config()
        client = get_influx_client()
        client.ready()
        
        # Test query to verify data access
        query = f'''
        from(bucket: "{config['bucket']}")
          |> range(start: {INFLUX_START_TIME}, stop: {INFLUX_STOP_TIME})
          |> filter(fn: (r) => r._measurement == "secom_predictions")
          |> limit(n: 1)
        '''
        result = client.query_api().query(query)
        has_data = len(result) > 0 and len(result[0].records) > 0 if result else False
        
        client.close()
        
        return HealthCheck(
            status="healthy",
            influxdb="connected",
            bucket=config["bucket"],
            timestamp=datetime.utcnow().isoformat() + "Z"
        )
    except Exception as e:
        return HealthCheck(
            status="unhealthy",
            influxdb="disconnected",
            bucket=os.getenv("INFLUX_BUCKET", "unknown"),
            timestamp=datetime.utcnow().isoformat() + "Z"
        )


# =========================
# DEBUG ENDPOINTS (Opsional)
# =========================

@app.get("/debug/stats")
async def debug_stats():
    """Debug: Get statistics about data in InfluxDB"""
    config = get_influx_config()
    client = None
    
    try:
        client = get_influx_client()
        
        query = f'''
        from(bucket: "{config['bucket']}")
          |> range(start: {INFLUX_START_TIME}, stop: {INFLUX_STOP_TIME})
          |> filter(fn: (r) => r._measurement == "secom_predictions")
          |> group(columns: ["_field"])
          |> count()
        '''
        
        result = client.query_api().query(query)
        
        stats = {}
        for table in result:
            for record in table.records:
                stats[record.get_field()] = record.get_value()
        
        return {
            "bucket": config["bucket"],
            "statistics": stats,
            "time_range": f"{INFLUX_START_TIME} to {INFLUX_STOP_TIME}"
        }
        
    except Exception as e:
        return {"error": str(e)}
    finally:
        if client:
            client.close()


# =========================
# RUN SERVER
# =========================

if __name__ == "__main__":
    print("=" * 60)
    print("AIoT SECOM Pipeline API - FINAL VERSION")
    print("=" * 60)
    print(f"Server running at: http://127.0.0.1:8000")
    print(f"Swagger UI: http://127.0.0.1:8000/docs")
    print(f"ReDoc: http://127.0.0.1:8000/redoc")
    print("=" * 60)
    print("\n✅ Endpoints yang tersedia:")
    print("   GET /                      - API information")
    print("   GET /predictions           - Get all predictions (supports limit & offset)")
    print("   GET /predictions/latest    - Get latest prediction")
    print("   GET /predictions/health-summary - Get health statistics")
    print("   GET /predictions/row/{row_id}   - Get predictions by row_id")
    print("   GET /health                - Health check")
    print("   GET /debug/stats           - Debug statistics")
    print("=" * 60)
    
    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )