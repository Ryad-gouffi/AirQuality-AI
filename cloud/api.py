
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pathlib import Path
from database import init_db, get_connection
from schemas import MeasurementUpload
from pydantic import BaseModel, Field
from typing import Literal
from model_inference import CloudModelInference


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()

    # Load Cloud ML model once at startup
    app.state.cloud_model = CloudModelInference()

    print("[CLOUD] Random Forest inference engine ready.")

    yield


class EventUpload(BaseModel):
    event_type: Literal["classification", "alert"]
    source_event_id: int = Field(gt=0)
    source_measurement_id: int | None = Field(default=None, gt=0)
    sample_id: str | None = None
    classroom_id: str
    classification: str
    alert: bool
    timestamp_ms: int | None = None
    inference_time_ms: float | None = Field(default=None, ge=0)
    received_at: str | None = None


class FogPredictionUpload(BaseModel):
    source_measurement_id: int = Field(gt=0)
    sample_id: str | None = None
    classroom_id: str
    classification: Literal["BON", "MOYEN", "MAUVAIS"]
    co2_simulated: float
    model_name: str
    inference_time_ms: float = Field(ge=0)
    fog_predicted_at: str


app = FastAPI(
    title="AirQuality Cloud API",
    description="Cloud API for the AirQuality IoT project",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():
    return {
        "project": "AirQuality",
        "layer": "Cloud",
        "status": "running"
    }


@app.get("/health")
def health():
    try:
        with get_connection() as conn:
            conn.execute("SELECT 1")

        return {
            "status": "healthy",
            "database": "connected"
        }
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )


@app.post("/api/v1/measurements")
def receive_measurement(data: MeasurementUpload):
    cloud_received_at = datetime.now(timezone.utc).isoformat()
    sample_id = data.sample_id.strip() if isinstance(data.sample_id, str) else None
    sample_id = sample_id or None

    with get_connection() as conn:
        conn.execute("""
            INSERT OR IGNORE INTO measurements (
                source_measurement_id,
                sample_id,
                classroom_id,
                temperature,
                humidity,
                light,
                potentiometer,
                quality_status,
                issues,
                timestamp_ms,
                received_at,
                processed_at,
                cloud_received_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data.source_measurement_id,
            sample_id,
            data.classroom_id,
            data.temperature,
            data.humidity,
            data.light,
            data.potentiometer,
            data.quality_status,
            json.dumps(data.issues),
            data.timestamp_ms,
            data.received_at,
            data.processed_at,
            cloud_received_at
        ))

        if sample_id is not None:
            conn.execute("""
                UPDATE measurements
                SET sample_id = COALESCE(sample_id, ?)
                WHERE source_measurement_id = ?
            """, (sample_id, data.source_measurement_id))
            conn.execute("""
                UPDATE classifications
                SET source_measurement_id = ?
                WHERE classroom_id = ?
                  AND sample_id = ?
                  AND source_measurement_id IS NULL
            """, (data.source_measurement_id, data.classroom_id, sample_id))
            conn.execute("""
                UPDATE alerts
                SET source_measurement_id = ?
                WHERE classroom_id = ?
                  AND sample_id = ?
                  AND source_measurement_id IS NULL
            """, (data.source_measurement_id, data.classroom_id, sample_id))

        saved = conn.execute("""
            SELECT id FROM measurements
            WHERE source_measurement_id = ?
        """, (data.source_measurement_id,)).fetchone()

        cloud_measurement_id = saved["id"]

        existing_prediction = conn.execute("""
            SELECT id, classification
            FROM cloud_predictions
            WHERE measurement_id = ?
        """, (cloud_measurement_id,)).fetchone()

    prediction_result = None
    prediction_status = "SKIPPED"

    if data.quality_status == "VALID":

        if existing_prediction:
            prediction_status = "ALREADY_EXISTS"

        else:
            try:
                measurement = {
                    "temperature": data.temperature,
                    "humidity": data.humidity,
                    "light": data.light,
                    "potentiometer": data.potentiometer
                }

                prediction_result = app.state.cloud_model.predict(
                    measurement
                )

                with get_connection() as conn:
                    conn.execute("""
                        INSERT OR IGNORE INTO cloud_predictions (
                            measurement_id,
                            source_measurement_id,
                            sample_id,
                            classroom_id,
                            classification,
                            co2_simulated,
                            model_name,
                            inference_time_ms,
                            cloud_predicted_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        cloud_measurement_id,
                        data.source_measurement_id,
                        sample_id,
                        data.classroom_id,
                        prediction_result["classification"],
                        prediction_result["co2_simulated"],
                        prediction_result["model_name"],
                        prediction_result["inference_time_ms"],
                        datetime.now(timezone.utc).isoformat()
                    ))

                prediction_status = "COMPLETED"

                print(
                    f"[CLOUD ML] Measurement "
                    f"#{cloud_measurement_id} -> "
                    f"{prediction_result['classification']} "
                    f"({prediction_result['inference_time_ms']} ms)"
                )

            except Exception as error:
                prediction_status = "ERROR"
                print("[CLOUD ML] Prediction error:", error)

    else:
        print(
            f"[CLOUD ML] Measurement #{cloud_measurement_id} "
            f"skipped: quality status is {data.quality_status}"
        )

    return {
        "status": "received",
        "cloud_measurement_id": cloud_measurement_id,
        "source_measurement_id": data.source_measurement_id,
        "prediction_status": prediction_status,
        "prediction": prediction_result
    }


@app.get("/api/v1/measurements")
def get_measurements(
    limit: int = Query(default=50, ge=1, le=500)
):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM measurements
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    results = []

    for row in rows:
        item = dict(row)
        item["issues"] = json.loads(item["issues"] or "[]")
        results.append(item)

    return {
        "count": len(results),
        "measurements": results
    }


@app.get("/api/v1/analytics")
def get_analytics():
    with get_connection() as conn:
        stats = conn.execute("""
            SELECT
                COUNT(*) AS total,
                AVG(temperature) AS avg_temperature,
                AVG(humidity) AS avg_humidity,
                AVG(light) AS avg_light,
                AVG(potentiometer) AS avg_potentiometer
            FROM measurements
            WHERE quality_status = 'VALID'
        """).fetchone()

        quality = conn.execute("""
            SELECT quality_status, COUNT(*) AS count
            FROM measurements
            GROUP BY quality_status
        """).fetchall()

    return {
        "total_measurements": stats["total"],
        "averages": {
            "temperature": stats["avg_temperature"],
            "humidity": stats["avg_humidity"],
            "light": stats["avg_light"],
            "potentiometer": stats["avg_potentiometer"]
        },
        "data_quality": {
            row["quality_status"]: row["count"]
            for row in quality
        }
    }


@app.post("/api/v1/events")
def receive_event(data: EventUpload):
    cloud_received_at = datetime.now(timezone.utc).isoformat()
    sample_id = data.sample_id.strip() if isinstance(data.sample_id, str) else None
    sample_id = sample_id or None

    table = (
        "classifications"
        if data.event_type == "classification"
        else "alerts"
    )

    with get_connection() as conn:
        resolved_source_measurement_id = data.source_measurement_id
        if resolved_source_measurement_id is None and sample_id is not None:
            match = conn.execute("""
                SELECT source_measurement_id
                FROM measurements
                WHERE classroom_id = ? AND sample_id = ?
                ORDER BY id DESC
                LIMIT 1
            """, (data.classroom_id, sample_id)).fetchone()
            if match is not None:
                resolved_source_measurement_id = match["source_measurement_id"]

        conn.execute(f"""
            INSERT OR IGNORE INTO {table} (
                source_event_id,
                source_measurement_id,
                sample_id,
                classroom_id,
                classification,
                alert,
                timestamp_ms,
                inference_time_ms,
                received_at,
                cloud_received_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data.source_event_id,
            resolved_source_measurement_id,
            sample_id,
            data.classroom_id,
            data.classification,
            int(data.alert),
            data.timestamp_ms,
            data.inference_time_ms,
            data.received_at,
            cloud_received_at
        ))

        saved = conn.execute(f"""
            SELECT id, source_measurement_id FROM {table}
            WHERE source_event_id = ?
        """, (data.source_event_id,)).fetchone()

    return {
        "status": "received",
        "event_type": data.event_type,
        "cloud_event_id": saved["id"],
        "source_event_id": data.source_event_id,
        "source_measurement_id": saved["source_measurement_id"],
        "sample_id": sample_id
    }


@app.post("/api/v1/fog-predictions")
def receive_fog_prediction(data: FogPredictionUpload):

    cloud_received_at = datetime.now(timezone.utc).isoformat()
    sample_id = data.sample_id.strip() if isinstance(data.sample_id, str) else None
    sample_id = sample_id or None

    with get_connection() as conn:
        if sample_id is None:
            match = conn.execute("""
                SELECT sample_id FROM measurements
                WHERE source_measurement_id = ?
            """, (data.source_measurement_id,)).fetchone()
            if match is not None:
                sample_id = match["sample_id"]

        conn.execute("""
            INSERT OR IGNORE INTO fog_predictions (
                source_measurement_id,
                sample_id,
                classroom_id,
                classification,
                co2_simulated,
                model_name,
                inference_time_ms,
                fog_predicted_at,
                cloud_received_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data.source_measurement_id,
            sample_id,
            data.classroom_id,
            data.classification,
            data.co2_simulated,
            data.model_name,
            data.inference_time_ms,
            data.fog_predicted_at,
            cloud_received_at
        ))

        saved = conn.execute("""
            SELECT id
            FROM fog_predictions
            WHERE source_measurement_id = ?
        """, (data.source_measurement_id,)).fetchone()

    return {
        "status": "received",
        "cloud_fog_prediction_id": saved["id"],
        "source_measurement_id": data.source_measurement_id,
        "sample_id": sample_id
    }


@app.get("/api/v1/fog-predictions")
def get_fog_predictions(
    limit: int = Query(default=50, ge=1, le=500)
):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM fog_predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return {
        "count": len(rows),
        "predictions": [dict(row) for row in rows]
    }


@app.get("/api/v1/cloud-predictions")
def get_cloud_predictions(
    limit: int = Query(default=50, ge=1, le=500)
):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM cloud_predictions
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return {
        "count": len(rows),
        "predictions": [dict(row) for row in rows]
    }


@app.get("/api/v1/events")
def get_events(limit: int = Query(default=50, ge=1, le=500)):
    with get_connection() as conn:
        classifications = conn.execute("""
            SELECT
                source_event_id,
                source_measurement_id,
                sample_id,
                classroom_id,
                classification,
                alert,
                timestamp_ms,
                inference_time_ms,
                received_at,
                cloud_received_at,
                'classification' AS event_type
            FROM classifications
        """).fetchall()

        alerts = conn.execute("""
            SELECT
                source_event_id,
                source_measurement_id,
                sample_id,
                classroom_id,
                classification,
                alert,
                timestamp_ms,
                inference_time_ms,
                received_at,
                cloud_received_at,
                'alert' AS event_type
            FROM alerts
        """).fetchall()

    events = [dict(row) for row in classifications + alerts]
    events.sort(
        key=lambda item: item["cloud_received_at"] or "",
        reverse=True
    )

    return {
        "count": min(len(events), limit),
        "events": events[:limit]
    }


def _evaluate_agreement(edge_cls, fog_cls, cloud_cls):
    """Compare available predictions without assuming agreement when any layer is missing."""
    present = {}
    if edge_cls is not None:
        present["edge"] = edge_cls
    if fog_cls is not None:
        present["fog"] = fog_cls
    if cloud_cls is not None:
        present["cloud"] = cloud_cls

    edge_fog = (edge_cls == fog_cls) if (edge_cls is not None and fog_cls is not None) else None
    edge_cloud = (edge_cls == cloud_cls) if (edge_cls is not None and cloud_cls is not None) else None
    fog_cloud = (fog_cls == cloud_cls) if (fog_cls is not None and cloud_cls is not None) else None

    all_three_present = len(present) == 3
    three_way_agree = (len(set(present.values())) == 1) if all_three_present else None

    if all_three_present:
        status = "ALL_AGREE" if three_way_agree else "DISAGREE"
    elif len(present) == 2 and fog_cloud is not None:
        status = "FOG_CLOUD_AGREE_ONLY" if fog_cloud else "FOG_CLOUD_DIFFER_ONLY"
    else:
        status = "INCOMPLETE"

    return {
        "status": status,
        "available_layers": list(present.keys()),
        "all_three_present": all_three_present,
        "three_way_agree": three_way_agree,
        "edge_fog_agree": edge_fog,
        "edge_cloud_agree": edge_cloud,
        "fog_cloud_agree": fog_cloud,
    }


@app.get("/api/v1/predictions/comparison")
def get_predictions_comparison(
    limit: int = Query(default=50, ge=1, le=500)
):
    with get_connection() as conn:
        measurement_rows = conn.execute("""
            SELECT
                id AS cloud_measurement_id,
                source_measurement_id,
                sample_id,
                classroom_id,
                temperature,
                humidity,
                light,
                potentiometer,
                quality_status,
                timestamp_ms,
                received_at,
                cloud_received_at
            FROM measurements
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        if not measurement_rows:
            return {
                "count": 0,
                "summary": {
                    "total_measurements": 0,
                    "edge_correlated_count": 0,
                    "fog_count": 0,
                    "cloud_count": 0,
                    "three_way_complete_count": 0,
                    "three_way_agree_count": 0,
                    "three_way_disagree_count": 0,
                    "fog_cloud_complete_count": 0,
                    "fog_cloud_agree_count": 0,
                },
                "comparisons": []
            }

        source_ids = [r["source_measurement_id"] for r in measurement_rows]
        placeholders = ",".join("?" for _ in source_ids)

        fog_rows = conn.execute(f"""
            SELECT * FROM fog_predictions
            WHERE source_measurement_id IN ({placeholders})
        """, source_ids).fetchall()
        fog_by_source = {r["source_measurement_id"]: dict(r) for r in fog_rows}

        cloud_rows = conn.execute(f"""
            SELECT * FROM cloud_predictions
            WHERE source_measurement_id IN ({placeholders})
        """, source_ids).fetchall()
        cloud_by_source = {r["source_measurement_id"]: dict(r) for r in cloud_rows}

        edge_by_source = {}
        for r in conn.execute(f"""
            SELECT * FROM classifications
            WHERE source_measurement_id IN ({placeholders})
            ORDER BY id DESC
        """, source_ids).fetchall():
            edge_by_source.setdefault(r["source_measurement_id"], dict(r))

        sample_pairs = [
            (r["classroom_id"], r["sample_id"])
            for r in measurement_rows
            if r["sample_id"] is not None
        ]
        edge_by_sample = {}
        if sample_pairs:
            sample_ids = list({pair[1] for pair in sample_pairs})
            s_placeholders = ",".join("?" for _ in sample_ids)
            for r in conn.execute(f"""
                SELECT * FROM classifications
                WHERE sample_id IN ({s_placeholders})
                ORDER BY id DESC
            """, sample_ids).fetchall():
                edge_by_sample.setdefault(
                    (r["classroom_id"], r["sample_id"]),
                    dict(r)
                )

    comparisons = []
    summary = {
        "total_measurements": len(measurement_rows),
        "edge_correlated_count": 0,
        "fog_count": 0,
        "cloud_count": 0,
        "three_way_complete_count": 0,
        "three_way_agree_count": 0,
        "three_way_disagree_count": 0,
        "fog_cloud_complete_count": 0,
        "fog_cloud_agree_count": 0,
    }

    for m in measurement_rows:
        src_id = m["source_measurement_id"]
        sample_id = m["sample_id"]
        classroom_id = m["classroom_id"]

        matched_by = None
        edge_row = edge_by_source.get(src_id)
        if edge_row is not None:
            matched_by = "source_measurement_id"
        elif sample_id is not None:
            edge_row = edge_by_sample.get((classroom_id, sample_id))
            if edge_row is not None:
                matched_by = "sample_id"

        fog_row = fog_by_source.get(src_id)
        cloud_row = cloud_by_source.get(src_id)

        edge_obj = None
        if edge_row is not None:
            edge_obj = {
                "classification": edge_row["classification"],
                "alert": bool(edge_row["alert"]),
                "inference_time_ms": edge_row["inference_time_ms"],
                "sample_id": edge_row["sample_id"],
                "model_name": "MLP_INT8",
                "matched_by": matched_by,
            }
            summary["edge_correlated_count"] += 1

        fog_obj = None
        if fog_row is not None:
            fog_obj = {
                "classification": fog_row["classification"],
                "inference_time_ms": fog_row["inference_time_ms"],
                "co2_simulated": fog_row["co2_simulated"],
                "model_name": fog_row["model_name"],
            }
            summary["fog_count"] += 1

        cloud_obj = None
        if cloud_row is not None:
            cloud_obj = {
                "classification": cloud_row["classification"],
                "inference_time_ms": cloud_row["inference_time_ms"],
                "co2_simulated": cloud_row["co2_simulated"],
                "model_name": cloud_row["model_name"],
            }
            summary["cloud_count"] += 1

        agreement = _evaluate_agreement(
            edge_obj["classification"] if edge_obj else None,
            fog_obj["classification"] if fog_obj else None,
            cloud_obj["classification"] if cloud_obj else None,
        )

        if agreement["all_three_present"]:
            summary["three_way_complete_count"] += 1
            if agreement["three_way_agree"]:
                summary["three_way_agree_count"] += 1
            else:
                summary["three_way_disagree_count"] += 1

        if agreement["fog_cloud_agree"] is not None:
            summary["fog_cloud_complete_count"] += 1
            if agreement["fog_cloud_agree"]:
                summary["fog_cloud_agree_count"] += 1

        comparisons.append({
            "cloud_measurement_id": m["cloud_measurement_id"],
            "source_measurement_id": src_id,
            "sample_id": sample_id,
            "classroom_id": classroom_id,
            "temperature": m["temperature"],
            "humidity": m["humidity"],
            "light": m["light"],
            "potentiometer": m["potentiometer"],
            "quality_status": m["quality_status"],
            "timestamp_ms": m["timestamp_ms"],
            "received_at": m["received_at"],
            "edge": edge_obj,
            "fog": fog_obj,
            "cloud": cloud_obj,
            "agreement": agreement,
        })

    return {
        "count": len(comparisons),
        "summary": summary,
        "comparisons": comparisons,
    }


@app.get("/dashboard", include_in_schema=True)
def dashboard():
    dashboard_file = Path(__file__).parent / "dashboard.html"

    return FileResponse(dashboard_file)
