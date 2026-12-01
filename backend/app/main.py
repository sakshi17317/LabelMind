
from pathlib import Path
import json
import mimetypes
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from typing import Optional, Literal

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from PIL import Image

from backend.app.database import get_connection, initialize_database
from backend.app.services.ai_detector import detect_objects
from backend.app.services.sam2_segmenter import segment_from_points


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
EXPORT_DIR = ROOT / "exports"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = FastAPI(
    title="LabelMind API",
    version="2.4.1",
    description="General-purpose AI-assisted image annotation platform",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

@app.on_event("startup")
def startup():
    initialize_database()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = ""


class LabelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    color: str = "#6366f1"


class AnnotationCreate(BaseModel):
    label_name: str
    x: float
    y: float
    width: float
    height: float
    points: Optional[list] = None
    source: str = "manual"
    annotation_mode: Optional[
        Literal["manual", "ai_assisted", "legacy"]
    ] = None
    confidence: Optional[float] = None


class AnnotationUpdate(BaseModel):
    label_name: Optional[str] = None
    x: Optional[float] = None
    y: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    points: Optional[list] = None
    source: Optional[str] = None
    annotation_mode: Optional[
        Literal["manual", "ai_assisted", "legacy"]
    ] = None
    confidence: Optional[float] = None


class TimeStartRequest(BaseModel):
    mode: Literal["manual", "ai_assisted"] = "manual"


class TimeStopRequest(BaseModel):
    session_id: int


class DetectRequest(BaseModel):
    labels: list[str] = Field(default_factory=list)
    confidence_threshold: float = Field(default=0.10, ge=0, le=1)


class SegmentRequest(BaseModel):
    points: list[list[float]]
    point_labels: Optional[list[int]] = None
    label_name: str = "Object"


# --------------------------------------------------
# DATABASE HELPERS
# --------------------------------------------------

def row_to_dict(row):
    return dict(row) if row is not None else None


def rows_to_list(rows):
    return [dict(row) for row in rows]


def serialize_coordinates(x, y, width, height):
    """
    Store bounding-box coordinates in the legacy
    database coordinates column.
    """
    return json.dumps({
        "x": float(x),
        "y": float(y),
        "width": float(width),
        "height": float(height),
    })


def get_project_or_404(pid: int):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE id=?",
            (pid,),
        ).fetchone()

    if not row:
        raise HTTPException(404, "Project not found")

    return dict(row)


def get_image_or_404(pid: int, iid: int):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM images
            WHERE id=? AND project_id=?
            """,
            (iid, pid),
        ).fetchone()

    if not row:
        raise HTTPException(404, "Image not found")

    return dict(row)


def get_annotation_or_404(pid: int, iid: int, aid: int):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM annotations
            WHERE id=? AND project_id=? AND image_id=?
            """,
            (aid, pid, iid),
        ).fetchone()

    if not row:
        raise HTTPException(404, "Annotation not found")

    return dict(row)


def image_file_path(image_record: dict) -> Path:
    stored_path = Path(image_record["stored_path"])

    if not stored_path.is_absolute():
        stored_path = ROOT / stored_path

    return stored_path


def validate_image_file(file: UploadFile):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            "Unsupported image format. Use JPG, PNG, BMP, or WEBP.",
        )


def get_annotation_mode(source: str, requested_mode: Optional[str]):
    if requested_mode in ("manual", "ai_assisted", "legacy"):
        return requested_mode

    if source in ("ai", "sam2", "ai_assisted"):
        return "ai_assisted"

    return "manual"


# --------------------------------------------------
# HEALTH
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "name": "LabelMind API",
        "version": "2.4.1",
        "status": "running",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


# --------------------------------------------------
# PROJECTS
# --------------------------------------------------

@app.get("/projects")
def get_projects():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM projects ORDER BY id DESC"
        ).fetchall()

    return rows_to_list(rows)


@app.post("/projects")
def create_project(body: ProjectCreate):
    name = body.name.strip()

    if not name:
        raise HTTPException(400, "Project name cannot be empty")

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO projects(name, description, created_at)
            VALUES(?, ?, ?)
            """,
            (name, body.description.strip(), time.time()),
        )

        project = conn.execute(
            "SELECT * FROM projects WHERE id=?",
            (cursor.lastrowid,),
        ).fetchone()

    return row_to_dict(project)


@app.get("/projects/{pid}")
def get_project(pid: int):
    return get_project_or_404(pid)


@app.delete("/projects/{pid}")
def delete_project(pid: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        images = conn.execute(
            "SELECT stored_path FROM images WHERE project_id=?",
            (pid,),
        ).fetchall()

        conn.execute(
            "DELETE FROM annotations WHERE project_id=?",
            (pid,),
        )
        conn.execute(
            "DELETE FROM annotation_sessions WHERE project_id=?",
            (pid,),
        )
        conn.execute(
            "DELETE FROM images WHERE project_id=?",
            (pid,),
        )
        conn.execute(
            "DELETE FROM labels WHERE project_id=?",
            (pid,),
        )
        conn.execute(
            "DELETE FROM projects WHERE id=?",
            (pid,),
        )

    for row in images:
        path = Path(row["stored_path"])

        if not path.is_absolute():
            path = ROOT / path

        if path.exists():
            path.unlink()

    return {"message": "Project deleted"}


# --------------------------------------------------
# PROJECT LABELS
# --------------------------------------------------

@app.get("/projects/{pid}/labels")
def get_labels(pid: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM labels
            WHERE project_id=?
            ORDER BY id
            """,
            (pid,),
        ).fetchall()

    return rows_to_list(rows)


@app.post("/projects/{pid}/labels")
def create_label(pid: int, body: LabelCreate):
    get_project_or_404(pid)

    name = body.name.strip()

    if not name:
        raise HTTPException(400, "Label name cannot be empty")

    with get_connection() as conn:
        existing = conn.execute(
            """
            SELECT id FROM labels
            WHERE project_id=? AND LOWER(name)=LOWER(?)
            """,
            (pid, name),
        ).fetchone()

        if existing:
            raise HTTPException(409, "This label already exists")

        cursor = conn.execute(
            """
            INSERT INTO labels(project_id, name, color)
            VALUES(?, ?, ?)
            """,
            (pid, name, body.color),
        )

        label = conn.execute(
            "SELECT * FROM labels WHERE id=?",
            (cursor.lastrowid,),
        ).fetchone()

    return row_to_dict(label)


@app.delete("/projects/{pid}/labels/{label_id}")
def delete_label(pid: int, label_id: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        result = conn.execute(
            "DELETE FROM labels WHERE id=? AND project_id=?",
            (label_id, pid),
        )

        if result.rowcount == 0:
            raise HTTPException(404, "Label not found")

    return {"message": "Label deleted"}


# --------------------------------------------------
# IMAGE UPLOAD AND MANAGEMENT
# --------------------------------------------------

@app.get("/projects/{pid}/images")
def get_images(pid: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM images
            WHERE project_id=?
            ORDER BY id
            """,
            (pid,),
        ).fetchall()

    return rows_to_list(rows)


@app.post("/projects/{pid}/images")
async def upload_images(
    pid: int,
    files: list[UploadFile] = File(...),
):
    get_project_or_404(pid)

    uploaded = []

    for file in files:
        validate_image_file(file)

        extension = Path(file.filename).suffix.lower()
        stored_name = f"{uuid.uuid4().hex}{extension}"
        destination = UPLOAD_DIR / stored_name

        try:
            content = await file.read()

            if not content:
                raise HTTPException(400, f"{file.filename} is empty")

            destination.write_bytes(content)

            with Image.open(destination) as img:
                width, height = img.size
                img.verify()

            relative_path = str(destination.relative_to(ROOT))

            with get_connection() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO images(
                        project_id,
                        filename,
                        stored_path,
                        width,
                        height,
                        uploaded_at
                    )
                    VALUES(?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid,
                        file.filename,
                        relative_path,
                        width,
                        height,
                        time.time(),
                    ),
                )

                record = conn.execute(
                    "SELECT * FROM images WHERE id=?",
                    (cursor.lastrowid,),
                ).fetchone()

            uploaded.append(row_to_dict(record))

        except HTTPException:
            if destination.exists():
                destination.unlink()
            raise

        except Exception as exc:
            if destination.exists():
                destination.unlink()

            raise HTTPException(
                400,
                f"Could not process {file.filename}: {str(exc)}",
            )

    return uploaded


@app.get("/projects/{pid}/images/{iid}/file")
def get_image_file(pid: int, iid: int):
    record = get_image_or_404(pid, iid)
    path = image_file_path(record)

    if not path.exists():
        raise HTTPException(404, "Image file is missing")

    media_type = (
        mimetypes.guess_type(path.name)[0]
        or "application/octet-stream"
    )

    return FileResponse(
        path,
        media_type=media_type,
        filename=record["filename"],
    )


@app.delete("/projects/{pid}/images/{iid}")
def delete_image(pid: int, iid: int):
    record = get_image_or_404(pid, iid)

    with get_connection() as conn:
        conn.execute(
            "DELETE FROM annotations WHERE project_id=? AND image_id=?",
            (pid, iid),
        )

        conn.execute(
            "DELETE FROM annotation_sessions WHERE project_id=? AND image_id=?",
            (pid, iid),
        )

        conn.execute(
            "DELETE FROM images WHERE id=? AND project_id=?",
            (iid, pid),
        )

    path = image_file_path(record)

    if path.exists():
        path.unlink()

    return {"message": "Image deleted"}


# --------------------------------------------------
# ANNOTATIONS
# --------------------------------------------------

@app.get("/projects/{pid}/images/{iid}/annotations")
def get_annotations(pid: int, iid: int):
    get_image_or_404(pid, iid)

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM annotations
            WHERE project_id=? AND image_id=?
            ORDER BY id
            """,
            (pid, iid),
        ).fetchall()

    result = rows_to_list(rows)

    for annotation in result:
        if annotation.get("points"):
            try:
                annotation["points"] = json.loads(annotation["points"])
            except (TypeError, json.JSONDecodeError):
                pass

    return result


@app.post("/projects/{pid}/images/{iid}/annotations")
def create_annotation(
    pid: int,
    iid: int,
    body: AnnotationCreate,
):
    get_image_or_404(pid, iid)

    if body.width <= 0 or body.height <= 0:
        raise HTTPException(
            400,
            "Annotation width and height must be positive",
        )

    mode = get_annotation_mode(body.source, body.annotation_mode)

    points_json = (
        json.dumps(body.points)
        if body.points is not None
        else None
    )

    coordinates = serialize_coordinates(
        body.x,
        body.y,
        body.width,
        body.height,
    )

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO annotations(
                project_id,
                image_id,
                label_name,
                x,
                y,
                width,
                height,
                points,
                coordinates,
                source,
                annotation_mode,
                confidence,
                created_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                iid,
                body.label_name,
                body.x,
                body.y,
                body.width,
                body.height,
                points_json,
                coordinates,
                body.source,
                mode,
                body.confidence,
                time.time(),
            ),
        )

        record = conn.execute(
            "SELECT * FROM annotations WHERE id=?",
            (cursor.lastrowid,),
        ).fetchone()

    return row_to_dict(record)


@app.put("/projects/{pid}/images/{iid}/annotations/{aid}")
def update_annotation(
    pid: int,
    iid: int,
    aid: int,
    body: AnnotationUpdate,
):
    existing = get_annotation_or_404(pid, iid, aid)

    updates = body.model_dump(exclude_unset=True)

    if not updates:
        return {"message": "Nothing to update"}

    if "points" in updates:
        updates["points"] = (
            json.dumps(updates["points"])
            if updates["points"] is not None
            else None
        )

    new_x = updates.get("x", existing["x"])
    new_y = updates.get("y", existing["y"])
    new_width = updates.get("width", existing["width"])
    new_height = updates.get("height", existing["height"])

    if new_width is not None and new_width <= 0:
        raise HTTPException(400, "Width must be positive")

    if new_height is not None and new_height <= 0:
        raise HTTPException(400, "Height must be positive")

    # Keep the legacy coordinates column synchronized.
    updates["coordinates"] = serialize_coordinates(
        new_x,
        new_y,
        new_width,
        new_height,
    )

    allowed = {
        "label_name",
        "x",
        "y",
        "width",
        "height",
        "points",
        "source",
        "annotation_mode",
        "confidence",
        "coordinates",
    }

    updates = {
        key: value
        for key, value in updates.items()
        if key in allowed
    }

    assignments = ", ".join(
        f"{key}=?" for key in updates
    )

    with get_connection() as conn:
        conn.execute(
            f"""
            UPDATE annotations
            SET {assignments}
            WHERE id=? AND project_id=? AND image_id=?
            """,
            (*updates.values(), aid, pid, iid),
        )

        record = conn.execute(
            "SELECT * FROM annotations WHERE id=?",
            (aid,),
        ).fetchone()

    return row_to_dict(record)


@app.delete("/projects/{pid}/images/{iid}/annotations/{aid}")
def delete_annotation(pid: int, iid: int, aid: int):
    get_annotation_or_404(pid, iid, aid)

    with get_connection() as conn:
        conn.execute(
            """
            DELETE FROM annotations
            WHERE id=? AND project_id=? AND image_id=?
            """,
            (aid, pid, iid),
        )

    return {"message": "Annotation deleted"}


# --------------------------------------------------
# OWLv2 ZERO-SHOT OBJECT DETECTION
# --------------------------------------------------

@app.post("/projects/{pid}/images/{iid}/detect")
def detect_image_objects(
    pid: int,
    iid: int,
    body: DetectRequest,
):
    image_record = get_image_or_404(pid, iid)
    path = image_file_path(image_record)

    if not path.exists():
        raise HTTPException(404, "Image file is missing")

    labels = [
        label.strip()
        for label in body.labels
        if label.strip()
    ]

    if not labels:
        with get_connection() as conn:
            rows = conn.execute(
                """
                SELECT name
                FROM labels
                WHERE project_id=?
                ORDER BY id
                """,
                (pid,),
            ).fetchall()

        labels = [row["name"] for row in rows]

    if not labels:
        raise HTTPException(
            400,
            "Create project labels or provide labels before running AI detection.",
        )

    try:
        predictions = detect_objects(
            str(path),
            labels,
            threshold=body.confidence_threshold,
        )
    except Exception as exc:
        raise HTTPException(
            500,
            f"AI detection failed: {str(exc)}",
        )

    if isinstance(predictions, dict):
        predictions = predictions.get(
            "predictions",
            predictions.get("detections", []),
        )

    if not isinstance(predictions, list):
        raise HTTPException(
            500,
            "The AI detector returned an unexpected response.",
        )

    saved = []

    with get_connection() as conn:
        for prediction in predictions:

            label_name = (
                prediction.get("label")
                or prediction.get("label_name")
                or prediction.get("class_name")
            )

            if not label_name:
                continue

            # Handle OWLv2 nested boxes, bbox dictionaries,
            # and flat coordinate dictionaries.
            box = (
                prediction.get("box")
                or prediction.get("bbox")
                or prediction
            )

            if isinstance(box, (list, tuple)) and len(box) == 4:
                x1, y1, x2, y2 = map(float, box)

                x = x1
                y = y1
                width = x2 - x1
                height = y2 - y1

            elif isinstance(box, dict):
                x = float(box.get("x", 0))
                y = float(box.get("y", 0))
                width = float(box.get("width", 0))
                height = float(box.get("height", 0))

            else:
                continue

            confidence = prediction.get(
                "confidence",
                prediction.get("score"),
            )

            if width <= 0 or height <= 0:
                continue

            # FIX: coordinates is mandatory in the existing database.
            coordinates = serialize_coordinates(
                x,
                y,
                width,
                height,
            )

            cursor = conn.execute(
                """
                INSERT INTO annotations(
                    project_id,
                    image_id,
                    label_name,
                    x,
                    y,
                    width,
                    height,
                    points,
                    coordinates,
                    source,
                    annotation_mode,
                    confidence,
                    created_at
                )
                VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    iid,
                    label_name,
                    x,
                    y,
                    width,
                    height,
                    None,
                    coordinates,
                    "ai",
                    "ai_assisted",
                    confidence,
                    time.time(),
                ),
            )

            record = conn.execute(
                "SELECT * FROM annotations WHERE id=?",
                (cursor.lastrowid,),
            ).fetchone()

            saved.append(row_to_dict(record))

    return {
        "message": "AI detection completed",
        "count": len(saved),
        "predictions": saved,
    }


# --------------------------------------------------
# SAM2 POINT-PROMPTED SEGMENTATION
# --------------------------------------------------

@app.post("/projects/{pid}/images/{iid}/segment")
def segment_image(
    pid: int,
    iid: int,
    body: SegmentRequest,
):
    image_record = get_image_or_404(pid, iid)
    path = image_file_path(image_record)

    if not path.exists():
        raise HTTPException(404, "Image file is missing")

    try:
        result = segment_from_points(
            path,
            body.points,
            body.point_labels,
        )
    except Exception as exc:
        raise HTTPException(
            500,
            f"SAM2 segmentation failed: {str(exc)}",
        )

    mask = result["mask"]
    height, width = mask.shape

    try:
        import cv2

        contours, _ = cv2.findContours(
            mask.astype("uint8"),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            raise HTTPException(422, "SAM2 did not find a usable mask")

        contour = max(contours, key=cv2.contourArea)
        polygon = contour.reshape(-1, 2).tolist()

        if len(polygon) < 3:
            raise HTTPException(
                422,
                "SAM2 mask boundary is too small",
            )

        xs = [point[0] for point in polygon]
        ys = [point[1] for point in polygon]

        x = float(min(xs))
        y = float(min(ys))
        box_width = float(max(xs) - min(xs))
        box_height = float(max(ys) - min(ys))

        if box_width <= 0 or box_height <= 0:
            raise HTTPException(
                422,
                "SAM2 generated an invalid polygon",
            )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            500,
            f"Could not process SAM2 mask: {str(exc)}",
        )

    coordinates = serialize_coordinates(
        x,
        y,
        box_width,
        box_height,
    )

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO annotations(
                project_id,
                image_id,
                label_name,
                x,
                y,
                width,
                height,
                points,
                coordinates,
                source,
                annotation_mode,
                confidence,
                created_at
            )
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                iid,
                body.label_name,
                x,
                y,
                box_width,
                box_height,
                json.dumps(polygon),
                coordinates,
                "sam2",
                "ai_assisted",
                float(result.get("score", 0)),
                time.time(),
            ),
        )

        record = conn.execute(
            "SELECT * FROM annotations WHERE id=?",
            (cursor.lastrowid,),
        ).fetchone()

    return {
        "message": "SAM2 segmentation completed",
        "annotation": row_to_dict(record),
        "mask_width": int(width),
        "mask_height": int(height),
        "score": float(result.get("score", 0)),
    }


# --------------------------------------------------
# MANUAL / AI-ASSISTED ANNOTATION TIMER
# --------------------------------------------------

@app.post("/projects/{pid}/images/{iid}/time/start")
def start_time(
    pid: int,
    iid: int,
    body: TimeStartRequest,
):
    get_image_or_404(pid, iid)

    with get_connection() as conn:
        active = conn.execute(
            """
            SELECT id, started_at, mode
            FROM annotation_sessions
            WHERE project_id=?
              AND image_id=?
              AND ended_at IS NULL
            ORDER BY id DESC
            LIMIT 1
            """,
            (pid, iid),
        ).fetchone()

        now = time.time()

        if active:
            if active["mode"] == body.mode:
                return {
                    "session_id": active["id"],
                    "started_at": active["started_at"],
                    "mode": active["mode"],
                    "already_active": True,
                }

            if active["mode"] == "legacy":
                duration = max(0, now - active["started_at"])

                conn.execute(
                    """
                    UPDATE annotation_sessions
                    SET ended_at=?, duration_seconds=?
                    WHERE id=?
                    """,
                    (now, duration, active["id"]),
                )
            else:
                raise HTTPException(
                    409,
                    "An annotation timer is already active. Stop it before changing mode.",
                )

        cursor = conn.execute(
            """
            INSERT INTO annotation_sessions(
                project_id,
                image_id,
                started_at,
                mode
            )
            VALUES(?, ?, ?, ?)
            """,
            (pid, iid, now, body.mode),
        )

        return {
            "session_id": cursor.lastrowid,
            "started_at": now,
            "mode": body.mode,
            "already_active": False,
        }


@app.post("/projects/{pid}/images/{iid}/time/stop")
def stop_time(
    pid: int,
    iid: int,
    body: TimeStopRequest,
):
    get_image_or_404(pid, iid)

    now = time.time()

    with get_connection() as conn:
        session = conn.execute(
            """
            SELECT *
            FROM annotation_sessions
            WHERE id=? AND project_id=? AND image_id=?
            """,
            (body.session_id, pid, iid),
        ).fetchone()

        if not session:
            raise HTTPException(404, "Timer session not found")

        if session["ended_at"] is not None:
            return {
                "message": "Timer already stopped",
                "duration_seconds": session["duration_seconds"],
                "mode": session["mode"],
            }

        duration = max(0, now - session["started_at"])

        conn.execute(
            """
            UPDATE annotation_sessions
            SET ended_at=?, duration_seconds=?
            WHERE id=?
            """,
            (now, duration, body.session_id),
        )

    return {
        "message": "Timer stopped",
        "session_id": body.session_id,
        "duration_seconds": duration,
        "mode": session["mode"],
    }


# --------------------------------------------------
# PROJECT STATISTICS
# --------------------------------------------------

@app.get("/projects/{pid}/stats")
def project_stats(pid: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        image_count = conn.execute(
            "SELECT COUNT(*) AS count FROM images WHERE project_id=?",
            (pid,),
        ).fetchone()["count"]

        label_count = conn.execute(
            "SELECT COUNT(*) AS count FROM labels WHERE project_id=?",
            (pid,),
        ).fetchone()["count"]

        annotation_count = conn.execute(
            "SELECT COUNT(*) AS count FROM annotations WHERE project_id=?",
            (pid,),
        ).fetchone()["count"]

        manual_count = conn.execute(
            """
            SELECT COUNT(*) AS count
            FROM annotations
            WHERE project_id=? AND annotation_mode='manual'
            """,
            (pid,),
        ).fetchone()["count"]

        ai_count = conn.execute(
            """
            SELECT COUNT(*) AS count
            FROM annotations
            WHERE project_id=? AND annotation_mode='ai_assisted'
            """,
            (pid,),
        ).fetchone()["count"]

        session_rows = conn.execute(
            """
            SELECT mode, SUM(duration_seconds) AS total_seconds
            FROM annotation_sessions
            WHERE project_id=? AND ended_at IS NOT NULL
            GROUP BY mode
            """,
            (pid,),
        ).fetchall()

    time_by_mode = {
        "manual": 0.0,
        "ai_assisted": 0.0,
        "legacy": 0.0,
    }

    for row in session_rows:
        mode = row["mode"] or "legacy"

        if mode not in time_by_mode:
            mode = "legacy"

        time_by_mode[mode] = float(row["total_seconds"] or 0)

    return {
        "image_count": image_count,
        "label_count": label_count,
        "annotation_count": annotation_count,
        "manual_annotation_count": manual_count,
        "ai_assisted_annotation_count": ai_count,
        "manual_time_seconds": time_by_mode["manual"],
        "ai_assisted_time_seconds": time_by_mode["ai_assisted"],
        "total_time_seconds": sum(time_by_mode.values()),
    }


# --------------------------------------------------
# MANUAL VS AI-ASSISTED COMPARISON
# --------------------------------------------------

@app.get("/projects/{pid}/comparison")
def compare_annotation_workflows(pid: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        session_rows = conn.execute(
            """
            SELECT
                mode,
                COUNT(*) AS session_count,
                COUNT(DISTINCT image_id) AS timed_image_count,
                SUM(duration_seconds) AS total_seconds
            FROM annotation_sessions
            WHERE project_id=?
              AND ended_at IS NOT NULL
              AND mode IN ('manual', 'ai_assisted')
            GROUP BY mode
            """,
            (pid,),
        ).fetchall()

        annotation_rows = conn.execute(
            """
            SELECT
                annotation_mode,
                COUNT(*) AS annotation_count,
                COUNT(DISTINCT image_id) AS image_count
            FROM annotations
            WHERE project_id=?
              AND annotation_mode IN ('manual', 'ai_assisted')
            GROUP BY annotation_mode
            """,
            (pid,),
        ).fetchall()

    result = {
        "manual": {
            "session_count": 0,
            "total_seconds": 0.0,
            "annotation_count": 0,
            "image_count": 0,
            "timed_image_count": 0,
            "average_seconds_per_image": 0.0,
        },
        "ai_assisted": {
            "session_count": 0,
            "total_seconds": 0.0,
            "annotation_count": 0,
            "image_count": 0,
            "timed_image_count": 0,
            "average_seconds_per_image": 0.0,
        },
    }

    for row in session_rows:
        mode = row["mode"]

        result[mode]["session_count"] = row["session_count"]
        result[mode]["timed_image_count"] = row["timed_image_count"]
        result[mode]["total_seconds"] = float(row["total_seconds"] or 0)

    for row in annotation_rows:
        mode = row["annotation_mode"]

        result[mode]["annotation_count"] = row["annotation_count"]
        result[mode]["image_count"] = row["image_count"]

    for mode in ("manual", "ai_assisted"):
        timed_images = result[mode]["timed_image_count"]

        if timed_images > 0:
            result[mode]["average_seconds_per_image"] = (
                result[mode]["total_seconds"] / timed_images
            )

    manual_total = result["manual"]["total_seconds"]
    ai_total = result["ai_assisted"]["total_seconds"]

    manual_average = result["manual"]["average_seconds_per_image"]
    ai_average = result["ai_assisted"]["average_seconds_per_image"]

    total_time_difference = manual_total - ai_total

    if (
        result["manual"]["timed_image_count"] > 0
        and result["ai_assisted"]["timed_image_count"] > 0
    ):
        time_saved_per_image = manual_average - ai_average

        time_saved_percent = (
            (time_saved_per_image / manual_average) * 100
            if manual_average > 0
            else None
        )
    else:
        time_saved_per_image = None
        time_saved_percent = None

    return {
        **result,
        "time_saved_seconds": total_time_difference,
        "time_saved_per_image_seconds": time_saved_per_image,
        "time_saved_percent": time_saved_percent,
        "comparison_note": (
            "Average annotation time is calculated using completed timer "
            "sessions and the number of distinct images timed in each mode. "
            "For a fair comparison, use the same images in both modes."
        ),
    }


# --------------------------------------------------
# ANNOTATION EVALUATION
# --------------------------------------------------

def calculate_iou(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b

    ax2 = ax1 + aw
    ay2 = ay1 + ah

    bx2 = bx1 + bw
    by2 = by1 + bh

    intersection_x1 = max(ax1, bx1)
    intersection_y1 = max(ay1, by1)

    intersection_x2 = min(ax2, bx2)
    intersection_y2 = min(ay2, by2)

    intersection_width = max(0, intersection_x2 - intersection_x1)
    intersection_height = max(0, intersection_y2 - intersection_y1)

    intersection = intersection_width * intersection_height

    area_a = max(0, aw) * max(0, ah)
    area_b = max(0, bw) * max(0, bh)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


@app.get("/projects/{pid}/evaluation")
def evaluate_project(
    pid: int,
    iou_threshold: float = 0.5,
):
    get_project_or_404(pid)

    if not 0 < iou_threshold <= 1:
        raise HTTPException(400, "IoU threshold must be between 0 and 1")

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM annotations
            WHERE project_id=?
            ORDER BY image_id, id
            """,
            (pid,),
        ).fetchall()

    annotations = rows_to_list(rows)
    by_image = {}

    for annotation in annotations:
        by_image.setdefault(annotation["image_id"], []).append(annotation)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    image_results = []

    for image_id, items in by_image.items():
        ground_truth = [
            item
            for item in items
            if item.get("source") in ("manual", "ground_truth")
            and item.get("annotation_mode") != "ai_assisted"
        ]

        predictions = [
            item
            for item in items
            if item.get("source") in ("ai", "sam2", "ai_assisted")
        ]

        matched_gt = set()
        tp = 0
        fp = 0

        for prediction in predictions:
            best_iou = 0
            best_index = None

            for index, truth in enumerate(ground_truth):
                if index in matched_gt:
                    continue

                if prediction["label_name"] != truth["label_name"]:
                    continue

                iou = calculate_iou(
                    (
                        prediction["x"],
                        prediction["y"],
                        prediction["width"],
                        prediction["height"],
                    ),
                    (
                        truth["x"],
                        truth["y"],
                        truth["width"],
                        truth["height"],
                    ),
                )

                if iou > best_iou:
                    best_iou = iou
                    best_index = index

            if best_index is not None and best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_index)
            else:
                fp += 1

        fn = len(ground_truth) - len(matched_gt)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        image_results.append({
            "image_id": image_id,
            "ground_truth_count": len(ground_truth),
            "prediction_count": len(predictions),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
        })

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp
        else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return {
        "iou_threshold": iou_threshold,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "images": image_results,
        "note": (
            "This evaluation compares AI/SAM2 annotations against annotations "
            "marked manual or ground_truth. It is meaningful only when those "
            "manual annotations are independently checked reference annotations."
        ),
    }


# --------------------------------------------------
# EXPORT HELPERS
# --------------------------------------------------

def get_export_data(pid: int):
    get_project_or_404(pid)

    with get_connection() as conn:
        images = conn.execute(
            """
            SELECT *
            FROM images
            WHERE project_id=?
            ORDER BY id
            """,
            (pid,),
        ).fetchall()

        annotations = conn.execute(
            """
            SELECT *
            FROM annotations
            WHERE project_id=?
            ORDER BY id
            """,
            (pid,),
        ).fetchall()

        labels = conn.execute(
            """
            SELECT *
            FROM labels
            WHERE project_id=?
            ORDER BY id
            """,
            (pid,),
        ).fetchall()

    return (
        rows_to_list(images),
        rows_to_list(annotations),
        rows_to_list(labels),
    )


def create_export_zip(pid: int, export_type: str):
    images, annotations, labels = get_export_data(pid)

    export_path = (
        EXPORT_DIR
        / f"project_{pid}_{export_type}_{uuid.uuid4().hex[:8]}.zip"
    )

    label_names = [label["name"] for label in labels]

    label_to_id = {
        name: index
        for index, name in enumerate(label_names)
    }

    annotations_by_image = {}

    for annotation in annotations:
        annotations_by_image.setdefault(
            annotation["image_id"],
            [],
        ).append(annotation)

    with zipfile.ZipFile(
        export_path,
        "w",
        zipfile.ZIP_DEFLATED,
    ) as archive:

        if export_type == "coco":
            coco = {
                "images": [],
                "annotations": [],
                "categories": [],
            }

            for index, name in enumerate(label_names):
                coco["categories"].append({
                    "id": index + 1,
                    "name": name,
                    "supercategory": "object",
                })

            annotation_id = 1

            for image in images:
                coco["images"].append({
                    "id": image["id"],
                    "file_name": image["filename"],
                    "width": image["width"],
                    "height": image["height"],
                })

                for annotation in annotations_by_image.get(image["id"], []):
                    if annotation["label_name"] not in label_to_id:
                        continue

                    coco["annotations"].append({
                        "id": annotation_id,
                        "image_id": image["id"],
                        "category_id": label_to_id[annotation["label_name"]] + 1,
                        "bbox": [
                            annotation["x"],
                            annotation["y"],
                            annotation["width"],
                            annotation["height"],
                        ],
                        "area": annotation["width"] * annotation["height"],
                        "iscrowd": 0,
                    })

                    annotation_id += 1

            archive.writestr(
                "annotations.json",
                json.dumps(coco, indent=2),
            )

            for image in images:
                source = image_file_path(image)

                if source.exists():
                    archive.write(source, f"images/{image['filename']}")

        elif export_type == "yolo":
            archive.writestr("classes.txt", "\n".join(label_names))

            for image in images:
                width = image["width"]
                height = image["height"]

                if not width or not height:
                    continue

                lines = []

                for annotation in annotations_by_image.get(image["id"], []):
                    label = annotation["label_name"]

                    if label not in label_to_id:
                        continue

                    center_x = annotation["x"] + annotation["width"] / 2
                    center_y = annotation["y"] + annotation["height"] / 2

                    lines.append(
                        f"{label_to_id[label]} "
                        f"{center_x / width:.6f} "
                        f"{center_y / height:.6f} "
                        f"{annotation['width'] / width:.6f} "
                        f"{annotation['height'] / height:.6f}"
                    )

                archive.writestr(
                    f"labels/{Path(image['filename']).stem}.txt",
                    "\n".join(lines),
                )

                source = image_file_path(image)

                if source.exists():
                    archive.write(source, f"images/{image['filename']}")

        elif export_type == "voc":
            for image in images:
                root = ET.Element("annotation")

                ET.SubElement(root, "filename").text = image["filename"]

                size_node = ET.SubElement(root, "size")

                ET.SubElement(size_node, "width").text = str(image["width"])
                ET.SubElement(size_node, "height").text = str(image["height"])
                ET.SubElement(size_node, "depth").text = "3"

                for annotation in annotations_by_image.get(image["id"], []):
                    image_node = ET.SubElement(root, "object")

                    ET.SubElement(
                        image_node,
                        "name",
                    ).text = annotation["label_name"]

                    ET.SubElement(
                        image_node,
                        "pose",
                    ).text = "Unspecified"

                    ET.SubElement(image_node, "truncated").text = "0"
                    ET.SubElement(image_node, "difficult").text = "0"

                    box = ET.SubElement(image_node, "bndbox")

                    ET.SubElement(box, "xmin").text = str(int(annotation["x"]))
                    ET.SubElement(box, "ymin").text = str(int(annotation["y"]))

                    ET.SubElement(box, "xmax").text = str(
                        int(annotation["x"] + annotation["width"])
                    )

                    ET.SubElement(box, "ymax").text = str(
                        int(annotation["y"] + annotation["height"])
                    )

                xml_bytes = ET.tostring(
                    root,
                    encoding="utf-8",
                    xml_declaration=True,
                )

                archive.writestr(
                    f"Annotations/{Path(image['filename']).stem}.xml",
                    xml_bytes,
                )

                source = image_file_path(image)

                if source.exists():
                    archive.write(
                        source,
                        f"JPEGImages/{image['filename']}",
                    )

    return export_path


# --------------------------------------------------
# EXPORT ENDPOINTS
# --------------------------------------------------

@app.get("/projects/{pid}/export/{export_type}")
def export_project(pid: int, export_type: str):
    if export_type not in ("coco", "yolo", "voc"):
        raise HTTPException(
            400,
            "Export type must be coco, yolo, or voc",
        )

    try:
        export_path = create_export_zip(pid, export_type)
    except Exception as exc:
        raise HTTPException(500, f"Export failed: {str(exc)}")

    return FileResponse(
        export_path,
        media_type="application/zip",
        filename=export_path.name,
    )


# --------------------------------------------------
# RUN DIRECTLY
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8001,
        reload=True,
    )
