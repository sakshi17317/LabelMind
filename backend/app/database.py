
from pathlib import Path
import json
import sqlite3

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "labelmind.db"


def get_connection():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def add_column(conn, table, column, declaration):
    columns = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})")
    }

    if column not in columns:
        conn.execute(
            f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
        )


def initialize_database():
    with get_connection() as conn:

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            description TEXT DEFAULT '',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS labels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL,
            name TEXT NOT NULL,
            color TEXT DEFAULT '#7c8cff',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
            UNIQUE(project_id, name)
        );

        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            stored_path TEXT NOT NULL,
            width INTEGER,
            height INTEGER,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL,
            label_id INTEGER,
            annotation_type TEXT NOT NULL DEFAULT 'bbox',
            coordinates TEXT NOT NULL DEFAULT '{}',
            source TEXT NOT NULL DEFAULT 'manual',
            confidence REAL,
            status TEXT NOT NULL DEFAULT 'accepted',
            annotation_mode TEXT NOT NULL DEFAULT 'legacy',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE,
            FOREIGN KEY(label_id) REFERENCES labels(id) ON DELETE SET NULL
        );

        CREATE TABLE IF NOT EXISTS annotation_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL,
            image_id INTEGER NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL,
            duration_seconds REAL DEFAULT 0,
            mode TEXT NOT NULL DEFAULT 'legacy',
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
            FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
        );
        """)

        # Ensure image columns exist in older databases.
        image_columns = {
            "created_at": "TEXT",
            "uploaded_at": "REAL",
            "width": "INTEGER",
            "height": "INTEGER",
            "filename": "TEXT",
            "stored_path": "TEXT",
        }

        for column, declaration in image_columns.items():
            add_column(conn, "images", column, declaration)

        # Ensure annotation columns expected by main.py exist.
        annotation_columns = {
            "image_id": "INTEGER",
            "label_id": "INTEGER",
            "project_id": "INTEGER",
            "label_name": "TEXT",
            "x": "REAL DEFAULT 0",
            "y": "REAL DEFAULT 0",
            "width": "REAL DEFAULT 0",
            "height": "REAL DEFAULT 0",
            "points": "TEXT",
            "annotation_type": "TEXT DEFAULT 'bbox'",
            "coordinates": "TEXT DEFAULT '{}'",
            "source": "TEXT DEFAULT 'manual'",
            "confidence": "REAL",
            "status": "TEXT DEFAULT 'accepted'",
            "annotation_mode": "TEXT DEFAULT 'legacy'",
            "created_at": "TEXT",
            "updated_at": "TEXT",
        }

        for column, declaration in annotation_columns.items():
            add_column(conn, "annotations", column, declaration)

        add_column(
            conn,
            "annotation_sessions",
            "mode",
            "TEXT DEFAULT 'legacy'"
        )

        # Fill missing image timestamps.
        conn.execute("""
            UPDATE images
            SET created_at = CURRENT_TIMESTAMP
            WHERE created_at IS NULL
        """)

        conn.execute("""
            UPDATE images
            SET uploaded_at = CAST(strftime('%s', created_at) AS REAL)
            WHERE uploaded_at IS NULL
              AND created_at IS NOT NULL
        """)

        # Migrate existing annotation data.
        rows = conn.execute("""
            SELECT
                a.id,
                a.image_id,
                a.label_id,
                a.coordinates,
                a.annotation_type,
                a.created_at,
                a.updated_at,
                i.project_id,
                l.name AS existing_label_name
            FROM annotations a
            LEFT JOIN images i ON i.id = a.image_id
            LEFT JOIN labels l ON l.id = a.label_id
        """).fetchall()

        for row in rows:
            try:
                coords = json.loads(row["coordinates"] or "{}")
                if not isinstance(coords, dict):
                    coords = {}
            except (TypeError, json.JSONDecodeError):
                coords = {}

            nested = coords.get("coordinates")
            if isinstance(nested, dict):
                coords = nested

            x = coords.get("x", 0)
            y = coords.get("y", 0)
            width = coords.get("width", 0)
            height = coords.get("height", 0)
            points = coords.get("points")

            points_json = (
                json.dumps(points)
                if points is not None
                else None
            )

            conn.execute("""
                UPDATE annotations
                SET
                    project_id = COALESCE(project_id, ?),
                    label_name = COALESCE(
                        NULLIF(label_name, ''),
                        ?
                    ),
                    x = COALESCE(x, ?),
                    y = COALESCE(y, ?),
                    width = COALESCE(width, ?),
                    height = COALESCE(height, ?),
                    points = COALESCE(points, ?),
                    annotation_type = COALESCE(
                        annotation_type,
                        'bbox'
                    ),
                    created_at = COALESCE(created_at, ?),
                    updated_at = COALESCE(updated_at, ?)
                WHERE id = ?
            """, (
                row["project_id"],
                row["existing_label_name"] or "Object",
                x,
                y,
                width,
                height,
                points_json,
                row["created_at"],
                row["updated_at"],
                row["id"],
            ))

        conn.execute("""
            UPDATE annotations
            SET created_at = CURRENT_TIMESTAMP
            WHERE created_at IS NULL
        """)

        conn.execute("""
            UPDATE annotations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE updated_at IS NULL
        """)

        conn.commit()
