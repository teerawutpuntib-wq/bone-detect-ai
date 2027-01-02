from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import hmac
import html
import io
import json
import logging
import os
import queue
import re
import secrets
import smtplib
import sqlite3
import ssl
import time
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None  # type: ignore[assignment]
    dict_row = None  # type: ignore[assignment]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("yolo26-api")

BASE_DIR = Path(__file__).resolve().parent


def _load_local_dotenv() -> None:
    """Zero-dependency loader for optional local .env file (never overrides existing env vars)."""
    env_file = BASE_DIR / ".env"
    if not env_file.is_file():
        return
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError as exc:
        logger.warning("Could not read .env file: %s", exc)


_load_local_dotenv()

DEFAULT_MODEL_CANDIDATES = ("best.onnx", "best (1).onnx", "best.pt", "best (1).pt")
DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "elbow positive",
    1: "fingers positive",
    2: "forearm fracture",
    3: "humerus fracture",
    4: "humerus",
    5: "shoulder fracture",
    6: "wrist positive",
}


def resolve_db_path() -> Path:
    """Resolve writable SQLite database path (env DB_PATH, /app/data, or /tmp fallback)."""
    env_db = os.getenv("DB_PATH")
    if env_db:
        path = Path(env_db)
        return path if path.is_absolute() else BASE_DIR / path

    default_path = BASE_DIR / "data" / "bone_detect.db"
    try:
        default_path.parent.mkdir(parents=True, exist_ok=True)
        test_file = default_path.parent / ".write_test"
        test_file.touch(exist_ok=True)
        test_file.unlink(missing_ok=True)
        return default_path
    except OSError:
        fallback = Path("/tmp/bone_detect.db")
        logger.warning("Data directory not writable; falling back to %s", fallback)
        return fallback


DB_PATH = resolve_db_path()
_RAW_DATABASE_URL = (os.getenv("DATABASE_URL") or "").strip()
DATABASE_URL = (
    "postgresql://" + _RAW_DATABASE_URL[len("postgres://") :]
    if _RAW_DATABASE_URL.startswith("postgres://")
    else _RAW_DATABASE_URL
)
USE_POSTGRES = DATABASE_URL.startswith("postgresql://")
DB_BACKEND = "postgresql" if USE_POSTGRES else "sqlite"
_PG_POOL: queue.LifoQueue[tuple[Any, float]] = queue.LifoQueue(maxsize=4)

ADMIN_USERNAME = "Dream516"
ADMIN_PASSWORD = "dream516"
ROLE_RANKS: dict[str, int] = {"user": 1, "co_admin": 2, "admin": 3}
VALID_ROLES: set[str] = set(ROLE_RANKS.keys())
ONLINE_WINDOW_SECONDS = 45

# OAuth / Social Login & Gmail SMTP OTP Configuration (Set in Render or Local .env)
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
APPLE_CLIENT_ID = os.getenv("APPLE_CLIENT_ID", "").strip()
APPLE_REDIRECT_URI = os.getenv("APPLE_REDIRECT_URI", "").strip()
_APPLE_JWKS_CACHE: dict[str, Any] = {"keys": [], "fetched_at": 0.0}
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_SHA256_DER_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")

OTP_EXPIRE_SECONDS = 600  # 10 minutes
OTP_COOLDOWN_SECONDS = 60  # 1 minute between resend requests
OTP_MAX_ATTEMPTS = 5
OTP_DIGITS = 6
_OTP_PEPPER = os.getenv("OTP_SECRET", "").strip() or "bone-detect-ai-otp-v1"
_GUEST_TOKEN_SECRET = os.getenv("GUEST_TOKEN_SECRET", "").strip() or _OTP_PEPPER
GUEST_TOKEN_TTL_SECONDS = 43200  # 12 hours (stateless, zero DB writes)


def _create_guest_token() -> str:
    exp = int(time.time()) + GUEST_TOKEN_TTL_SECONDS
    payload = f"guest.{exp}"
    sig = hmac.new(_GUEST_TOKEN_SECRET.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{sig}"


def _is_valid_guest_token(token: str) -> bool:
    if not token or not token.startswith("guest."):
        return False
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != "guest" or not parts[1].isdigit():
        return False
    exp = int(parts[1])
    if exp <= int(time.time()):
        return False
    payload = f"guest.{parts[1]}"
    expected = hmac.new(_GUEST_TOKEN_SECRET.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(parts[2], expected)


def _build_guest_user_dict() -> dict[str, Any]:
    now = _utc_now_iso()
    return {
        "id": 0,
        "account_code": "GUEST",
        "username": "guest",
        "role": "user",
        "is_active": True,
        "created_at": now,
        "full_name": "ผู้ใช้งานด่วน (Guest)",
        "gender": "",
        "birth_date": "",
        "phone": "",
        "email": "",
        "organization": "",
        "position": "",
        "bio": "",
        "avatar_data_url": "",
        "last_seen_at": now,
        "auth_provider": "guest",
        "is_guest": True,
    }


def _get_smtp_config() -> dict[str, Any]:
    webhook_url = os.getenv("OTP_WEBHOOK_URL", "").strip()
    webhook_secret = os.getenv("OTP_WEBHOOK_SECRET", "").strip()
    host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    port_raw = os.getenv("SMTP_PORT", "465").strip()
    port = int(port_raw) if port_raw.isdigit() else 465
    user = os.getenv("SMTP_USER", "").strip()
    # Gmail App Passwords are displayed with spaces (xxxx xxxx xxxx xxxx); strip them automatically.
    password = re.sub(r"\s+", "", os.getenv("SMTP_APP_PASSWORD", ""))
    from_name = os.getenv("SMTP_FROM_NAME", "Bone Detect AI").strip() or "Bone Detect AI"
    webhook_ready = bool(webhook_url.startswith("https://") and webhook_secret)
    smtp_ready = bool(user and password)
    mode = "webhook" if webhook_ready else ("smtp" if smtp_ready else "none")
    return {
        "mode": mode,
        "webhook_url": webhook_url,
        "webhook_secret": webhook_secret,
        "webhook_configured": webhook_ready,
        "smtp_configured": smtp_ready,
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "from_name": from_name,
        "configured": webhook_ready or smtp_ready,
    }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_root_admin_username(username: str | None) -> bool:
    return bool(username) and str(username).strip().lower() == ADMIN_USERNAME.lower()


def _compute_is_online(last_seen_at: str | None, has_active_session: bool) -> bool:
    if not has_active_session or not last_seen_at:
        return False
    try:
        dt = datetime.fromisoformat(last_seen_at)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - dt).total_seconds()
        return age <= ONLINE_WINDOW_SECONDS
    except ValueError:
        return False


def resolve_model_path() -> Path:
    """Resolve the YOLO model weights path from env var, local directory, or MODEL_URL."""
    env_path = os.getenv("MODEL_PATH")
    if env_path:
        path = Path(env_path)
        return path if path.is_absolute() else BASE_DIR / path

    for filename in DEFAULT_MODEL_CANDIDATES:
        candidate = BASE_DIR / filename
        if candidate.is_file():
            return candidate

    model_url = os.getenv("MODEL_URL", "").strip()
    if model_url:
        target = BASE_DIR / ("best.onnx" if model_url.lower().endswith(".onnx") else "best.pt")
        logger.info("Downloading YOLO model from %s -> %s", model_url, target)
        urllib.request.urlretrieve(model_url, target)
        return target

    return BASE_DIR / "best.onnx"


class OnnxYoloDetector:
    """Ultra-low-RAM ONNX Runtime YOLO detector (no PyTorch/Ultralytics needed in cloud)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        env_threads = os.getenv("ORT_INTRA_THREADS", "").strip()
        opts.intra_op_num_threads = int(env_threads) if env_threads.isdigit() and int(env_threads) > 0 else 1
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.imgsz = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 640
        self.names = self._load_class_names()

    def _load_class_names(self) -> dict[int, str]:
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("names")
        if raw:
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, list):
                    return {i: str(v) for i, v in enumerate(parsed)}
            except Exception:
                pass
        return dict(DEFAULT_CLASS_NAMES)

    def _letterbox(self, rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        orig_h, orig_w = rgb.shape[:2]
        scale = min(self.imgsz / orig_h, self.imgsz / orig_w)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        dw = (self.imgsz - new_w) / 2.0
        dh = (self.imgsz - new_h) / 2.0

        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        tensor = padded.astype(np.float32) * (1.0 / 255.0)
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]
        return np.ascontiguousarray(tensor), scale, left, top

    def detect(self, image: Image.Image, conf: float, iou: float) -> list[Detection]:
        rgb = np.asarray(image, dtype=np.uint8)
        orig_h, orig_w = rgb.shape[:2]
        tensor, scale, pad_left, pad_top = self._letterbox(rgb)

        raw_out = self.session.run(None, {self.input_name: tensor})[0]
        arr = np.squeeze(raw_out, axis=0)

        detections: list[Detection] = []
        if arr.ndim == 2 and arr.shape[1] == 6:
            mask = arr[:, 4] >= conf
            for row in arr[mask]:
                x1 = max(0.0, min(orig_w, (float(row[0]) - pad_left) / scale))
                y1 = max(0.0, min(orig_h, (float(row[1]) - pad_top) / scale))
                x2 = max(0.0, min(orig_w, (float(row[2]) - pad_left) / scale))
                y2 = max(0.0, min(orig_h, (float(row[3]) - pad_top) / scale))
                cls_id = int(row[5])
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=self.names.get(cls_id, str(cls_id)),
                        confidence=round(float(row[4]), 4),
                        bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    )
                )
            detections.sort(key=lambda d: d.confidence, reverse=True)
            return detections

        if arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
            arr = arr.T

        if arr.ndim != 2 or arr.shape[1] < 5:
            return detections

        class_scores = arr[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(cls_ids)), cls_ids]
        keep = scores >= conf
        if not np.any(keep):
            return detections

        kept_boxes = arr[keep, :4]
        kept_scores = scores[keep]
        kept_cls = cls_ids[keep]

        half_w = kept_boxes[:, 2] * 0.5
        half_h = kept_boxes[:, 3] * 0.5
        x1 = np.clip((kept_boxes[:, 0] - half_w - pad_left) / scale, 0.0, float(orig_w))
        y1 = np.clip((kept_boxes[:, 1] - half_h - pad_top) / scale, 0.0, float(orig_h))
        x2 = np.clip((kept_boxes[:, 0] + half_w - pad_left) / scale, 0.0, float(orig_w))
        y2 = np.clip((kept_boxes[:, 1] + half_h - pad_top) / scale, 0.0, float(orig_h))

        max_wh = 7680.0
        nms_boxes = [
            [
                float(x1[i] + kept_cls[i] * max_wh),
                float(y1[i] + kept_cls[i] * max_wh),
                float(max(0.0, x2[i] - x1[i])),
                float(max(0.0, y2[i] - y1[i])),
            ]
            for i in range(len(kept_scores))
        ]
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            [float(s) for s in kept_scores],
            score_threshold=float(conf),
            nms_threshold=float(iou),
        )
        if len(indices) == 0:
            return detections

        flat_indices = np.asarray(indices).reshape(-1).tolist()
        for idx in flat_indices:
            cls_id = int(kept_cls[idx])
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=self.names.get(cls_id, str(cls_id)),
                    confidence=round(float(kept_scores[idx]), 4),
                    bbox=[
                        round(float(x1[idx]), 2),
                        round(float(y1[idx]), 2),
                        round(float(x2[idx]), 2),
                        round(float(y2[idx]), 2),
                    ],
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


def _draw_detections_bgr(image: Image.Image, detections: list[Detection]) -> np.ndarray:
    """Draw clean medical bounding boxes and labels directly via OpenCV."""
    bgr = cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    thickness = max(2, int(round(min(h, w) / 260)))
    font_scale = max(0.5, min(1.0, min(h, w) / 700.0))

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        color = (68, 68, 239) if det.confidence >= 0.5 else (11, 158, 245)
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1))
        label_y = max(th + 8, y1)
        cv2.rectangle(
            bgr,
            (x1, label_y - th - 8),
            (min(w - 1, x1 + tw + 10), label_y),
            color,
            -1,
        )
        cv2.putText(
            bgr,
            label,
            (x1 + 5, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            lineType=cv2.LINE_AA,
        )
    return bgr


def _sqlite_to_pg_sql(sql: str) -> str:
    """Convert SQLite '?' placeholders to PostgreSQL '%s' outside string literals."""
    out: list[str] = []
    in_single_quote = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single_quote and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single_quote = not in_single_quote
        elif ch == "%" and not in_single_quote:
            out.append("%%")
        elif ch == "?" and not in_single_quote:
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _open_pg_raw_connection() -> Any:
    if psycopg is None or dict_row is None:
        raise RuntimeError(
            "DATABASE_URL is configured for PostgreSQL, but 'psycopg[binary]' is not installed."
        )
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            return psycopg.connect(
                DATABASE_URL,
                row_factory=dict_row,
                connect_timeout=15,
                prepare_threshold=None,
                keepalives=1,
                keepalives_idle=30,
                keepalives_interval=10,
                keepalives_count=5,
            )
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.8)
    raise RuntimeError(f"Unable to connect to PostgreSQL database: {last_exc}") from last_exc


class DatabaseConnection:
    """Unified lightweight wrapper supporting local SQLite and permanent Cloud PostgreSQL."""

    def __init__(self, raw_conn: Any, is_postgres: bool) -> None:
        self._conn = raw_conn
        self.is_postgres = is_postgres

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> Any:
        if self.is_postgres:
            pg_sql = _sqlite_to_pg_sql(sql)
            return self._conn.execute(pg_sql, params or None)
        return self._conn.execute(sql, params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        if self.is_postgres:
            try:
                if not self._conn.closed:
                    self._conn.rollback()
                    _PG_POOL.put_nowait((self._conn, time.monotonic()))
                    return
            except queue.Full:
                pass
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
        else:
            try:
                self._conn.close()
            except Exception:
                pass

    def __enter__(self) -> DatabaseConnection:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            try:
                self._conn.rollback()
            except Exception:
                pass
            try:
                self._conn.close()
            except Exception:
                pass
            return
        self.close()


def insert_returning_id(
    conn: DatabaseConnection, sql: str, params: tuple[Any, ...] | list[Any] = ()
) -> int:
    """Execute an INSERT statement and return the newly generated primary key id."""
    stmt = f"{sql.rstrip().rstrip(';')} RETURNING id"
    row = conn.execute(stmt, params).fetchone()
    if row is None:
        raise RuntimeError("INSERT ... RETURNING id returned no row")
    return int(row["id"])


def get_db_connection() -> DatabaseConnection:
    """Open a PostgreSQL (when DATABASE_URL is set) or local SQLite database connection."""
    if USE_POSTGRES:
        now = time.monotonic()
        while True:
            try:
                raw_conn, last_used = _PG_POOL.get_nowait()
            except queue.Empty:
                break
            try:
                if raw_conn.closed:
                    continue
                if now - last_used > 45.0:
                    raw_conn.execute("SELECT 1").fetchone()
                    raw_conn.rollback()
                return DatabaseConnection(raw_conn, is_postgres=True)
            except Exception:
                try:
                    raw_conn.close()
                except Exception:
                    pass
        return DatabaseConnection(_open_pg_raw_connection(), is_postgres=True)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return DatabaseConnection(conn, is_postgres=False)


def _get_table_columns(conn: DatabaseConnection, table_name: str) -> set[str]:
    if conn.is_postgres:
        rows = conn.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = ?
            """,
            (table_name,),
        ).fetchall()
        return {str(row["column_name"]) for row in rows}
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row["name"]) for row in rows}


def init_database() -> None:
    """Initialize SQLite or PostgreSQL tables, default settings, and seeded admin account."""
    pk_def = "SERIAL PRIMARY KEY" if USE_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real_def = "DOUBLE PRECISION" if USE_POSTGRES else "REAL"
    logger.info("Initializing database backend: %s", DB_BACKEND)

    schema_statements = (
        f"""
        CREATE TABLE IF NOT EXISTS users (
            id {pk_def},
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS scan_records (
            id {pk_def},
            user_id INTEGER NOT NULL,
            filename TEXT,
            image_width INTEGER NOT NULL,
            image_height INTEGER NOT NULL,
            conf_used {real_def} NOT NULL,
            detection_count INTEGER NOT NULL,
            max_confidence {real_def} NOT NULL,
            predictions_json TEXT NOT NULL,
            original_image_b64 TEXT NOT NULL,
            annotated_image_b64 TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS friendships (
            id {pk_def},
            requester_id INTEGER NOT NULL,
            addressee_id INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(requester_id, addressee_id),
            FOREIGN KEY (requester_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (addressee_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS messages (
            id {pk_def},
            sender_id INTEGER NOT NULL,
            receiver_id INTEGER NOT NULL,
            content TEXT NOT NULL DEFAULT '',
            shared_record_id INTEGER,
            is_read INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (sender_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (receiver_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (shared_record_id) REFERENCES scan_records(id) ON DELETE SET NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_messages_pair ON messages(sender_id, receiver_id, id)",
        "CREATE INDEX IF NOT EXISTS idx_messages_receiver_unread ON messages(receiver_id, is_read)",
        f"""
        CREATE TABLE IF NOT EXISTS password_reset_otps (
            id {pk_def},
            user_id INTEGER NOT NULL,
            email TEXT NOT NULL,
            otp_hash TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            expires_at TEXT NOT NULL,
            used INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_reset_otps_email ON password_reset_otps(email, used, id)",
    )

    with get_db_connection() as conn:
        for stmt in schema_statements:
            conn.execute(stmt)

        conn.execute(
            "INSERT INTO system_settings (key, value) VALUES ('default_conf', '0.30') ON CONFLICT (key) DO NOTHING"
        )
        conn.execute(
            "INSERT INTO system_settings (key, value) VALUES ('allow_registration', '1') ON CONFLICT (key) DO NOTHING"
        )

        # Safe non-destructive migration for user profile & account ID columns
        existing_cols = _get_table_columns(conn, "users")
        profile_columns = (
            ("account_code", "TEXT NOT NULL DEFAULT ''"),
            ("full_name", "TEXT NOT NULL DEFAULT ''"),
            ("gender", "TEXT NOT NULL DEFAULT ''"),
            ("birth_date", "TEXT NOT NULL DEFAULT ''"),
            ("phone", "TEXT NOT NULL DEFAULT ''"),
            ("email", "TEXT NOT NULL DEFAULT ''"),
            ("organization", "TEXT NOT NULL DEFAULT ''"),
            ("position", "TEXT NOT NULL DEFAULT ''"),
            ("bio", "TEXT NOT NULL DEFAULT ''"),
            ("avatar_data_url", "TEXT NOT NULL DEFAULT ''"),
            ("last_seen_at", "TEXT NOT NULL DEFAULT ''"),
            ("auth_provider", "TEXT NOT NULL DEFAULT 'local'"),
            ("provider_sub", "TEXT NOT NULL DEFAULT ''"),
        )
        for col_name, col_def in profile_columns:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_def}")

        session_cols = _get_table_columns(conn, "sessions")
        if "last_seen_at" not in session_cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN last_seen_at TEXT NOT NULL DEFAULT ''")

        scan_cols = _get_table_columns(conn, "scan_records")
        if "series_json" not in scan_cols:
            conn.execute("ALTER TABLE scan_records ADD COLUMN series_json TEXT NOT NULL DEFAULT ''")

        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_account_code ON users(account_code) WHERE account_code != ''"
        )
        dup_emails = conn.execute(
            """
            SELECT LOWER(email) AS em, COUNT(*) AS cnt
            FROM users
            WHERE email != ''
            GROUP BY LOWER(email)
            HAVING COUNT(*) > 1
            """
        ).fetchall()
        if not dup_emails:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_unique ON users(LOWER(email)) WHERE email != ''"
            )

        existing_admin = conn.execute(
            "SELECT id FROM users WHERE LOWER(username) = LOWER(?)",
            (ADMIN_USERNAME,),
        ).fetchone()
        if existing_admin is None:
            conn.execute(
                """
                INSERT INTO users (username, password, role, is_active, created_at)
                VALUES (?, ?, 'admin', 1, ?)
                """,
                (ADMIN_USERNAME, ADMIN_PASSWORD, _utc_now_iso()),
            )
        else:
            conn.execute(
                "UPDATE users SET username = ?, password = ?, role = 'admin', is_active = 1 WHERE id = ?",
                (ADMIN_USERNAME, ADMIN_PASSWORD, existing_admin["id"]),
            )

        # Ensure every account has a unique human-friendly Account ID (BD-XXXXXX)
        missing_code_rows = conn.execute(
            "SELECT id FROM users WHERE account_code IS NULL OR account_code = ''"
        ).fetchall()
        for row in missing_code_rows:
            code = _generate_unique_account_code(conn)
            conn.execute("UPDATE users SET account_code = ? WHERE id = ?", (code, row["id"]))

        conn.commit()


def _generate_unique_account_code(conn: DatabaseConnection) -> str:
    """Generate a unique readable 6-digit account ID such as BD-482910."""
    for _ in range(200):
        candidate = f"BD-{secrets.randbelow(900000) + 100000}"
        exists = conn.execute(
            "SELECT 1 FROM users WHERE account_code = ?",
            (candidate,),
        ).fetchone()
        if exists is None:
            return candidate
    return f"BD-{secrets.token_hex(4).upper()}"


def get_system_settings(conn: DatabaseConnection) -> dict[str, Any]:
    rows = conn.execute("SELECT key, value FROM system_settings").fetchall()
    raw = {row["key"]: row["value"] for row in rows}
    return {
        "default_conf": float(raw.get("default_conf", "0.30")),
        "allow_registration": raw.get("allow_registration", "1") == "1",
    }


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


USER_SELECT_COLS = """
    u.id, u.account_code, u.username, u.role, u.is_active, u.created_at,
    u.full_name, u.gender, u.birth_date, u.phone, u.email,
    u.organization, u.position, u.bio, u.avatar_data_url, u.last_seen_at
"""


def _row_to_user_public(row: sqlite3.Row | dict[str, Any]) -> UserPublic:
    is_guest = bool(row.get("is_guest", False)) if isinstance(row, dict) else False
    return UserPublic(
        id=row["id"],
        account_code=row["account_code"] or "",
        username=row["username"],
        role=row["role"],
        is_active=bool(row["is_active"]),
        created_at=row["created_at"],
        full_name=row["full_name"] or "",
        gender=row["gender"] or "",
        birth_date=row["birth_date"] or "",
        phone=row["phone"] or "",
        email=row["email"] or "",
        organization=row["organization"] or "",
        position=row["position"] or "",
        bio=row["bio"] or "",
        avatar_data_url=row["avatar_data_url"] or "",
        last_seen_at=row["last_seen_at"] or "",
        is_guest=is_guest,
    )


def get_optional_user(authorization: str | None = Header(default=None)) -> dict[str, Any] | None:
    """Resolve the current user from a Bearer token and refresh online presence timestamp."""
    token = _extract_bearer_token(authorization)
    if not token:
        return None
    if token.startswith("guest."):
        return _build_guest_user_dict() if _is_valid_guest_token(token) else None
    with get_db_connection() as conn:
        row = conn.execute(
            f"""
            SELECT {USER_SELECT_COLS}
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if row is None or not bool(row["is_active"]):
            return None
        now = _utc_now_iso()
        conn.execute("UPDATE sessions SET last_seen_at = ? WHERE token = ?", (now, token))
        conn.execute("UPDATE users SET last_seen_at = ? WHERE id = ?", (now, row["id"]))
        conn.commit()
    user_dict = dict(row)
    user_dict["last_seen_at"] = now
    user_dict["is_guest"] = False
    return user_dict


def require_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Require a valid, active authenticated user (including stateless guest)."""
    user = get_optional_user(authorization)
    if user is None:
        raise HTTPException(status_code=401, detail="กรุณาเข้าสู่ระบบก่อนใช้งาน")
    return user


def require_registered_user(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    """Require a real persisted account (blocks stateless quick-mode guests)."""
    if user.get("is_guest"):
        raise HTTPException(
            status_code=403,
            detail="โหมดใช้งานด่วนไม่รองรับฟีเจอร์นี้ กรุณาเข้าสู่ระบบด้วยบัญชีสมาชิก",
        )
    return user


def require_staff(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    """Require an authenticated Super Admin (admin) or Assistant Admin (co_admin)."""
    if user.get("role") not in ("admin", "co_admin"):
        raise HTTPException(status_code=403, detail="เฉพาะผู้ดูแลระบบหรือผู้ช่วยแอดมินเท่านั้นที่เข้าถึงส่วนนี้ได้")
    return user


def require_admin(user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    """Require an authenticated Super Admin (highest tier)."""
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="เฉพาะแอดมินสูงสุดเท่านั้นที่ดำเนินการนี้ได้")
    return user


# ==================== PYDANTIC SCHEMAS ====================
class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box coordinates [x1, y1, x2, y2]",
    )


class ImageSize(BaseModel):
    width: int
    height: int


class PredictionResponse(BaseModel):
    filename: str | None = None
    image_size: ImageSize
    count: int
    predictions: list[Detection]
    image_base64: str = Field(..., description="Base64-encoded JPEG image with drawn bounding boxes")
    image_data_url: str = Field(..., description="Data URL ready for HTML <img src>")
    record_id: int | None = None


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)


class EmailLoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)


class EmailRegisterRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)
    full_name: str = Field(default="", max_length=120)


class ForgotPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)


class VerifyResetOtpRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    otp: str = Field(..., min_length=6, max_length=6)


class ResetPasswordRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=120)
    otp: str = Field(..., min_length=6, max_length=6)
    new_password: str = Field(..., min_length=4, max_length=128)


class GoogleAuthRequest(BaseModel):
    id_token: str = Field(..., min_length=20)


class AppleAuthRequest(BaseModel):
    id_token: str = Field(..., min_length=20)
    full_name: str = Field(default="", max_length=120)


class UserPublic(BaseModel):
    id: int
    account_code: str = ""
    username: str
    role: str
    is_active: bool
    created_at: str
    full_name: str = ""
    gender: str = ""
    birth_date: str = ""
    phone: str = ""
    email: str = ""
    organization: str = ""
    position: str = ""
    bio: str = ""
    avatar_data_url: str = ""
    last_seen_at: str = ""
    is_guest: bool = False


class ProfileUpdate(BaseModel):
    full_name: str = Field(default="", max_length=120)
    gender: str = Field(default="", max_length=32)
    birth_date: str = Field(default="", max_length=32)
    phone: str = Field(default="", max_length=40)
    email: str = Field(default="", max_length=120)
    organization: str = Field(default="", max_length=160)
    position: str = Field(default="", max_length=120)
    bio: str = Field(default="", max_length=500)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=4, max_length=128)


class AvatarPresetRequest(BaseModel):
    avatar_id: str = Field(..., min_length=1, max_length=64)


class FriendRequestCreate(BaseModel):
    target_user_id: int | None = None
    account_code: str | None = Field(default=None, max_length=32)


class FriendRespondRequest(BaseModel):
    action: str = Field(..., pattern="^(accept|decline)$")


class SendMessageRequest(BaseModel):
    content: str = Field(default="", max_length=2000)
    shared_record_id: int | None = None


class AuthResponse(BaseModel):
    token: str
    user: UserPublic


class AdminUserUpdate(BaseModel):
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=4, max_length=128)
    role: str | None = Field(default=None, max_length=32)


class SystemSettingsUpdate(BaseModel):
    default_conf: float | None = Field(default=None, ge=0.10, le=0.95)
    allow_registration: bool | None = None


model_state: dict[str, Any] = {"model": None, "model_path": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_database()
    model_path = resolve_model_path()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO model file not found at '{model_path}'. "
            "Place best.onnx or best.pt in the project directory or set MODEL_PATH / MODEL_URL."
        )

    logger.info("Loading YOLO26 model from %s", model_path)
    if model_path.suffix.lower() == ".onnx":
        model_state["model"] = OnnxYoloDetector(model_path)
        model_state["engine"] = "onnxruntime"
    else:
        from ultralytics import YOLO

        model_state["model"] = YOLO(str(model_path))
        model_state["engine"] = "ultralytics"
    model_state["model_path"] = str(model_path)
    logger.info(
        "Model loaded successfully (%s). Classes: %s",
        model_state["engine"],
        model_state["model"].names,
    )
    yield
    model_state["model"] = None


app = FastAPI(
    title="X-Ray Bone Fracture Detection API",
    description="FastAPI backend for bone fracture detection from X-ray images using YOLO (best.pt)",
    version="1.1.0",
    lifespan=lifespan,
)

cors_origins_env = os.getenv("CORS_ORIGINS", "*")
allow_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]

app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=6)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _encode_original_jpeg_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _run_inference(
    model: Any,
    image: Image.Image,
    conf: float,
    iou: float,
) -> tuple[list[Detection], str, str]:
    if isinstance(model, OnnxYoloDetector):
        detections = model.detect(image=image, conf=conf, iou=iou)
        annotated_bgr = _draw_detections_bgr(image, detections)
    else:
        results = model.predict(source=image, conf=conf, iou=iou, verbose=False)
        result = results[0]

        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                conf_score = round(float(box.conf[0].item()), 4)
                xyxy = [round(float(coord), 2) for coord in box.xyxy[0].tolist()]
                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=str(names.get(cls_id, cls_id)),
                        confidence=conf_score,
                        bbox=xyxy,
                    )
                )

        annotated_bgr = result.plot()

    success, encoded_img = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise RuntimeError("Failed to encode annotated image.")

    annotated_b64 = base64.b64encode(encoded_img.tobytes()).decode("utf-8")
    original_b64 = _encode_original_jpeg_b64(image)
    return detections, annotated_b64, original_b64


def _serialize_record(row: Any) -> dict[str, Any]:
    preds = json.loads(row["predictions_json"])
    raw_series = row["series_json"] if "series_json" in row.keys() and row["series_json"] else ""
    series_items: list[dict[str, Any]] = []
    if raw_series:
        try:
            parsed = json.loads(raw_series)
            if isinstance(parsed, list):
                series_items = parsed
        except Exception:
            series_items = []
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "filename": row["filename"],
        "image_size": {
            "width": row["image_width"],
            "height": row["image_height"],
        },
        "conf_used": row["conf_used"],
        "count": row["detection_count"],
        "max_confidence": row["max_confidence"],
        "predictions": preds,
        "original_data_url": f"data:image/jpeg;base64,{row['original_image_b64']}",
        "annotated_data_url": f"data:image/jpeg;base64,{row['annotated_image_b64']}",
        "series_items": series_items,
        "series_count": max(1, len(series_items)),
        "created_at": row["created_at"],
    }


# ==================== FRONTEND, HEALTH & PREDICT ENDPOINTS ====================
@app.get("/", include_in_schema=False)
@app.get("/index.html", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    index_path = BASE_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="index.html not found.")
    return FileResponse(index_path, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/fujifilm", include_in_schema=False)
@app.get("/fujifilm_viewer.html", include_in_schema=False)
@app.get("/Webapplication_Detection.html", include_in_schema=False)
async def serve_fujifilm_viewer() -> FileResponse:
    viewer_path = BASE_DIR / "Webapplication_Detection.html"
    if not viewer_path.is_file():
        raise HTTPException(status_code=404, detail="Webapplication_Detection.html not found.")
    return FileResponse(viewer_path, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.get("/health")
async def health_check() -> dict[str, Any]:
    model: Any = model_state.get("model")
    with get_db_connection() as conn:
        settings = get_system_settings(conn)
    return {
        "status": "ok" if model is not None else "unavailable",
        "database": DB_BACKEND,
        "engine": model_state.get("engine"),
        "model_path": model_state.get("model_path"),
        "classes": model.names if model is not None else {},
        "default_conf": settings["default_conf"],
        "allow_registration": settings["allow_registration"],
    }


@app.head("/health")
async def health_check_head() -> Response:
    return Response(status_code=200 if model_state.get("model") is not None else 503)


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="X-ray image file"),
    conf: float | None = Query(None, ge=0.0, le=1.0, description="Confidence threshold (defaults to system setting 0.30)"),
    iou: float = Query(0.45, ge=0.0, le=1.0, description="IoU threshold for NMS"),
    save_history: bool = Query(False, description="Only save to scan_records when explicitly requested (default False)"),
    current_user: dict[str, Any] | None = Depends(get_optional_user),
) -> PredictionResponse:
    model: Any = model_state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    if conf is None:
        with get_db_connection() as conn:
            effective_conf = get_system_settings(conn)["default_conf"]
    else:
        effective_conf = conf

    width, height = image.size
    detections, annotated_b64, original_b64 = await asyncio.to_thread(
        _run_inference, model, image, effective_conf, iou
    )

    record_id: int | None = None
    if current_user is not None and not current_user.get("is_guest") and save_history:
        max_conf = max((d.confidence for d in detections), default=0.0)
        preds_json = json.dumps([d.model_dump() for d in detections], ensure_ascii=False)
        with get_db_connection() as conn:
            record_id = insert_returning_id(
                conn,
                """
                INSERT INTO scan_records (
                    user_id, filename, image_width, image_height,
                    conf_used, detection_count, max_confidence,
                    predictions_json, original_image_b64, annotated_image_b64, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    current_user["id"],
                    file.filename,
                    width,
                    height,
                    effective_conf,
                    len(detections),
                    max_conf,
                    preds_json,
                    original_b64,
                    annotated_b64,
                    _utc_now_iso(),
                ),
            )
            conn.commit()

    return PredictionResponse(
        filename=file.filename,
        image_size=ImageSize(width=width, height=height),
        count=len(detections),
        predictions=detections,
        image_base64=annotated_b64,
        image_data_url=f"data:image/jpeg;base64,{annotated_b64}",
        record_id=record_id,
    )


def _is_valid_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email.strip()))


def _validate_strong_password(password: str) -> None:
    """Enforce password policy: >= 8 chars, at least 1 English letter, and at least 1 digit."""
    missing: list[str] = []
    if len(password) < 8:
        missing.append("อย่างน้อย 8 ตัวอักษร")
    if not re.search(r"[A-Za-z]", password):
        missing.append("ตัวอักษรภาษาอังกฤษ (A-Z, a-z)")
    if not re.search(r"[0-9]", password):
        missing.append("ตัวเลข (0-9)")
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"รหัสผ่านไม่ตรงตามเกณฑ์ กรุณาใส่: {', '.join(missing)}",
        )


def _mask_email(email: str) -> str:
    clean = email.strip()
    if "@" not in clean:
        return clean
    local, domain = clean.split("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "*" * max(1, len(local) - 1)
    else:
        masked_local = local[:2] + "*" * min(5, max(2, len(local) - 2)) + local[-1]
    return f"{masked_local}@{domain}"


def _hash_otp(email: str, otp: str) -> str:
    payload = f"{_OTP_PEPPER}:{email.strip().lower()}:{otp.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _build_otp_email_content(to_email: str, otp_code: str, display_name: str = "") -> tuple[str, str, str]:
    expire_minutes = OTP_EXPIRE_SECONDS // 60
    greeting_name = display_name.strip() or to_email
    safe_greeting = html.escape(greeting_name)
    subject = f"[{otp_code}] รหัส OTP สำหรับรีเซ็ตรหัสผ่าน Bone Detect AI"
    text_body = (
        f"สวัสดีคุณ {greeting_name}\n\n"
        f"รหัส OTP สำหรับรีเซ็ตรหัสผ่านบัญชี Bone Detect AI ของคุณคือ:\n\n"
        f"    {otp_code}\n\n"
        f"รหัสนี้จะหมดอายุภายใน {expire_minutes} นาที\n"
        f"หากคุณไม่ได้เป็นผู้ส่งคำขอนี้ กรุณาละเว้นอีเมลฉบับนี้\n\n"
        f"— Bone Detect AI Team"
    )
    html_body = f"""\
<!DOCTYPE html>
<html lang="th">
<body style="margin:0;padding:24px;background-color:#F6F6F4;font-family:'Segoe UI',Tahoma,Arial,sans-serif;color:#1A1A1A;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:480px;margin:0 auto;background:#FFFFFF;border:1px solid #E6E4DC;border-radius:24px;overflow:hidden;box-shadow:0 8px 24px rgba(0,0,0,0.06);">
    <tr>
      <td style="padding:28px 28px 18px;text-align:center;background:#000000;">
        <div style="display:inline-block;padding:6px 14px;border-radius:999px;background:#FFD85E;color:#000000;font-size:12px;font-weight:800;letter-spacing:0.5px;">BONE DETECT AI</div>
        <h1 style="margin:14px 0 0;font-size:20px;font-weight:800;color:#FFFFFF;">รหัส OTP รีเซ็ตรหัสผ่าน</h1>
      </td>
    </tr>
    <tr>
      <td style="padding:28px;">
        <p style="margin:0 0 12px;font-size:14px;line-height:1.6;color:#303030;">สวัสดีคุณ <strong>{safe_greeting}</strong></p>
        <p style="margin:0 0 20px;font-size:14px;line-height:1.6;color:#52524E;">ระบบได้รับคำขอรีเซ็ตรหัสผ่านสำหรับบัญชีที่ผูกกับอีเมลนี้ กรุณานำรหัส OTP 6 หลักด้านล่างไปกรอกในหน้าเว็บไซต์:</p>
        <div style="margin:0 auto 22px;padding:18px 20px;background:#FBEDB9;border:2px solid #FFD85E;border-radius:16px;text-align:center;">
          <span style="font-family:'Courier New',monospace;font-size:34px;font-weight:900;letter-spacing:10px;color:#000000;">{otp_code}</span>
        </div>
        <p style="margin:0 0 8px;font-size:13px;color:#52524E;">• รหัสนี้มีอายุการใช้งาน <strong>{expire_minutes} นาที</strong> และใช้ได้เพียง 1 ครั้ง</p>
        <p style="margin:0;font-size:12px;color:#75746E;">หากคุณไม่ได้เป็นผู้ส่งคำขอรีเซ็ตรหัสผ่าน สามารถละเว้นอีเมลฉบับนี้ได้ทันที</p>
      </td>
    </tr>
    <tr>
      <td style="padding:14px 28px;background:#F6F6F4;border-top:1px solid #ECEAE2;text-align:center;font-size:11px;color:#75746E;">
        Bone Detect AI • Digital Radiography Fracture Detection
      </td>
    </tr>
  </table>
</body>
</html>
"""
    return subject, text_body, html_body


def _send_otp_email_webhook(cfg: dict[str, Any], to_email: str, subject: str, text_body: str, html_body: str) -> None:
    """Send OTP email over HTTPS (port 443) via Google Apps Script Web App relay (works on Render Free Tier)."""
    payload = json.dumps(
        {
            "secret": cfg["webhook_secret"],
            "to": to_email,
            "subject": subject,
            "text": text_body,
            "html": html_body,
            "from_name": cfg["from_name"],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        cfg["webhook_url"],
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "BoneDetectAI-OTP-Relay/1.0",
        },
        method="POST",
    )
    ssl_ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=20, context=ssl_ctx) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            status = getattr(resp, "status", 200)
    except Exception as exc:
        logger.error("OTP webhook request failed for %s: %s", to_email, exc)
        raise HTTPException(
            status_code=502,
            detail="ไม่สามารถเชื่อมต่อระบบส่งอีเมล OTP (HTTPS Relay) ได้ในขณะนี้ กรุณาลองใหม่อีกครั้ง",
        ) from exc

    if status >= 400:
        logger.error("OTP webhook returned HTTP %s for %s: %s", status, to_email, raw[:300])
        raise HTTPException(
            status_code=502,
            detail="ระบบส่งอีเมล OTP ตอบกลับผิดพลาด กรุณาตรวจสอบ OTP_WEBHOOK_URL และสิทธิ์การ Deploy ของ Apps Script",
        )
    try:
        data = json.loads(raw)
    except Exception as exc:
        logger.error("OTP webhook returned non-JSON for %s: %s", to_email, raw[:300])
        raise HTTPException(
            status_code=502,
            detail="ระบบส่งอีเมล OTP ตอบกลับไม่ถูกต้อง กรุณาตรวจสอบว่า Deploy Google Apps Script เป็น Web App (Anyone)",
        ) from exc
    if not data.get("ok"):
        logger.error("OTP webhook rejected request for %s: %s", to_email, data)
        raise HTTPException(
            status_code=502,
            detail=f"ส่งอีเมล OTP ไม่สำเร็จ: {data.get('error', 'unknown_error')}",
        )


def _send_otp_email_smtp(to_email: str, otp_code: str, display_name: str = "") -> None:
    """Send a branded 6-digit password reset OTP email via HTTPS Webhook Relay (preferred) or Gmail SMTP fallback."""
    cfg = _get_smtp_config()
    if not cfg["configured"]:
        raise HTTPException(
            status_code=503,
            detail="ระบบยังไม่ได้ตั้งค่าตัวส่งอีเมล OTP (OTP_WEBHOOK_URL + OTP_WEBHOOK_SECRET หรือ Gmail SMTP)",
        )

    subject, text_body, html_body = _build_otp_email_content(to_email, otp_code, display_name)
    if cfg["webhook_configured"]:
        _send_otp_email_webhook(cfg, to_email, subject, text_body, html_body)
        return

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr((cfg["from_name"], cfg["user"]))
    msg["To"] = to_email
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    ssl_ctx = ssl.create_default_context()
    try:
        if cfg["port"] == 465:
            with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=15, context=ssl_ctx) as server:
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=15) as server:
                server.ehlo()
                server.starttls(context=ssl_ctx)
                server.ehlo()
                server.login(cfg["user"], cfg["password"])
                server.send_message(msg)
    except smtplib.SMTPAuthenticationError as exc:
        logger.error("SMTP authentication failed for %s: %s", cfg["user"], exc)
        raise HTTPException(
            status_code=502,
            detail="ยืนยันตัวตนกับ Gmail SMTP ไม่สำเร็จ กรุณาตรวจสอบ SMTP_USER และ App Password 16 หลัก",
        ) from exc
    except Exception as exc:
        logger.error("Failed to send OTP email to %s: %s", to_email, exc)
        raise HTTPException(
            status_code=502,
            detail="ไม่สามารถส่งอีเมล OTP ได้ในขณะนี้ กรุณาตรวจสอบการตั้งค่า SMTP และลองใหม่อีกครั้ง",
        ) from exc


def _validate_active_reset_otp(conn: Any, email: str, otp: str) -> tuple[dict[str, Any], dict[str, Any]]:
    clean_email = email.strip().lower()
    clean_otp = re.sub(r"\D", "", otp)
    if len(clean_otp) != OTP_DIGITS:
        raise HTTPException(status_code=400, detail="กรุณากรอกรหัส OTP ตัวเลขให้ครบ 6 หลัก")

    otp_row = conn.execute(
        """
        SELECT id, user_id, email, otp_hash, attempts, expires_at, used, created_at
        FROM password_reset_otps
        WHERE LOWER(email) = LOWER(?) AND used = 0
        ORDER BY id DESC
        LIMIT 1
        """,
        (clean_email,),
    ).fetchone()
    if otp_row is None:
        raise HTTPException(status_code=400, detail="ไม่พบรหัส OTP ที่ใช้งานได้ กรุณาขอรหัส OTP ใหม่")

    expires_dt = _parse_iso_utc(otp_row["expires_at"])
    if expires_dt is None or datetime.now(timezone.utc) > expires_dt:
        conn.execute("UPDATE password_reset_otps SET used = 1 WHERE id = ?", (otp_row["id"],))
        conn.commit()
        raise HTTPException(status_code=400, detail="รหัส OTP หมดอายุแล้ว กรุณากดส่งรหัสใหม่อีกครั้ง")

    if int(otp_row["attempts"] or 0) >= OTP_MAX_ATTEMPTS:
        conn.execute("UPDATE password_reset_otps SET used = 1 WHERE id = ?", (otp_row["id"],))
        conn.commit()
        raise HTTPException(status_code=429, detail="กรอกรหัส OTP ผิดเกินจำนวนที่กำหนด กรุณาขอรหัส OTP ใหม่")

    expected_hash = _hash_otp(clean_email, clean_otp)
    if not hmac.compare_digest(str(otp_row["otp_hash"]), expected_hash):
        new_attempts = int(otp_row["attempts"] or 0) + 1
        if new_attempts >= OTP_MAX_ATTEMPTS:
            conn.execute(
                "UPDATE password_reset_otps SET attempts = ?, used = 1 WHERE id = ?",
                (new_attempts, otp_row["id"]),
            )
            conn.commit()
            raise HTTPException(status_code=429, detail="กรอกรหัส OTP ผิดครบ 5 ครั้งแล้ว กรุณาขอรหัส OTP ใหม่")
        conn.execute(
            "UPDATE password_reset_otps SET attempts = ? WHERE id = ?",
            (new_attempts, otp_row["id"]),
        )
        conn.commit()
        remaining = OTP_MAX_ATTEMPTS - new_attempts
        raise HTTPException(status_code=400, detail=f"รหัส OTP ไม่ถูกต้อง (เหลือโอกาสกรอกอีก {remaining} ครั้ง)")

    user_row = conn.execute(
        f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.id = ?",
        (otp_row["user_id"],),
    ).fetchone()
    if user_row is None or not bool(user_row["is_active"]):
        raise HTTPException(status_code=404, detail="ไม่พบบัญชีผู้ใช้งาน หรือบัญชีถูกระงับ")

    return dict(otp_row), dict(user_row)


def _generate_unique_username_from_email(conn: Any, email: str, fallback: str = "user") -> str:
    local_part = (email.split("@", 1)[0] if "@" in email else fallback).strip()
    cleaned = re.sub(r"[^A-Za-z0-9._\-]", "", local_part)[:28]
    if len(cleaned) < 3:
        cleaned = f"{fallback}_{secrets.token_hex(2)}"
    candidate = cleaned
    for _ in range(30):
        exists = conn.execute(
            "SELECT 1 FROM users WHERE LOWER(username) = LOWER(?)",
            (candidate,),
        ).fetchone()
        if exists is None:
            return candidate
        candidate = f"{cleaned[:22]}_{secrets.randbelow(9000) + 1000}"
    return f"user_{secrets.token_hex(4)}"


def _issue_session_for_user(conn: Any, user_id: int) -> AuthResponse:
    row = conn.execute(
        f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="ไม่พบบัญชีผู้ใช้งาน")
    if not bool(row["is_active"]):
        raise HTTPException(status_code=403, detail="บัญชีนี้ถูกระงับการใช้งานโดยผู้ดูแลระบบ")
    now = _utc_now_iso()
    token = secrets.token_urlsafe(32)
    conn.execute(
        "INSERT INTO sessions (token, user_id, created_at, last_seen_at) VALUES (?, ?, ?, ?)",
        (token, user_id, now, now),
    )
    conn.execute("UPDATE users SET last_seen_at = ? WHERE id = ?", (now, user_id))
    conn.commit()
    user_data = dict(row)
    user_data["last_seen_at"] = now
    return AuthResponse(token=token, user=_row_to_user_public(user_data))


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode(segment + pad)


def _verify_google_id_token(id_token: str) -> dict[str, Any]:
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(
            status_code=503,
            detail="ระบบยังไม่ได้ตั้งค่า GOOGLE_CLIENT_ID สำหรับ Google Sign-In",
        )
    url = f"https://oauth2.googleapis.com/tokeninfo?id_token={urllib.parse.quote(id_token, safe='')}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        logger.warning("Google tokeninfo verification failed: %s", exc)
        raise HTTPException(status_code=401, detail="Google Token ไม่ถูกต้องหรือหมดอายุ") from exc

    aud = str(info.get("aud") or "")
    if not hmac.compare_digest(aud, GOOGLE_CLIENT_ID):
        raise HTTPException(status_code=401, detail="Google Client ID ไม่ตรงกับระบบ")
    email = str(info.get("email") or "").strip().lower()
    email_verified = str(info.get("email_verified") or "").lower() in ("true", "1")
    sub = str(info.get("sub") or "").strip()
    if not sub or not email or not email_verified:
        raise HTTPException(status_code=401, detail="บัญชี Google นี้ยังไม่ได้ยืนยันอีเมล")
    return {
        "sub": sub,
        "email": email,
        "full_name": str(info.get("name") or "").strip(),
    }


def _fetch_apple_jwks() -> list[dict[str, Any]]:
    now = time.time()
    if _APPLE_JWKS_CACHE["keys"] and (now - _APPLE_JWKS_CACHE["fetched_at"] < 3600):
        return _APPLE_JWKS_CACHE["keys"]
    req = urllib.request.Request("https://appleid.apple.com/auth/keys", headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=8) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    keys = data.get("keys") or []
    _APPLE_JWKS_CACHE["keys"] = keys
    _APPLE_JWKS_CACHE["fetched_at"] = now
    return keys


def _verify_apple_id_token(id_token: str) -> dict[str, Any]:
    if not APPLE_CLIENT_ID:
        raise HTTPException(
            status_code=503,
            detail="ระบบยังไม่ได้ตั้งค่า APPLE_CLIENT_ID สำหรับ Sign in with Apple",
        )
    parts = id_token.split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="รูปแบบ Apple ID Token ไม่ถูกต้อง")
    try:
        header = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
        claims = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
        sig_bytes = _b64url_decode(parts[2])
    except Exception as exc:
        raise HTTPException(status_code=401, detail="ไม่สามารถอ่าน Apple ID Token ได้") from exc

    if header.get("alg") != "RS256" or not header.get("kid"):
        raise HTTPException(status_code=401, detail="อัลกอริทึม Apple Token ไม่รองรับ")

    try:
        keys = _fetch_apple_jwks()
    except Exception as exc:
        logger.warning("Failed to fetch Apple JWKS: %s", exc)
        raise HTTPException(status_code=502, detail="ไม่สามารถเชื่อมต่อเซิร์ฟเวอร์ตรวจสอบ Apple ID ได้") from exc

    jwk = next((k for k in keys if k.get("kid") == header.get("kid")), None)
    if jwk is None:
        _APPLE_JWKS_CACHE["fetched_at"] = 0.0
        keys = _fetch_apple_jwks()
        jwk = next((k for k in keys if k.get("kid") == header.get("kid")), None)
    if jwk is None:
        raise HTTPException(status_code=401, detail="ไม่พบกุญแจยืนยันลายเซ็น Apple ID")

    # RFC 8017 RSASSA-PKCS1-v1_5 SHA-256 cryptographic signature check
    n = int.from_bytes(_b64url_decode(jwk["n"]), "big")
    e = int.from_bytes(_b64url_decode(jwk["e"]), "big")
    k_len = (n.bit_length() + 7) // 8
    if len(sig_bytes) != k_len:
        raise HTTPException(status_code=401, detail="ลายเซ็น Apple ID ไม่ถูกต้อง")
    em = pow(int.from_bytes(sig_bytes, "big"), e, n).to_bytes(k_len, "big")
    digest = hashlib.sha256(f"{parts[0]}.{parts[1]}".encode("ascii")).digest()
    t_bytes = _SHA256_DER_PREFIX + digest
    ps_len = k_len - len(t_bytes) - 3
    expected_em = b"\x00\x01" + (b"\xff" * max(0, ps_len)) + b"\x00" + t_bytes
    if ps_len < 8 or not hmac.compare_digest(em, expected_em):
        raise HTTPException(status_code=401, detail="การยืนยันลายเซ็น Apple ID ไม่ผ่าน")

    if claims.get("iss") != "https://appleid.apple.com":
        raise HTTPException(status_code=401, detail="ผู้ออก Apple Token ไม่ถูกต้อง")
    if not hmac.compare_digest(str(claims.get("aud") or ""), APPLE_CLIENT_ID):
        raise HTTPException(status_code=401, detail="Apple Services ID ไม่ตรงกับระบบ")
    if float(claims.get("exp") or 0) < time.time():
        raise HTTPException(status_code=401, detail="Apple ID Token หมดอายุแล้ว กรุณาลองใหม่")

    sub = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    if not sub:
        raise HTTPException(status_code=401, detail="ไม่พบรหัสผู้ใช้ใน Apple ID Token")
    return {"sub": sub, "email": email}


def _find_or_create_oauth_user(
    conn: Any,
    provider: str,
    sub: str,
    email: str,
    full_name: str = "",
) -> AuthResponse:
    row = conn.execute(
        "SELECT id FROM users WHERE auth_provider = ? AND provider_sub = ?",
        (provider, sub),
    ).fetchone()
    if row is None and email:
        row = conn.execute(
            "SELECT id FROM users WHERE email != '' AND LOWER(email) = LOWER(?)",
            (email,),
        ).fetchone()
        if row is not None:
            conn.execute(
                "UPDATE users SET auth_provider = ?, provider_sub = ? WHERE id = ? AND provider_sub = ''",
                (provider, sub, row["id"]),
            )
            conn.commit()
    if row is not None:
        return _issue_session_for_user(conn, int(row["id"]))

    settings = get_system_settings(conn)
    if not settings["allow_registration"]:
        raise HTTPException(status_code=403, detail="ขณะนี้ผู้ดูแลระบบปิดการลงทะเบียนสมาชิกใหม่ชั่วคราว")

    now = _utc_now_iso()
    account_code = _generate_unique_account_code(conn)
    username = _generate_unique_username_from_email(conn, email, fallback=provider)
    random_pw = secrets.token_urlsafe(24)
    user_id = insert_returning_id(
        conn,
        """
        INSERT INTO users (account_code, username, password, role, is_active, full_name, email, auth_provider, provider_sub, created_at, last_seen_at)
        VALUES (?, ?, ?, 'user', 1, ?, ?, ?, ?, ?, ?)
        """,
        (account_code, username, random_pw, full_name[:120], email, provider, sub, now, now),
    )
    conn.commit()
    return _issue_session_for_user(conn, user_id)


# ==================== AUTHENTICATION ENDPOINTS ====================
@app.get("/auth/providers")
async def get_auth_providers() -> dict[str, Any]:
    smtp_cfg = _get_smtp_config()
    return {
        "email": True,
        "registration_mode": "email",
        "smtp_configured": smtp_cfg["configured"],
        "email_relay": smtp_cfg["mode"],
        "otp_expire_minutes": OTP_EXPIRE_SECONDS // 60,
        "otp_cooldown_seconds": OTP_COOLDOWN_SECONDS,
        "google": bool(GOOGLE_CLIENT_ID),
        "google_client_id": GOOGLE_CLIENT_ID,
        "apple": bool(APPLE_CLIENT_ID),
        "apple_client_id": APPLE_CLIENT_ID,
        "apple_redirect_uri": APPLE_REDIRECT_URI,
    }


@app.post("/auth/register", response_model=AuthResponse)
async def register(payload: AuthRequest) -> AuthResponse:
    """Email-only registration endpoint (accepts an email address in the username field for compatibility)."""
    email = payload.username.strip().lower()
    if not _is_valid_email(email):
        raise HTTPException(
            status_code=400,
            detail="ระบบเปลี่ยนเป็นการลงทะเบียนด้วยอีเมลเท่านั้น กรุณากรอกอีเมลที่ถูกต้อง (เช่น name@example.com)",
        )
    return await register_with_email(EmailRegisterRequest(email=email, password=payload.password, full_name=""))


@app.post("/auth/login", response_model=AuthResponse)
async def login(payload: AuthRequest) -> AuthResponse:
    identifier = payload.username.strip()
    with get_db_connection() as conn:
        row = conn.execute(
            f"""
            SELECT {USER_SELECT_COLS}, u.password
            FROM users u
            WHERE LOWER(u.username) = LOWER(?)
               OR (u.email != '' AND LOWER(u.email) = LOWER(?))
            LIMIT 1
            """,
            (identifier, identifier),
        ).fetchone()
        if row is None or not hmac.compare_digest(row["password"], payload.password):
            raise HTTPException(status_code=401, detail="ชื่อผู้ใช้งาน อีเมล หรือรหัสผ่านไม่ถูกต้อง")

        return _issue_session_for_user(conn, int(row["id"]))


@app.post("/auth/login-email", response_model=AuthResponse)
async def login_with_email(payload: EmailLoginRequest) -> AuthResponse:
    email = payload.email.strip().lower()
    if not _is_valid_email(email):
        raise HTTPException(status_code=400, detail="รูปแบบอีเมลไม่ถูกต้อง กรุณาตรวจสอบอีกครั้ง")
    with get_db_connection() as conn:
        row = conn.execute(
            f"SELECT {USER_SELECT_COLS}, u.password FROM users u WHERE u.email != '' AND LOWER(u.email) = LOWER(?) LIMIT 1",
            (email,),
        ).fetchone()
        if row is None or not hmac.compare_digest(row["password"], payload.password):
            raise HTTPException(status_code=401, detail="อีเมลหรือรหัสผ่านไม่ถูกต้อง (หากยังไม่มีบัญชี กรุณาสมัครด้วยอีเมล)")
        return _issue_session_for_user(conn, int(row["id"]))


@app.post("/auth/register-email", response_model=AuthResponse)
async def register_with_email(payload: EmailRegisterRequest) -> AuthResponse:
    email = payload.email.strip().lower()
    if not _is_valid_email(email):
        raise HTTPException(status_code=400, detail="รูปแบบอีเมลไม่ถูกต้อง กรุณาตรวจสอบอีกครั้ง")
    _validate_strong_password(payload.password)
    full_name = payload.full_name.strip()[:120]

    with get_db_connection() as conn:
        settings = get_system_settings(conn)
        if not settings["allow_registration"]:
            raise HTTPException(status_code=403, detail="ขณะนี้ผู้ดูแลระบบปิดการลงทะเบียนสมาชิกใหม่ชั่วคราว")

        existing = conn.execute(
            "SELECT id FROM users WHERE email != '' AND LOWER(email) = LOWER(?)",
            (email,),
        ).fetchone()
        if existing is not None:
            raise HTTPException(status_code=409, detail=f"อีเมล '{email}' ถูกใช้งานแล้ว กรุณาเข้าสู่ระบบด้วยอีเมล")

        now = _utc_now_iso()
        account_code = _generate_unique_account_code(conn)
        username = _generate_unique_username_from_email(conn, email, fallback="member")
        user_id = insert_returning_id(
            conn,
            """
            INSERT INTO users (account_code, username, password, role, is_active, full_name, email, auth_provider, created_at, last_seen_at)
            VALUES (?, ?, ?, 'user', 1, ?, ?, 'email', ?, ?)
            """,
            (account_code, username, payload.password, full_name, email, now, now),
        )
        conn.commit()
        return _issue_session_for_user(conn, user_id)


@app.post("/auth/google", response_model=AuthResponse)
async def auth_google(payload: GoogleAuthRequest) -> AuthResponse:
    info = await asyncio.to_thread(_verify_google_id_token, payload.id_token)
    with get_db_connection() as conn:
        return _find_or_create_oauth_user(
            conn,
            provider="google",
            sub=info["sub"],
            email=info["email"],
            full_name=info.get("full_name", ""),
        )


@app.post("/auth/apple", response_model=AuthResponse)
async def auth_apple(payload: AppleAuthRequest) -> AuthResponse:
    info = await asyncio.to_thread(_verify_apple_id_token, payload.id_token)
    with get_db_connection() as conn:
        return _find_or_create_oauth_user(
            conn,
            provider="apple",
            sub=info["sub"],
            email=info.get("email", ""),
            full_name=payload.full_name.strip(),
        )


@app.post("/auth/forgot-password")
async def forgot_password_send_otp(payload: ForgotPasswordRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    if not _is_valid_email(email):
        raise HTTPException(status_code=400, detail="รูปแบบอีเมลไม่ถูกต้อง กรุณาตรวจสอบอีกครั้ง")

    smtp_cfg = _get_smtp_config()
    if not smtp_cfg["configured"]:
        raise HTTPException(
            status_code=503,
            detail="ระบบยังไม่ได้ตั้งค่าตัวส่งอีเมล OTP (OTP_WEBHOOK_URL + OTP_WEBHOOK_SECRET หรือ Gmail SMTP)",
        )

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    expires_iso = (now_dt + timedelta(seconds=OTP_EXPIRE_SECONDS)).isoformat()

    with get_db_connection() as conn:
        user_row = conn.execute(
            f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.email != '' AND LOWER(u.email) = LOWER(?) LIMIT 1",
            (email,),
        ).fetchone()
        if user_row is None:
            raise HTTPException(status_code=404, detail="ไม่พบบัญชีที่ลงทะเบียนด้วยอีเมลนี้ กรุณาตรวจสอบอีเมลหรือสมัครสมาชิกใหม่")
        if not bool(user_row["is_active"]):
            raise HTTPException(status_code=403, detail="บัญชีนี้ถูกระงับการใช้งานโดยผู้ดูแลระบบ")

        last_otp = conn.execute(
            """
            SELECT id, created_at
            FROM password_reset_otps
            WHERE LOWER(email) = LOWER(?)
            ORDER BY id DESC
            LIMIT 1
            """,
            (email,),
        ).fetchone()
        if last_otp is not None:
            created_dt = _parse_iso_utc(last_otp["created_at"])
            if created_dt is not None:
                elapsed = (now_dt - created_dt).total_seconds()
                if elapsed < OTP_COOLDOWN_SECONDS:
                    wait_sec = max(1, int(OTP_COOLDOWN_SECONDS - elapsed))
                    raise HTTPException(
                        status_code=429,
                        detail=f"กรุณารออีก {wait_sec} วินาทีก่อนขอส่งรหัส OTP ใหม่อีกครั้ง",
                    )

        target_user_id = int(user_row["id"])
        display_name = str(user_row["full_name"] or user_row["username"] or "")

    otp_code = f"{secrets.randbelow(10 ** OTP_DIGITS):0{OTP_DIGITS}d}"
    otp_hash = _hash_otp(email, otp_code)

    # Release DB connection before external HTTPS/SMTP call so DB never blocks during network latency
    await asyncio.to_thread(_send_otp_email_smtp, email, otp_code, display_name)

    with get_db_connection() as conn:
        conn.execute(
            "UPDATE password_reset_otps SET used = 1 WHERE LOWER(email) = LOWER(?) AND used = 0",
            (email,),
        )
        insert_returning_id(
            conn,
            """
            INSERT INTO password_reset_otps (user_id, email, otp_hash, attempts, expires_at, used, created_at)
            VALUES (?, ?, ?, 0, ?, 0, ?)
            """,
            (target_user_id, email, otp_hash, expires_iso, now_iso),
        )
        conn.commit()

    return {
        "status": "otp_sent",
        "masked_email": _mask_email(email),
        "expires_in_seconds": OTP_EXPIRE_SECONDS,
        "cooldown_seconds": OTP_COOLDOWN_SECONDS,
        "message": f"ส่งรหัส OTP 6 หลักไปยัง {_mask_email(email)} เรียบร้อยแล้ว",
    }


@app.post("/auth/verify-reset-otp")
async def verify_reset_otp(payload: VerifyResetOtpRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    if not _is_valid_email(email):
        raise HTTPException(status_code=400, detail="รูปแบบอีเมลไม่ถูกต้อง")
    with get_db_connection() as conn:
        _validate_active_reset_otp(conn, email, payload.otp)
    return {
        "status": "verified",
        "message": "ยืนยันรหัส OTP สำเร็จ กรุณาตั้งรหัสผ่านใหม่",
    }


@app.post("/auth/reset-password")
async def reset_password_with_otp(payload: ResetPasswordRequest) -> dict[str, Any]:
    email = payload.email.strip().lower()
    if not _is_valid_email(email):
        raise HTTPException(status_code=400, detail="รูปแบบอีเมลไม่ถูกต้อง")
    _validate_strong_password(payload.new_password)

    with get_db_connection() as conn:
        otp_row, user_row = _validate_active_reset_otp(conn, email, payload.otp)
        conn.execute(
            "UPDATE users SET password = ? WHERE id = ?",
            (payload.new_password, int(user_row["id"])),
        )
        conn.execute(
            "UPDATE password_reset_otps SET used = 1 WHERE LOWER(email) = LOWER(?) AND used = 0",
            (email,),
        )
        # Sign out existing sessions for safety after a password reset
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (int(user_row["id"]),))
        conn.commit()

    logger.info("Password reset via email OTP succeeded for user_id=%s (%s)", user_row["id"], otp_row["email"])
    return {
        "status": "password_reset",
        "email": email,
        "message": "รีเซ็ตรหัสผ่านเรียบร้อยแล้ว กรุณาเข้าสู่ระบบด้วยรหัสผ่านใหม่",
    }


@app.post("/auth/guest", response_model=AuthResponse)
async def auth_guest() -> AuthResponse:
    """Issue a 100% stateless Guest token without storing any user/session record in the database."""
    return AuthResponse(
        token=_create_guest_token(),
        user=_row_to_user_public(_build_guest_user_dict()),
    )


@app.post("/auth/logout")
async def logout(authorization: str | None = Header(default=None)) -> dict[str, str]:
    token = _extract_bearer_token(authorization)
    if token and not token.startswith("guest."):
        with get_db_connection() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
    return {"status": "logged_out"}


@app.post("/auth/heartbeat")
async def auth_heartbeat(current_user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    return {
        "status": "online",
        "role": current_user["role"],
        "is_guest": bool(current_user.get("is_guest", False)),
        "last_seen_at": current_user["last_seen_at"],
    }


@app.get("/auth/me", response_model=UserPublic)
async def auth_me(current_user: dict[str, Any] = Depends(require_user)) -> UserPublic:
    return _row_to_user_public(current_user)


# ==================== CARTOON AVATAR PRESETS ====================
_CARTOON_AVATAR_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "doctor-male",
        "คุณหมอชาย",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#e0f2fe"/><stop offset="100%" stop-color="#7dd3fc"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M18 122 C20 93 37 84 60 84 C83 84 100 93 102 122 Z" fill="#ffffff"/>
  <path d="M47 84 L60 105 L73 84 Z" fill="#0284c7"/>
  <path d="M57 93 L63 93 L64 111 L60 116 L56 111 Z" fill="#1e3a8a"/>
  <path d="M42 86 C35 96 36 108 43 114" fill="none" stroke="#334155" stroke-width="3.2" stroke-linecap="round"/>
  <path d="M78 86 C85 96 84 108 77 113" fill="none" stroke="#334155" stroke-width="3.2" stroke-linecap="round"/>
  <circle cx="77" cy="113" r="5" fill="#94a3b8" stroke="#334155" stroke-width="2"/>
  <rect x="52" y="73" width="16" height="15" rx="6" fill="#f7c8a4"/>
  <circle cx="34" cy="57" r="6" fill="#f7c8a4"/>
  <circle cx="86" cy="57" r="6" fill="#f7c8a4"/>
  <circle cx="60" cy="55" r="25" fill="#fde0c6"/>
  <path d="M34 53 C33 31 46 21 61 21 C78 21 88 33 86 53 C82 41 74 36 63 37 C51 38 41 36 34 53 Z" fill="#2b2d42"/>
  <circle cx="49" cy="56" r="8" fill="#ffffff" fill-opacity="0.32" stroke="#334155" stroke-width="2.2"/>
  <circle cx="71" cy="56" r="8" fill="#ffffff" fill-opacity="0.32" stroke="#334155" stroke-width="2.2"/>
  <line x1="57" y1="56" x2="63" y2="56" stroke="#334155" stroke-width="2.2"/>
  <circle cx="49" cy="56" r="3.2" fill="#1e293b"/>
  <circle cx="71" cy="56" r="3.2" fill="#1e293b"/>
  <circle cx="50.3" cy="54.7" r="1.2" fill="#ffffff"/>
  <circle cx="72.3" cy="54.7" r="1.2" fill="#ffffff"/>
  <ellipse cx="41" cy="64" rx="4" ry="2.2" fill="#fb7185" fill-opacity="0.35"/>
  <ellipse cx="79" cy="64" rx="4" ry="2.2" fill="#fb7185" fill-opacity="0.35"/>
  <path d="M53 67 Q60 73 67 67" fill="none" stroke="#9a3412" stroke-width="2.4" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "doctor-female",
        "คุณหมอหญิง",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#ccfbf1"/><stop offset="100%" stop-color="#7dd3fc"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M28 57 C26 29 42 19 60 19 C78 19 94 29 92 57 L93 80 C93 87 86 90 79 88 L41 88 C34 90 27 87 27 80 Z" fill="#4a2c2a"/>
  <path d="M20 122 C22 93 39 84 60 84 C81 84 98 93 100 122 Z" fill="#ffffff"/>
  <path d="M48 84 L60 103 L72 84 Z" fill="#0d9488"/>
  <path d="M43 87 C37 97 38 108 44 113" fill="none" stroke="#475569" stroke-width="3" stroke-linecap="round"/>
  <path d="M77 87 C83 97 82 108 76 113" fill="none" stroke="#475569" stroke-width="3" stroke-linecap="round"/>
  <circle cx="44" cy="113" r="4.8" fill="#14b8a6" stroke="#334155" stroke-width="1.8"/>
  <rect x="53" y="74" width="14" height="14" rx="6" fill="#f7c8a4"/>
  <circle cx="60" cy="56" r="23.5" fill="#ffe2cc"/>
  <path d="M36 53 C38 35 50 28 63 29 C76 30 84 39 84 53 C77 45 70 40 60 40 C51 40 43 44 36 53 Z" fill="#4a2c2a"/>
  <circle cx="50" cy="57" r="3.5" fill="#1e293b"/>
  <circle cx="70" cy="57" r="3.5" fill="#1e293b"/>
  <circle cx="51.3" cy="55.6" r="1.3" fill="#ffffff"/>
  <circle cx="71.3" cy="55.6" r="1.3" fill="#ffffff"/>
  <path d="M45 54 L47 55.5 M75 54 L73 55.5" stroke="#1e293b" stroke-width="1.5" stroke-linecap="round"/>
  <ellipse cx="42" cy="64" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.4"/>
  <ellipse cx="78" cy="64" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.4"/>
  <path d="M54 67 Q60 72.5 66 67" fill="none" stroke="#be123c" stroke-width="2.3" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "nurse",
        "พยาบาลใจดี",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#ffe4e6"/><stop offset="100%" stop-color="#fbcfe8"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <circle cx="60" cy="28" r="14" fill="#6b3e26"/>
  <path d="M31 58 C30 33 44 25 60 25 C76 25 90 33 89 58 C89 72 82 81 74 83 L46 83 C38 81 31 72 31 58 Z" fill="#6b3e26"/>
  <path d="M41 31 L47 16 Q60 12 73 16 L79 31 Q60 27 41 31 Z" fill="#ffffff" stroke="#fda4af" stroke-width="1.6"/>
  <rect x="58" y="18" width="4" height="10" rx="1" fill="#e11d48"/>
  <rect x="55" y="21" width="10" height="4" rx="1" fill="#e11d48"/>
  <path d="M21 122 C23 93 39 85 60 85 C81 85 97 93 99 122 Z" fill="#ffffff"/>
  <path d="M46 85 L60 100 L74 85" fill="none" stroke="#f43f5e" stroke-width="4" stroke-linejoin="round"/>
  <rect x="53" y="75" width="14" height="14" rx="6" fill="#f7c8a4"/>
  <circle cx="60" cy="57" r="22.5" fill="#ffe3ce"/>
  <path d="M37 54 C39 38 49 32 60 32 C72 32 82 39 83 54 C76 46 68 43 60 44 C51 45 43 47 37 54 Z" fill="#6b3e26"/>
  <circle cx="50" cy="58" r="3.4" fill="#1e293b"/>
  <circle cx="70" cy="58" r="3.4" fill="#1e293b"/>
  <circle cx="51.2" cy="56.7" r="1.2" fill="#ffffff"/>
  <circle cx="71.2" cy="56.7" r="1.2" fill="#ffffff"/>
  <ellipse cx="42" cy="64.5" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.45"/>
  <ellipse cx="78" cy="64.5" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.45"/>
  <path d="M54 67.5 Q60 73 66 67.5" fill="none" stroke="#e11d48" stroke-width="2.3" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "scientist",
        "นักวิจัย AI",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#e0e7ff"/><stop offset="100%" stop-color="#a5b4fc"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M94 20 L96 26 L102 28 L96 30 L94 36 L92 30 L86 28 L92 26 Z" fill="#ffffff" fill-opacity="0.9"/>
  <path d="M19 122 C21 93 38 84 60 84 C82 84 99 93 101 122 Z" fill="#ffffff"/>
  <path d="M47 84 L60 107 L73 84 Z" fill="#4f46e5"/>
  <rect x="68" y="99" width="14" height="9" rx="2.5" fill="#38bdf8"/>
  <rect x="52" y="74" width="16" height="14" rx="6" fill="#f5c6a5"/>
  <circle cx="35" cy="58" r="5.5" fill="#f5c6a5"/>
  <circle cx="85" cy="58" r="5.5" fill="#f5c6a5"/>
  <circle cx="60" cy="56" r="24" fill="#fde2cc"/>
  <path d="M33 54 C30 33 44 20 62 21 C80 22 90 34 87 54 C84 44 76 38 66 39 C58 39 54 34 48 39 C42 43 38 45 33 54 Z" fill="#1e1b4b"/>
  <rect x="40" y="50" width="17" height="12" rx="4.5" fill="#38bdf8" fill-opacity="0.22" stroke="#1e293b" stroke-width="2.2"/>
  <rect x="63" y="50" width="17" height="12" rx="4.5" fill="#38bdf8" fill-opacity="0.22" stroke="#1e293b" stroke-width="2.2"/>
  <line x1="57" y1="56" x2="63" y2="56" stroke="#1e293b" stroke-width="2.2"/>
  <circle cx="48.5" cy="56" r="3" fill="#1e293b"/>
  <circle cx="71.5" cy="56" r="3" fill="#1e293b"/>
  <circle cx="49.7" cy="54.8" r="1.1" fill="#ffffff"/>
  <circle cx="72.7" cy="54.8" r="1.1" fill="#ffffff"/>
  <ellipse cx="42" cy="65" rx="3.8" ry="2.1" fill="#fb7185" fill-opacity="0.35"/>
  <ellipse cx="78" cy="65" rx="3.8" ry="2.1" fill="#fb7185" fill-opacity="0.35"/>
  <path d="M53 68 Q60 73 67 68" fill="none" stroke="#9a3412" stroke-width="2.3" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "cat",
        "น้องแมวส้ม",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#ffedd5"/><stop offset="100%" stop-color="#fdba74"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M26 122 C30 96 44 89 60 89 C76 89 90 96 94 122 Z" fill="#fb923c"/>
  <path d="M46 122 C48 103 54 97 60 97 C66 97 72 103 74 122 Z" fill="#fff7ed"/>
  <polygon points="31,55 27,24 53,39" fill="#fb923c" stroke="#fb923c" stroke-width="4" stroke-linejoin="round"/>
  <polygon points="89,55 93,24 67,39" fill="#fb923c" stroke="#fb923c" stroke-width="4" stroke-linejoin="round"/>
  <polygon points="34,50 32,31 47,41" fill="#fda4af"/>
  <polygon points="86,50 88,31 73,41" fill="#fda4af"/>
  <ellipse cx="60" cy="64" rx="31" ry="26" fill="#fb923c"/>
  <rect x="57.5" y="39" width="5" height="11" rx="2.5" fill="#ea580c"/>
  <rect x="49.5" y="41" width="4.5" height="9" rx="2.2" transform="rotate(-12 51 45)" fill="#ea580c"/>
  <rect x="66" y="41" width="4.5" height="9" rx="2.2" transform="rotate(12 68 45)" fill="#ea580c"/>
  <ellipse cx="53.5" cy="72" rx="9" ry="7" fill="#fff7ed"/>
  <ellipse cx="66.5" cy="72" rx="9" ry="7" fill="#fff7ed"/>
  <circle cx="47" cy="61" r="4.5" fill="#1e293b"/>
  <circle cx="73" cy="61" r="4.5" fill="#1e293b"/>
  <circle cx="48.5" cy="59.4" r="1.7" fill="#ffffff"/>
  <circle cx="74.5" cy="59.4" r="1.7" fill="#ffffff"/>
  <ellipse cx="38" cy="68" rx="4.5" ry="2.6" fill="#fb7185" fill-opacity="0.48"/>
  <ellipse cx="82" cy="68" rx="4.5" ry="2.6" fill="#fb7185" fill-opacity="0.48"/>
  <polygon points="56.5,66 63.5,66 60,70.5" fill="#f43f5e"/>
  <path d="M53.5 72 Q56.8 76 60 72 Q63.2 76 66.5 72" fill="none" stroke="#9a3412" stroke-width="2.2" stroke-linecap="round"/>
  <path d="M24 66 L36 68 M24 72 L36 72 M96 66 L84 68 M96 72 L84 72" stroke="#9a3412" stroke-width="1.7" stroke-linecap="round" opacity="0.65"/>
</svg>""",
    ),
    (
        "dog",
        "น้องหมาคอร์กี้",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#fef3c7"/><stop offset="100%" stop-color="#fcd34d"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M26 122 C30 96 44 89 60 89 C76 89 90 96 94 122 Z" fill="#f59e0b"/>
  <path d="M44 122 C46 101 52 94 60 94 C68 94 74 101 76 122 Z" fill="#ffffff"/>
  <path d="M40 93 Q60 100 80 93" fill="none" stroke="#ef4444" stroke-width="5.5" stroke-linecap="round"/>
  <circle cx="60" cy="99" r="4.5" fill="#fbbf24" stroke="#b45309" stroke-width="1.5"/>
  <polygon points="31,54 22,22 50,38" fill="#f59e0b" stroke="#f59e0b" stroke-width="5" stroke-linejoin="round"/>
  <polygon points="89,54 98,22 70,38" fill="#f59e0b" stroke="#f59e0b" stroke-width="5" stroke-linejoin="round"/>
  <polygon points="33,48 27,29 45,40" fill="#fde68a"/>
  <polygon points="87,48 93,29 75,40" fill="#fde68a"/>
  <ellipse cx="60" cy="63" rx="30" ry="26" fill="#f59e0b"/>
  <path d="M60 40 C56 54 45 58 35 65 C37 82 48 89 60 89 C72 89 83 82 85 65 C75 58 64 54 60 40 Z" fill="#ffffff"/>
  <circle cx="46.5" cy="59" r="4.3" fill="#1e293b"/>
  <circle cx="73.5" cy="59" r="4.3" fill="#1e293b"/>
  <circle cx="48" cy="57.4" r="1.6" fill="#ffffff"/>
  <circle cx="75" cy="57.4" r="1.6" fill="#ffffff"/>
  <ellipse cx="39" cy="67" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.42"/>
  <ellipse cx="81" cy="67" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.42"/>
  <ellipse cx="60" cy="67" rx="5.2" ry="3.8" fill="#292524"/>
  <path d="M56 75 Q60 84 64 75 Z" fill="#fb7185"/>
  <path d="M52.5 73 Q56.3 77 60 73 Q63.7 77 67.5 73" fill="none" stroke="#292524" stroke-width="2.2" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "panda",
        "น้องแพนด้า",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#dcfce7"/><stop offset="100%" stop-color="#86efac"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M25 122 C29 96 44 89 60 89 C76 89 91 96 95 122 Z" fill="#1e293b"/>
  <path d="M45 122 C47 102 53 96 60 96 C67 96 73 102 75 122 Z" fill="#ffffff"/>
  <circle cx="34" cy="37" r="12" fill="#1e293b"/>
  <circle cx="86" cy="37" r="12" fill="#1e293b"/>
  <ellipse cx="60" cy="63" rx="31" ry="26.5" fill="#ffffff"/>
  <ellipse cx="46" cy="61" rx="9" ry="11" transform="rotate(-18 46 61)" fill="#1e293b"/>
  <ellipse cx="74" cy="61" rx="9" ry="11" transform="rotate(18 74 61)" fill="#1e293b"/>
  <circle cx="47.5" cy="59.5" r="3" fill="#ffffff"/>
  <circle cx="72.5" cy="59.5" r="3" fill="#ffffff"/>
  <circle cx="48.5" cy="60.5" r="1.4" fill="#0f172a"/>
  <circle cx="71.5" cy="60.5" r="1.4" fill="#0f172a"/>
  <ellipse cx="38" cy="70" rx="4.5" ry="2.6" fill="#fb7185" fill-opacity="0.45"/>
  <ellipse cx="82" cy="70" rx="4.5" ry="2.6" fill="#fb7185" fill-opacity="0.45"/>
  <ellipse cx="60" cy="68.5" rx="4.8" ry="3.2" fill="#1e293b"/>
  <path d="M54 73.5 Q57 77.5 60 73.5 Q63 77.5 66 73.5" fill="none" stroke="#1e293b" stroke-width="2.2" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "bear",
        "น้องหมี",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#ede9fe"/><stop offset="100%" stop-color="#c4b5fd"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M26 122 C30 96 44 89 60 89 C76 89 90 96 94 122 Z" fill="#b45309"/>
  <path d="M38 92 Q60 101 82 92 L85 103 Q60 112 35 103 Z" fill="#0ea5e9"/>
  <rect x="66" y="100" width="11" height="20" rx="4" fill="#0284c7"/>
  <circle cx="34" cy="38" r="12" fill="#b45309"/>
  <circle cx="86" cy="38" r="12" fill="#b45309"/>
  <circle cx="34" cy="38" r="6.5" fill="#fde68a"/>
  <circle cx="86" cy="38" r="6.5" fill="#fde68a"/>
  <circle cx="60" cy="62" r="28" fill="#b45309"/>
  <ellipse cx="60" cy="70" rx="13.5" ry="10.5" fill="#fde68a"/>
  <circle cx="48" cy="57" r="4" fill="#1e293b"/>
  <circle cx="72" cy="57" r="4" fill="#1e293b"/>
  <circle cx="49.3" cy="55.6" r="1.5" fill="#ffffff"/>
  <circle cx="73.3" cy="55.6" r="1.5" fill="#ffffff"/>
  <ellipse cx="40" cy="65" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.4"/>
  <ellipse cx="80" cy="65" rx="4.2" ry="2.4" fill="#fb7185" fill-opacity="0.4"/>
  <ellipse cx="60" cy="66" rx="4.8" ry="3.4" fill="#451a03"/>
  <path d="M54 72.5 Q60 77.5 66 72.5" fill="none" stroke="#451a03" stroke-width="2.2" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "bunny",
        "น้องกระต่าย",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#fce7f3"/><stop offset="100%" stop-color="#e9d5ff"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <ellipse cx="46" cy="34" rx="9" ry="23" transform="rotate(-9 46 34)" fill="#ffffff"/>
  <ellipse cx="74" cy="34" rx="9" ry="23" transform="rotate(9 74 34)" fill="#ffffff"/>
  <ellipse cx="46.5" cy="35" rx="4.8" ry="15.5" transform="rotate(-9 46.5 35)" fill="#f9a8d4"/>
  <ellipse cx="73.5" cy="35" rx="4.8" ry="15.5" transform="rotate(9 73.5 35)" fill="#f9a8d4"/>
  <path d="M29 122 C33 98 46 92 60 92 C74 92 87 98 91 122 Z" fill="#ffffff"/>
  <path d="M52 96 L60 101 L52 106 Z M68 96 L60 101 L68 106 Z" fill="#ec4899"/>
  <circle cx="60" cy="101" r="3.2" fill="#f472b6"/>
  <ellipse cx="60" cy="69" rx="28" ry="23.5" fill="#ffffff"/>
  <circle cx="49" cy="66" r="4.2" fill="#1e293b"/>
  <circle cx="71" cy="66" r="4.2" fill="#1e293b"/>
  <circle cx="50.4" cy="64.5" r="1.6" fill="#ffffff"/>
  <circle cx="72.4" cy="64.5" r="1.6" fill="#ffffff"/>
  <ellipse cx="40" cy="72" rx="4.8" ry="2.8" fill="#f472b6" fill-opacity="0.45"/>
  <ellipse cx="80" cy="72" rx="4.8" ry="2.8" fill="#f472b6" fill-opacity="0.45"/>
  <polygon points="57,70 63,70 60,73.8" fill="#f43f5e"/>
  <path d="M54.5 75.5 Q57.3 79 60 75.5 Q62.7 79 65.5 75.5" fill="none" stroke="#9d174d" stroke-width="2" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "fox",
        "น้องจิ้งจอก",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#e0f2fe"/><stop offset="100%" stop-color="#a7f3d0"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <path d="M26 122 C30 96 44 89 60 89 C76 89 90 96 94 122 Z" fill="#ea580c"/>
  <path d="M45 122 C47 102 53 96 60 96 C67 96 73 102 75 122 Z" fill="#fff7ed"/>
  <polygon points="31,55 24,22 53,39" fill="#ea580c" stroke="#ea580c" stroke-width="4" stroke-linejoin="round"/>
  <polygon points="89,55 96,22 67,39" fill="#ea580c" stroke="#ea580c" stroke-width="4" stroke-linejoin="round"/>
  <polygon points="24,22 33,27 27,36" fill="#292524"/>
  <polygon points="96,22 87,27 93,36" fill="#292524"/>
  <polygon points="34,49 30,31 47,41" fill="#ffedd5"/>
  <polygon points="86,49 90,31 73,41" fill="#ffedd5"/>
  <path d="M28 63 C28 45 42 36 60 36 C78 36 92 45 92 63 C92 78 76 89 60 89 C44 89 28 78 28 63 Z" fill="#f97316"/>
  <path d="M28 64 C39 62 49 69 60 89 C44 89 28 78 28 64 Z" fill="#fff7ed"/>
  <path d="M92 64 C81 62 71 69 60 89 C76 89 92 78 92 64 Z" fill="#fff7ed"/>
  <circle cx="47" cy="60" r="4.2" fill="#1e293b"/>
  <circle cx="73" cy="60" r="4.2" fill="#1e293b"/>
  <circle cx="48.3" cy="58.5" r="1.5" fill="#ffffff"/>
  <circle cx="74.3" cy="58.5" r="1.5" fill="#ffffff"/>
  <ellipse cx="60" cy="72" rx="4.6" ry="3.3" fill="#1e293b"/>
  <path d="M54 77.5 Q60 82 66 77.5" fill="none" stroke="#7c2d12" stroke-width="2.1" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "robot",
        "หุ่นยนต์ AI",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#cffafe"/><stop offset="100%" stop-color="#7dd3fc"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <line x1="60" y1="34" x2="60" y2="20" stroke="#0284c7" stroke-width="3.5" stroke-linecap="round"/>
  <circle cx="60" cy="17" r="5.5" fill="#38bdf8" stroke="#0284c7" stroke-width="2"/>
  <path d="M27 122 C30 96 44 89 60 89 C76 89 90 96 93 122 Z" fill="#ffffff" stroke="#0284c7" stroke-width="2.5"/>
  <rect x="57.5" y="99" width="5" height="14" rx="1.5" fill="#0ea5e9"/>
  <rect x="53" y="103.5" width="14" height="5" rx="1.5" fill="#0ea5e9"/>
  <rect x="53" y="81" width="14" height="10" rx="3" fill="#94a3b8"/>
  <rect x="23" y="51" width="8" height="18" rx="4" fill="#0284c7"/>
  <rect x="89" y="51" width="8" height="18" rx="4" fill="#0284c7"/>
  <rect x="30" y="34" width="60" height="48" rx="20" fill="#ffffff" stroke="#0284c7" stroke-width="2.8"/>
  <rect x="37" y="43" width="46" height="29" rx="12" fill="#0f172a"/>
  <path d="M45 57 Q49.5 50.5 54 57" fill="none" stroke="#38bdf8" stroke-width="3.5" stroke-linecap="round"/>
  <path d="M66 57 Q70.5 50.5 75 57" fill="none" stroke="#38bdf8" stroke-width="3.5" stroke-linecap="round"/>
  <circle cx="44" cy="63" r="2.2" fill="#f472b6" fill-opacity="0.75"/>
  <circle cx="76" cy="63" r="2.2" fill="#f472b6" fill-opacity="0.75"/>
  <path d="M54.5 64 Q60 68.5 65.5 64" fill="none" stroke="#38bdf8" stroke-width="2.6" stroke-linecap="round"/>
</svg>""",
    ),
    (
        "astronaut",
        "นักบินอวกาศ",
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">
  <defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0f172a"/><stop offset="100%" stop-color="#1d4ed8"/></linearGradient></defs>
  <rect width="120" height="120" fill="url(#bg)"/>
  <circle cx="20" cy="22" r="2" fill="#fef08a"/>
  <circle cx="96" cy="26" r="2.4" fill="#ffffff"/>
  <circle cx="102" cy="62" r="1.6" fill="#bae6fd"/>
  <circle cx="18" cy="70" r="1.5" fill="#ffffff" fill-opacity="0.8"/>
  <path d="M22 122 C24 94 40 86 60 86 C80 86 96 94 98 122 Z" fill="#f8fafc"/>
  <rect x="44" y="98" width="32" height="14" rx="4" fill="#e2e8f0" stroke="#94a3b8" stroke-width="1.5"/>
  <circle cx="52" cy="105" r="3" fill="#0ea5e9"/>
  <circle cx="62" cy="105" r="3" fill="#f43f5e"/>
  <rect x="68" y="102" width="5" height="6" rx="1.5" fill="#22c55e"/>
  <rect x="26" y="48" width="8" height="20" rx="4" fill="#0ea5e9"/>
  <rect x="86" y="48" width="8" height="20" rx="4" fill="#0ea5e9"/>
  <circle cx="60" cy="57" r="29" fill="#f8fafc" stroke="#cbd5e1" stroke-width="2"/>
  <ellipse cx="60" cy="58" rx="22" ry="18.5" fill="#1e293b"/>
  <circle cx="60" cy="60" r="15" fill="#fde0c6"/>
  <path d="M45 57 C46 47 54 44 61 44 C69 44 74 49 75 57 C71 52 65 50 58 51 C52 51 48 53 45 57 Z" fill="#334155"/>
  <circle cx="54" cy="60" r="2.6" fill="#1e293b"/>
  <circle cx="66" cy="60" r="2.6" fill="#1e293b"/>
  <circle cx="55" cy="59" r="1" fill="#ffffff"/>
  <circle cx="67" cy="59" r="1" fill="#ffffff"/>
  <ellipse cx="49" cy="64.5" rx="3" ry="1.8" fill="#fb7185" fill-opacity="0.45"/>
  <ellipse cx="71" cy="64.5" rx="3" ry="1.8" fill="#fb7185" fill-opacity="0.45"/>
  <path d="M55.5 66.5 Q60 70.5 64.5 66.5" fill="none" stroke="#9a3412" stroke-width="2" stroke-linecap="round"/>
  <ellipse cx="60" cy="58" rx="22" ry="18.5" fill="#38bdf8" fill-opacity="0.16" stroke="#0ea5e9" stroke-width="2"/>
  <path d="M44 48 Q51 41 62 43" fill="none" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round" opacity="0.7"/>
</svg>""",
    ),
)

CARTOON_AVATARS: list[dict[str, str]] = [
    {
        "id": avatar_id,
        "name": label,
        "data_url": "data:image/svg+xml;base64," + base64.b64encode(svg.strip().encode("utf-8")).decode("ascii"),
    }
    for avatar_id, label, svg in _CARTOON_AVATAR_SPECS
]
CARTOON_AVATAR_MAP: dict[str, dict[str, str]] = {item["id"]: item for item in CARTOON_AVATARS}


# ==================== USER PROFILE ENDPOINTS ====================
@app.get("/profile/avatars")
async def list_cartoon_avatars() -> dict[str, Any]:
    return {"avatars": CARTOON_AVATARS}


@app.put("/profile/avatar/preset", response_model=UserPublic)
async def select_preset_avatar(
    payload: AvatarPresetRequest,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> UserPublic:
    preset = CARTOON_AVATAR_MAP.get(payload.avatar_id.strip())
    if preset is None:
        raise HTTPException(status_code=400, detail="ไม่พบรูปอวตาร์ที่เลือก")

    with get_db_connection() as conn:
        conn.execute(
            "UPDATE users SET avatar_data_url = ? WHERE id = ?",
            (preset["data_url"], current_user["id"]),
        )
        conn.commit()
        updated = conn.execute(
            f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.id = ?",
            (current_user["id"],),
        ).fetchone()
    return _row_to_user_public(updated)


@app.get("/profile", response_model=UserPublic)
async def get_my_profile(current_user: dict[str, Any] = Depends(require_registered_user)) -> UserPublic:
    return _row_to_user_public(current_user)


@app.put("/profile", response_model=UserPublic)
async def update_my_profile(
    payload: ProfileUpdate,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> UserPublic:
    allowed_genders = {"", "male", "female", "other", "unspecified"}
    gender_val = payload.gender.strip().lower()
    if gender_val not in allowed_genders:
        raise HTTPException(status_code=400, detail="ค่าเพศไม่ถูกต้อง")

    with get_db_connection() as conn:
        conn.execute(
            """
            UPDATE users
            SET full_name = ?, gender = ?, birth_date = ?, phone = ?,
                email = ?, organization = ?, position = ?, bio = ?
            WHERE id = ?
            """,
            (
                payload.full_name.strip(),
                gender_val,
                payload.birth_date.strip(),
                payload.phone.strip(),
                payload.email.strip(),
                payload.organization.strip(),
                payload.position.strip(),
                payload.bio.strip(),
                current_user["id"],
            ),
        )
        conn.commit()
        updated = conn.execute(
            f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.id = ?",
            (current_user["id"],),
        ).fetchone()
    return _row_to_user_public(updated)


@app.post("/profile/avatar", response_model=UserPublic)
async def upload_my_avatar(
    file: UploadFile = File(..., description="Profile image file"),
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> UserPublic:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="กรุณาอัปโหลดไฟล์รูปภาพเท่านั้น")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="ไฟล์รูปภาพว่างเปล่า")
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="ขนาดไฟล์รูปโปรไฟล์ต้องไม่เกิน 10 MB")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            normalized = ImageOps.exif_transpose(img).convert("RGB")
            square = ImageOps.fit(normalized, (256, 256), method=Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            square.save(buf, format="JPEG", quality=85)
            avatar_data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="ไฟล์รูปภาพไม่ถูกต้องหรือเสียหาย") from exc

    with get_db_connection() as conn:
        conn.execute(
            "UPDATE users SET avatar_data_url = ? WHERE id = ?",
            (avatar_data_url, current_user["id"]),
        )
        conn.commit()
        updated = conn.execute(
            f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.id = ?",
            (current_user["id"],),
        ).fetchone()
    return _row_to_user_public(updated)


@app.delete("/profile/avatar", response_model=UserPublic)
async def delete_my_avatar(current_user: dict[str, Any] = Depends(require_registered_user)) -> UserPublic:
    with get_db_connection() as conn:
        conn.execute("UPDATE users SET avatar_data_url = '' WHERE id = ?", (current_user["id"],))
        conn.commit()
        updated = conn.execute(
            f"SELECT {USER_SELECT_COLS} FROM users u WHERE u.id = ?",
            (current_user["id"],),
        ).fetchone()
    return _row_to_user_public(updated)


@app.post("/profile/password")
async def change_my_password(
    payload: PasswordChangeRequest,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, str]:
    _validate_strong_password(payload.new_password)
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT password FROM users WHERE id = ?",
            (current_user["id"],),
        ).fetchone()
        if row is None or not hmac.compare_digest(row["password"], payload.current_password):
            raise HTTPException(status_code=400, detail="รหัสผ่านปัจจุบันไม่ถูกต้อง")
        conn.execute(
            "UPDATE users SET password = ? WHERE id = ?",
            (payload.new_password, current_user["id"]),
        )
        conn.commit()
    return {"status": "password_updated"}


class SeriesImageItem(BaseModel):
    filename: str = Field(default="xray_qa.jpg", max_length=240)
    image_width: int = Field(default=800, ge=1, le=20000)
    image_height: int = Field(default=800, ge=1, le=20000)
    conf_used: float = Field(default=0.30, ge=0.0, le=1.0)
    analyzed: bool = False
    projection: str = Field(default="TIBIA / FIBULA", max_length=64)
    marker: str = Field(default="R", max_length=8)
    predictions: list[dict[str, Any]] = Field(default_factory=list)
    annotated_data_url: str = Field(..., min_length=20)
    original_data_url: str | None = None
    qa: dict[str, Any] = Field(default_factory=dict)


class SaveQaRecordRequest(BaseModel):
    record_id: int | None = None
    filename: str = Field(default="xray_qa.jpg", max_length=240)
    image_width: int = Field(default=800, ge=1, le=20000)
    image_height: int = Field(default=800, ge=1, le=20000)
    conf_used: float = Field(default=0.30, ge=0.0, le=1.0)
    predictions: list[dict[str, Any]] = Field(default_factory=list)
    annotated_data_url: str = Field(..., min_length=20)
    original_data_url: str | None = None
    series_items: list[SeriesImageItem] | None = None
    active_index: int = Field(default=0, ge=0)


def _reencode_data_url_to_jpeg_b64(data_url: str, max_side: int = 1280, quality: int = 88) -> str:
    raw = data_url.strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        img_bytes = base64.b64decode(raw, validate=False)
        with Image.open(io.BytesIO(img_bytes)) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="รูปแบบไฟล์ภาพผลวิเคราะห์ไม่ถูกต้อง") from exc

    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ==================== USER HISTORY & QA SAVE ENDPOINTS ====================
@app.get("/history")
async def get_my_history(current_user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
    if current_user.get("is_guest"):
        return {"records": []}
    with get_db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM scan_records WHERE user_id = ? ORDER BY id DESC LIMIT 50",
            (current_user["id"],),
        ).fetchall()
    return {"records": [_serialize_record(r) for r in rows]}


@app.delete("/history/{record_id}")
async def delete_my_history_record(
    record_id: int,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, str]:
    with get_db_connection() as conn:
        row = conn.execute("SELECT id, user_id FROM scan_records WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="ไม่พบประวัติผลตรวจที่ต้องการลบ")
        if row["user_id"] != current_user["id"] and current_user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="ไม่มีสิทธิ์ลบรายการผลตรวจนี้")
        conn.execute("DELETE FROM scan_records WHERE id = ?", (record_id,))
        conn.commit()
    return {"status": "deleted"}


@app.post("/records/save-qa")
async def save_qa_analysis_record(
    payload: SaveQaRecordRequest,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, Any]:
    """Save or update a full Fujifilm DR Series study (1 or more radiographs + per-image QA state & predictions)."""
    serialized_series: list[dict[str, Any]] = []
    if payload.series_items:
        for item in payload.series_items[:30]:
            ann_b64 = _reencode_data_url_to_jpeg_b64(item.annotated_data_url, max_side=1100, quality=84)
            orig_b64 = (
                _reencode_data_url_to_jpeg_b64(item.original_data_url, max_side=1024, quality=82)
                if item.original_data_url
                else ann_b64
            )
            serialized_series.append(
                {
                    "filename": (item.filename or "xray.jpg").strip()[:240],
                    "image_width": item.image_width,
                    "image_height": item.image_height,
                    "conf_used": item.conf_used,
                    "analyzed": bool(item.analyzed),
                    "projection": (item.projection or "TIBIA / FIBULA").strip()[:64],
                    "marker": "L" if str(item.marker).upper() == "L" else "R",
                    "predictions": item.predictions or [],
                    "original_data_url": f"data:image/jpeg;base64,{orig_b64}",
                    "annotated_data_url": f"data:image/jpeg;base64,{ann_b64}",
                    "qa": item.qa or {},
                }
            )

    if serialized_series:
        cover_idx = min(max(0, payload.active_index), len(serialized_series) - 1)
        cover = serialized_series[cover_idx]
        annotated_b64 = cover["annotated_data_url"].split(",", 1)[1]
        original_b64 = cover["original_data_url"].split(",", 1)[1]
        cover_width = int(cover["image_width"])
        cover_height = int(cover["image_height"])
        cover_conf = float(cover["conf_used"])
        all_preds = [p for it in serialized_series for p in (it.get("predictions") or [])]
        cover_preds = cover.get("predictions") or []
        total_det_count = len(all_preds)
        max_conf = max((float(p.get("confidence", 0.0)) for p in all_preds), default=0.0)
        preds_json = json.dumps(cover_preds, ensure_ascii=False)
        series_json = json.dumps(serialized_series, ensure_ascii=False)
        if len(serialized_series) > 1:
            clean_filename = (payload.filename or f"Series ({len(serialized_series)} ภาพ): {cover['filename']}").strip()[:240]
        else:
            clean_filename = (cover["filename"] or payload.filename or "xray_qa.jpg").strip()[:240]
    else:
        annotated_b64 = _reencode_data_url_to_jpeg_b64(payload.annotated_data_url, max_side=1280, quality=88)
        original_b64 = (
            _reencode_data_url_to_jpeg_b64(payload.original_data_url, max_side=1024, quality=85)
            if payload.original_data_url
            else annotated_b64
        )
        cover_width = payload.image_width
        cover_height = payload.image_height
        cover_conf = payload.conf_used
        preds = payload.predictions or []
        total_det_count = len(preds)
        max_conf = max((float(p.get("confidence", 0.0)) for p in preds), default=0.0)
        preds_json = json.dumps(preds, ensure_ascii=False)
        series_json = ""
        clean_filename = (payload.filename or "xray_qa.jpg").strip()[:240]

    with get_db_connection() as conn:
        saved_id: int | None = None
        is_update = False
        if payload.record_id is not None:
            existing = conn.execute(
                "SELECT id, user_id, original_image_b64 FROM scan_records WHERE id = ?",
                (payload.record_id,),
            ).fetchone()
            if existing is not None and (
                existing["user_id"] == current_user["id"] or current_user.get("role") == "admin"
            ):
                final_orig_b64 = original_b64 if (serialized_series or payload.original_data_url) else existing["original_image_b64"]
                conn.execute(
                    """
                    UPDATE scan_records
                    SET filename = ?, image_width = ?, image_height = ?, conf_used = ?,
                        detection_count = ?, max_confidence = ?, predictions_json = ?,
                        original_image_b64 = ?, annotated_image_b64 = ?, series_json = ?
                    WHERE id = ?
                    """,
                    (
                        clean_filename,
                        cover_width,
                        cover_height,
                        cover_conf,
                        total_det_count,
                        max_conf,
                        preds_json,
                        final_orig_b64,
                        annotated_b64,
                        series_json,
                        existing["id"],
                    ),
                )
                conn.commit()
                saved_id = int(existing["id"])
                is_update = True

        if saved_id is None:
            saved_id = insert_returning_id(
                conn,
                """
                INSERT INTO scan_records (
                    user_id, filename, image_width, image_height,
                    conf_used, detection_count, max_confidence,
                    predictions_json, original_image_b64, annotated_image_b64, series_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    current_user["id"],
                    clean_filename,
                    cover_width,
                    cover_height,
                    cover_conf,
                    total_det_count,
                    max_conf,
                    preds_json,
                    original_b64,
                    annotated_b64,
                    series_json,
                    _utc_now_iso(),
                ),
            )
            conn.commit()

        saved_row = conn.execute("SELECT * FROM scan_records WHERE id = ?", (saved_id,)).fetchone()
        if saved_row is None:
            raise HTTPException(status_code=500, detail="ไม่สามารถอ่านข้อมูลผลวิเคราะห์ที่บันทึกได้")
        serialized = _serialize_record(saved_row)

    return {"status": "updated" if is_update else "saved", "record_id": saved_id, "record": serialized}


# ==================== FRIENDS, CHAT & SCAN SHARING ENDPOINTS ====================
def _serialize_public_peer(
    row: Any,
    conn: DatabaseConnection | None = None,
) -> dict[str, Any]:
    last_seen = row["last_seen_at"] if "last_seen_at" in row.keys() else ""
    is_online = False
    if conn is not None:
        s_row = conn.execute(
            "SELECT MAX(last_seen_at) AS max_seen FROM sessions WHERE user_id = ?",
            (row["id"],),
        ).fetchone()
        sess_seen = s_row["max_seen"] if s_row else ""
        is_online = _compute_is_online(sess_seen, bool(sess_seen))
    return {
        "id": row["id"],
        "account_code": row["account_code"] or "",
        "username": row["username"],
        "full_name": row["full_name"] or "",
        "role": row["role"],
        "position": row["position"] or "",
        "organization": row["organization"] or "",
        "avatar_data_url": row["avatar_data_url"] or "",
        "last_seen_at": last_seen or "",
        "is_online": is_online,
    }


def _get_friendship_between(
    conn: DatabaseConnection, uid1: int, uid2: int
) -> Any:
    return conn.execute(
        """
        SELECT * FROM friendships
        WHERE (requester_id = ? AND addressee_id = ?)
           OR (requester_id = ? AND addressee_id = ?)
        LIMIT 1
        """,
        (uid1, uid2, uid2, uid1),
    ).fetchone()


def _serialize_message_row(
    conn: DatabaseConnection, row: Any, current_user_id: int
) -> dict[str, Any]:
    shared_record: dict[str, Any] | None = None
    if row["shared_record_id"] is not None:
        rec = conn.execute(
            """
            SELECT sr.*, u.username AS owner_username, u.full_name AS owner_full_name
            FROM scan_records sr
            LEFT JOIN users u ON u.id = sr.user_id
            WHERE sr.id = ?
            """,
            (row["shared_record_id"],),
        ).fetchone()
        if rec is not None:
            serialized = _serialize_record(rec)
            serialized["owner_username"] = rec["owner_username"] or ""
            serialized["owner_full_name"] = rec["owner_full_name"] or ""
            shared_record = serialized

    return {
        "id": row["id"],
        "sender_id": row["sender_id"],
        "receiver_id": row["receiver_id"],
        "is_mine": row["sender_id"] == current_user_id,
        "content": row["content"] or "",
        "shared_record_id": row["shared_record_id"],
        "shared_record": shared_record,
        "is_read": bool(row["is_read"]),
        "created_at": row["created_at"],
    }


@app.get("/friends/search")
async def search_friends(
    q: str = Query(default="", max_length=120),
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, Any]:
    me_id = current_user["id"]
    query = q.strip()

    with get_db_connection() as conn:
        if query:
            like = f"%{query.lower()}%"
            rows = conn.execute(
                """
                SELECT id, account_code, username, full_name, role, position, organization, avatar_data_url, last_seen_at
                FROM users
                WHERE id != ? AND is_active = 1
                  AND (
                    LOWER(account_code) LIKE ?
                    OR LOWER(username) LIKE ?
                    OR LOWER(full_name) LIKE ?
                    OR LOWER(organization) LIKE ?
                  )
                ORDER BY
                    CASE WHEN LOWER(account_code) = ? THEN 0
                         WHEN LOWER(username) = ? THEN 1
                         ELSE 2 END,
                    id DESC
                LIMIT 20
                """,
                (me_id, like, like, like, like, query.lower(), query.lower()),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, account_code, username, full_name, role, position, organization, avatar_data_url, last_seen_at
                FROM users
                WHERE id != ? AND is_active = 1
                ORDER BY id DESC
                LIMIT 12
                """,
                (me_id,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            rel = _get_friendship_between(conn, me_id, row["id"])
            if rel is None:
                rel_status = "none"
                friendship_id = None
            elif rel["status"] == "accepted":
                rel_status = "accepted"
                friendship_id = rel["id"]
            elif rel["requester_id"] == me_id:
                rel_status = "pending_sent"
                friendship_id = rel["id"]
            else:
                rel_status = "pending_received"
                friendship_id = rel["id"]

            peer = _serialize_public_peer(row, conn)
            peer["friendship_status"] = rel_status
            peer["friendship_id"] = friendship_id
            results.append(peer)

    return {"results": results}


@app.get("/friends")
async def list_friends(current_user: dict[str, Any] = Depends(require_registered_user)) -> dict[str, Any]:
    me_id = current_user["id"]
    with get_db_connection() as conn:
        rel_rows = conn.execute(
            """
            SELECT * FROM friendships
            WHERE requester_id = ? OR addressee_id = ?
            ORDER BY updated_at DESC, id DESC
            """,
            (me_id, me_id),
        ).fetchall()

        friends: list[dict[str, Any]] = []
        incoming_requests: list[dict[str, Any]] = []
        outgoing_requests: list[dict[str, Any]] = []
        total_unread_messages = 0

        for rel in rel_rows:
            other_id = rel["addressee_id"] if rel["requester_id"] == me_id else rel["requester_id"]
            peer_row = conn.execute(
                """
                SELECT id, account_code, username, full_name, role, position, organization, avatar_data_url, last_seen_at
                FROM users WHERE id = ? AND is_active = 1
                """,
                (other_id,),
            ).fetchone()
            if peer_row is None:
                continue

            peer = _serialize_public_peer(peer_row, conn)
            peer["friendship_id"] = rel["id"]
            peer["friendship_created_at"] = rel["created_at"]

            if rel["status"] == "accepted":
                unread_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM messages
                    WHERE sender_id = ? AND receiver_id = ? AND is_read = 0
                    """,
                    (other_id, me_id),
                ).fetchone()
                unread_cnt = int(unread_row["cnt"]) if unread_row else 0
                total_unread_messages += unread_cnt

                last_msg = conn.execute(
                    """
                    SELECT content, shared_record_id, sender_id, created_at
                    FROM messages
                    WHERE (sender_id = ? AND receiver_id = ?)
                       OR (sender_id = ? AND receiver_id = ?)
                    ORDER BY id DESC LIMIT 1
                    """,
                    (me_id, other_id, other_id, me_id),
                ).fetchone()

                if last_msg is not None:
                    preview = (last_msg["content"] or "").strip()
                    if not preview and last_msg["shared_record_id"] is not None:
                        preview = "แชร์ผลการตรวจภาพ X-ray"
                    elif preview and last_msg["shared_record_id"] is not None:
                        preview = f"[ผลตรวจ X-ray] {preview}"
                    peer["last_message_preview"] = preview
                    peer["last_message_at"] = last_msg["created_at"]
                    peer["last_message_mine"] = last_msg["sender_id"] == me_id
                else:
                    peer["last_message_preview"] = ""
                    peer["last_message_at"] = rel["updated_at"]
                    peer["last_message_mine"] = False

                peer["unread_count"] = unread_cnt
                friends.append(peer)
            elif rel["addressee_id"] == me_id:
                incoming_requests.append(peer)
            else:
                outgoing_requests.append(peer)

        friends.sort(key=lambda f: f.get("last_message_at") or "", reverse=True)

    return {
        "my_account_code": current_user.get("account_code") or "",
        "friends": friends,
        "incoming_requests": incoming_requests,
        "outgoing_requests": outgoing_requests,
        "total_unread_messages": total_unread_messages,
        "total_badge_count": total_unread_messages + len(incoming_requests),
    }


@app.post("/friends/request")
async def send_friend_request(
    payload: FriendRequestCreate,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, Any]:
    me_id = current_user["id"]

    with get_db_connection() as conn:
        target = None
        if payload.target_user_id is not None:
            target = conn.execute(
                "SELECT id, account_code, username, full_name, role, position, organization, avatar_data_url, is_active FROM users WHERE id = ?",
                (payload.target_user_id,),
            ).fetchone()
        elif payload.account_code and payload.account_code.strip():
            code = payload.account_code.strip().upper()
            target = conn.execute(
                "SELECT id, account_code, username, full_name, role, position, organization, avatar_data_url, is_active FROM users WHERE UPPER(account_code) = ? OR LOWER(username) = LOWER(?)",
                (code, payload.account_code.strip()),
            ).fetchone()
        else:
            raise HTTPException(status_code=400, detail="กรุณาระบุผู้ใช้หรือ Account ID ที่ต้องการเพิ่มเพื่อน")

        if target is None or not bool(target["is_active"]):
            raise HTTPException(status_code=404, detail="ไม่พบบัญชีผู้ใช้งานที่ระบุ")
        if target["id"] == me_id:
            raise HTTPException(status_code=400, detail="ไม่สามารถเพิ่มบัญชีของตัวเองเป็นเพื่อนได้")

        now = _utc_now_iso()
        existing = _get_friendship_between(conn, me_id, target["id"])
        if existing is not None:
            if existing["status"] == "accepted":
                return {"status": "already_friends", "friendship_id": existing["id"]}
            if existing["requester_id"] == target["id"]:
                conn.execute(
                    "UPDATE friendships SET status = 'accepted', updated_at = ? WHERE id = ?",
                    (now, existing["id"]),
                )
                conn.commit()
                return {"status": "accepted", "friendship_id": existing["id"]}
            return {"status": "already_pending", "friendship_id": existing["id"]}

        friendship_id = insert_returning_id(
            conn,
            """
            INSERT INTO friendships (requester_id, addressee_id, status, created_at, updated_at)
            VALUES (?, ?, 'pending', ?, ?)
            """,
            (me_id, target["id"], now, now),
        )
        conn.commit()
        return {"status": "pending", "friendship_id": friendship_id}


@app.post("/friends/requests/{friendship_id}/respond")
async def respond_friend_request(
    friendship_id: int,
    payload: FriendRespondRequest,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, Any]:
    me_id = current_user["id"]
    with get_db_connection() as conn:
        rel = conn.execute(
            "SELECT * FROM friendships WHERE id = ?",
            (friendship_id,),
        ).fetchone()
        if rel is None:
            raise HTTPException(status_code=404, detail="ไม่พบคำขอเป็นเพื่อนที่ระบุ")
        if rel["addressee_id"] != me_id or rel["status"] != "pending":
            raise HTTPException(status_code=403, detail="คุณไม่มีสิทธิ์จัดการคำขอนี้")

        if payload.action == "accept":
            conn.execute(
                "UPDATE friendships SET status = 'accepted', updated_at = ? WHERE id = ?",
                (_utc_now_iso(), friendship_id),
            )
            conn.commit()
            return {"status": "accepted", "friendship_id": friendship_id}

        conn.execute("DELETE FROM friendships WHERE id = ?", (friendship_id,))
        conn.commit()
        return {"status": "declined", "friendship_id": friendship_id}


@app.delete("/friends/{friendship_id}")
async def remove_friendship(
    friendship_id: int,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, str]:
    me_id = current_user["id"]
    with get_db_connection() as conn:
        rel = conn.execute(
            "SELECT * FROM friendships WHERE id = ?",
            (friendship_id,),
        ).fetchone()
        if rel is None:
            raise HTTPException(status_code=404, detail="ไม่พบข้อมูลความเป็นเพื่อน")
        if rel["requester_id"] != me_id and rel["addressee_id"] != me_id:
            raise HTTPException(status_code=403, detail="ไม่มีสิทธิ์ดำเนินการนี้")
        conn.execute("DELETE FROM friendships WHERE id = ?", (friendship_id,))
        conn.commit()
    return {"status": "removed"}


@app.get("/messages/{friend_id}")
async def get_conversation_messages(
    friend_id: int,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, Any]:
    me_id = current_user["id"]
    with get_db_connection() as conn:
        rel = _get_friendship_between(conn, me_id, friend_id)
        if rel is None or rel["status"] != "accepted":
            raise HTTPException(status_code=403, detail="ต้องเป็นเพื่อนกันก่อนจึงจะดูข้อความได้")

        peer_row = conn.execute(
            """
            SELECT id, account_code, username, full_name, role, position, organization, avatar_data_url, last_seen_at
            FROM users WHERE id = ?
            """,
            (friend_id,),
        ).fetchone()
        if peer_row is None:
            raise HTTPException(status_code=404, detail="ไม่พบผู้ใช้งาน")

        # Mark incoming messages from this friend as read
        conn.execute(
            """
            UPDATE messages SET is_read = 1
            WHERE sender_id = ? AND receiver_id = ? AND is_read = 0
            """,
            (friend_id, me_id),
        )
        conn.commit()

        msg_rows = conn.execute(
            """
            SELECT * FROM (
                SELECT * FROM messages
                WHERE (sender_id = ? AND receiver_id = ?)
                   OR (sender_id = ? AND receiver_id = ?)
                ORDER BY id DESC
                LIMIT 100
            ) sub
            ORDER BY id ASC
            """,
            (me_id, friend_id, friend_id, me_id),
        ).fetchall()

        messages = [_serialize_message_row(conn, m, me_id) for m in msg_rows]
        friend_info = _serialize_public_peer(peer_row, conn)

    friend_info["friendship_id"] = rel["id"]
    return {"friend": friend_info, "messages": messages}


@app.post("/messages/{friend_id}")
async def send_message_to_friend(
    friend_id: int,
    payload: SendMessageRequest,
    current_user: dict[str, Any] = Depends(require_registered_user),
) -> dict[str, Any]:
    me_id = current_user["id"]
    content = payload.content.strip()
    shared_record_id = payload.shared_record_id

    if not content and shared_record_id is None:
        raise HTTPException(status_code=400, detail="กรุณากรอกข้อความหรือเลือกผลการตรวจที่ต้องการแชร์")

    with get_db_connection() as conn:
        rel = _get_friendship_between(conn, me_id, friend_id)
        if rel is None or rel["status"] != "accepted":
            raise HTTPException(status_code=403, detail="ต้องเป็นเพื่อนกันก่อนจึงจะส่งข้อความหรือแชร์ผลตรวจได้")

        if shared_record_id is not None:
            rec = conn.execute(
                "SELECT id, user_id FROM scan_records WHERE id = ?",
                (shared_record_id,),
            ).fetchone()
            if rec is None:
                raise HTTPException(status_code=404, detail="ไม่พบผลการตรวจ X-ray ที่ต้องการแชร์")
            if rec["user_id"] != me_id and current_user.get("role") != "admin":
                raise HTTPException(status_code=403, detail="คุณสามารถแชร์ได้เฉพาะผลการตรวจของบัญชีคุณเอง")

        now = _utc_now_iso()
        msg_id = insert_returning_id(
            conn,
            """
            INSERT INTO messages (sender_id, receiver_id, content, shared_record_id, is_read, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (me_id, friend_id, content, shared_record_id, now),
        )
        conn.execute(
            "UPDATE friendships SET updated_at = ? WHERE id = ?",
            (now, rel["id"]),
        )
        conn.commit()

        saved_row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        serialized_msg = _serialize_message_row(conn, saved_row, me_id)

    return {"message": serialized_msg}


# ==================== ADMIN CONTROL DASHBOARD ENDPOINTS ====================
@app.get("/admin/overview")
async def admin_overview(staff_user: dict[str, Any] = Depends(require_staff)) -> dict[str, Any]:
    actor_is_super = staff_user["role"] == "admin"
    actor_id = staff_user["id"]

    with get_db_connection() as conn:
        settings = get_system_settings(conn)
        user_rows = conn.execute(
            f"""
            SELECT
                {USER_SELECT_COLS},
                u.password,
                (SELECT MAX(s.last_seen_at) FROM sessions s WHERE s.user_id = u.id) AS active_session_seen,
                COUNT(sr.id) AS scan_count,
                COALESCE(SUM(CASE WHEN sr.detection_count > 0 THEN 1 ELSE 0 END), 0) AS fracture_scan_count,
                MAX(sr.created_at) AS last_scan_at
            FROM users u
            LEFT JOIN scan_records sr ON sr.user_id = u.id
            WHERE COALESCE(u.auth_provider, '') != 'guest'
            GROUP BY u.id
            ORDER BY
                CASE
                    WHEN LOWER(u.username) = LOWER(?) THEN 0
                    WHEN u.role = 'admin' THEN 1
                    WHEN u.role = 'co_admin' THEN 2
                    ELSE 3
                END,
                u.id DESC
            """,
            (ADMIN_USERNAME,),
        ).fetchall()

        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN sr.detection_count > 0 THEN 1 ELSE 0 END), 0) AS fracture_scans
            FROM scan_records sr
            JOIN users u ON u.id = sr.user_id
            WHERE COALESCE(u.auth_provider, '') != 'guest'
            """
        ).fetchone()

    users_list: list[dict[str, Any]] = []
    for row in user_rows:
        target_role = row["role"] or "user"
        is_root = _is_root_admin_username(row["username"])
        is_self = row["id"] == actor_id
        sess_seen = row["active_session_seen"] or ""
        is_online = _compute_is_online(sess_seen, bool(sess_seen))

        can_view_password = actor_is_super or target_role == "user" or is_self
        can_inspect = actor_is_super or target_role == "user" or is_self
        can_change_role = actor_is_super and not is_root and not is_self
        can_manage = (
            (actor_is_super and not is_root and not is_self)
            or (staff_user["role"] == "co_admin" and target_role == "user")
        )

        users_list.append(
            {
                "id": row["id"],
                "account_code": row["account_code"] or "",
                "username": row["username"],
                "password": row["password"] if can_view_password else None,
                "role": target_role,
                "is_root_admin": is_root,
                "is_active": bool(row["is_active"]),
                "is_online": is_online,
                "last_seen_at": row["last_seen_at"] or "",
                "created_at": row["created_at"],
                "full_name": row["full_name"] or "",
                "gender": row["gender"] or "",
                "birth_date": row["birth_date"] or "",
                "phone": row["phone"] or "",
                "email": row["email"] or "",
                "organization": row["organization"] or "",
                "position": row["position"] or "",
                "bio": row["bio"] or "",
                "avatar_data_url": row["avatar_data_url"] or "",
                "scan_count": row["scan_count"],
                "fracture_scan_count": row["fracture_scan_count"],
                "last_scan_at": row["last_scan_at"],
                "can_view_password": can_view_password,
                "can_inspect": can_inspect,
                "can_change_role": can_change_role,
                "can_manage": can_manage,
            }
        )

    model: Any = model_state.get("model")
    return {
        "admin": staff_user["username"],
        "actor_role": staff_user["role"],
        "actor_id": actor_id,
        "is_super_admin": actor_is_super,
        "system": {
            "database": DB_BACKEND,
            "model_loaded": model is not None,
            "model_path": model_state.get("model_path"),
            "classes": model.names if model is not None else {},
            "default_conf": settings["default_conf"],
            "allow_registration": settings["allow_registration"],
            "total_users": len(users_list),
            "active_users": sum(1 for u in users_list if u["is_active"]),
            "online_users": sum(1 for u in users_list if u["is_online"]),
            "total_scans": stats_row["total_scans"] if stats_row else 0,
            "fracture_scans": stats_row["fracture_scans"] if stats_row else 0,
        },
        "users": users_list,
    }


@app.get("/admin/users/{user_id}/records")
async def admin_user_records(
    user_id: int,
    staff_user: dict[str, Any] = Depends(require_staff),
) -> dict[str, Any]:
    with get_db_connection() as conn:
        user_row = conn.execute(
            f"""
            SELECT
                {USER_SELECT_COLS},
                u.password,
                (SELECT MAX(s.last_seen_at) FROM sessions s WHERE s.user_id = u.id) AS active_session_seen
            FROM users u WHERE u.id = ?
            """,
            (user_id,),
        ).fetchone()
        if user_row is None:
            raise HTTPException(status_code=404, detail="ไม่พบผู้ใช้งานที่ระบุ")

        if staff_user["role"] == "co_admin" and user_row["role"] != "user" and user_row["id"] != staff_user["id"]:
            raise HTTPException(
                status_code=403,
                detail="ผู้ช่วยแอดมินสามารถเข้าดูข้อมูลและผลตรวจได้เฉพาะบัญชีผู้ใช้งานทั่วไปเท่านั้น",
            )

        record_rows = conn.execute(
            "SELECT * FROM scan_records WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()

    sess_seen = user_row["active_session_seen"] or ""
    is_online = _compute_is_online(sess_seen, bool(sess_seen))
    return {
        "user": {
            "id": user_row["id"],
            "account_code": user_row["account_code"] or "",
            "username": user_row["username"],
            "password": user_row["password"],
            "role": user_row["role"],
            "is_active": bool(user_row["is_active"]),
            "is_online": is_online,
            "last_seen_at": user_row["last_seen_at"] or "",
            "created_at": user_row["created_at"],
            "full_name": user_row["full_name"] or "",
            "gender": user_row["gender"] or "",
            "birth_date": user_row["birth_date"] or "",
            "phone": user_row["phone"] or "",
            "email": user_row["email"] or "",
            "organization": user_row["organization"] or "",
            "position": user_row["position"] or "",
            "bio": user_row["bio"] or "",
            "avatar_data_url": user_row["avatar_data_url"] or "",
        },
        "records": [_serialize_record(r) for r in record_rows],
    }


@app.patch("/admin/users/{user_id}")
async def admin_update_user(
    user_id: int,
    payload: AdminUserUpdate,
    staff_user: dict[str, Any] = Depends(require_staff),
) -> dict[str, Any]:
    actor_is_super = staff_user["role"] == "admin"

    with get_db_connection() as conn:
        target = conn.execute(
            "SELECT id, username, role, is_active FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if target is None:
            raise HTTPException(status_code=404, detail="ไม่พบผู้ใช้งานที่ระบุ")

        is_root = _is_root_admin_username(target["username"])
        is_self = target["id"] == staff_user["id"]
        target_role = target["role"] or "user"

        if is_root:
            raise HTTPException(status_code=400, detail="ไม่สามารถแก้ไขสิทธิ์หรือระงับบัญชีแอดมินหลักของระบบได้")

        # Role change: strictly Super Admin ONLY
        if payload.role is not None:
            new_role = payload.role.strip().lower()
            if not actor_is_super:
                raise HTTPException(status_code=403, detail="เฉพาะแอดมินสูงสุดเท่านั้นที่สามารถกำหนดระดับสิทธิ์ได้")
            if new_role not in VALID_ROLES:
                raise HTTPException(status_code=400, detail="ระดับสิทธิ์ไม่ถูกต้อง (รองรับ admin, co_admin, user)")
            if is_self:
                raise HTTPException(status_code=400, detail="ไม่สามารถเปลี่ยนระดับสิทธิ์ของบัญชีตัวเองได้")
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, user_id))

        # Suspend / password update hierarchy enforcement
        if payload.is_active is not None or payload.password is not None:
            if not actor_is_super and target_role != "user":
                raise HTTPException(
                    status_code=403,
                    detail="ผู้ช่วยแอดมินไม่สามารถแก้ไขหรือระงับบัญชีแอดมินหรือผู้ช่วยแอดมินได้",
                )
            if payload.is_active is False and is_self:
                raise HTTPException(status_code=400, detail="ไม่สามารถระงับบัญชีตัวเองได้")

        if payload.is_active is not None:
            conn.execute(
                "UPDATE users SET is_active = ? WHERE id = ?",
                (1 if payload.is_active else 0, user_id),
            )
            if not payload.is_active:
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
                conn.execute("UPDATE users SET last_seen_at = '' WHERE id = ?", (user_id,))

        if payload.password is not None:
            conn.execute(
                "UPDATE users SET password = ? WHERE id = ?",
                (payload.password, user_id),
            )

        conn.commit()
        updated = conn.execute(
            "SELECT id, account_code, username, password, role, is_active, created_at, last_seen_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()

    return {
        "status": "updated",
        "user": {
            "id": updated["id"],
            "account_code": updated["account_code"] or "",
            "username": updated["username"],
            "password": updated["password"],
            "role": updated["role"],
            "is_active": bool(updated["is_active"]),
            "created_at": updated["created_at"],
            "last_seen_at": updated["last_seen_at"] or "",
        },
    }


@app.delete("/admin/users/{user_id}")
async def admin_delete_user(
    user_id: int,
    staff_user: dict[str, Any] = Depends(require_staff),
) -> dict[str, str]:
    actor_is_super = staff_user["role"] == "admin"
    with get_db_connection() as conn:
        target = conn.execute(
            "SELECT id, username, role FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if target is None:
            raise HTTPException(status_code=404, detail="ไม่พบผู้ใช้งานที่ระบุ")
        if _is_root_admin_username(target["username"]) or target["id"] == staff_user["id"]:
            raise HTTPException(status_code=400, detail="ไม่สามารถลบบัญชีแอดมินหลักหรือบัญชีตัวเองได้")
        if not actor_is_super and target["role"] != "user":
            raise HTTPException(
                status_code=403,
                detail="ผู้ช่วยแอดมินไม่สามารถลบบัญชีแอดมินหรือผู้ช่วยแอดมินได้",
            )

        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
    return {"status": "deleted"}


@app.delete("/admin/records/{record_id}")
async def admin_delete_record(
    record_id: int,
    staff_user: dict[str, Any] = Depends(require_staff),
) -> dict[str, str]:
    with get_db_connection() as conn:
        owner = conn.execute(
            """
            SELECT sr.id, u.role AS owner_role
            FROM scan_records sr
            JOIN users u ON u.id = sr.user_id
            WHERE sr.id = ?
            """,
            (record_id,),
        ).fetchone()
        if owner is None:
            raise HTTPException(status_code=404, detail="ไม่พบรายการวิเคราะห์ที่ระบุ")
        if staff_user["role"] == "co_admin" and owner["owner_role"] != "user":
            raise HTTPException(
                status_code=403,
                detail="ผู้ช่วยแอดมินไม่สามารถลบประวัติการวิเคราะห์ของแอดมินหรือผู้ช่วยแอดมินได้",
            )
        conn.execute("DELETE FROM scan_records WHERE id = ?", (record_id,))
        conn.commit()
    return {"status": "deleted"}


@app.patch("/admin/settings")
async def admin_update_settings(
    payload: SystemSettingsUpdate,
    admin_user: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with get_db_connection() as conn:
        if payload.default_conf is not None:
            conn.execute(
                """
                INSERT INTO system_settings (key, value) VALUES ('default_conf', ?)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """,
                (f"{payload.default_conf:.2f}",),
            )
        if payload.allow_registration is not None:
            conn.execute(
                """
                INSERT INTO system_settings (key, value) VALUES ('allow_registration', ?)
                ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                """,
                ("1" if payload.allow_registration else "0",),
            )
        conn.commit()
        settings = get_system_settings(conn)
    return {"status": "updated", "settings": settings}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
