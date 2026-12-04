import json
import os
import re
import socket
import sqlite3
import struct
from contextlib import contextmanager
from datetime import datetime, timezone
from urllib.parse import urlparse

import psycopg2
from psycopg2.extras import Json as PgJson, RealDictCursor
from werkzeug.security import generate_password_hash

from config import Config

_initialized = False
_use_sqlite = False
_resolved_hostaddr = None
SQLITE_PATH = os.path.join(Config.BASE_DIR, "healthsure.db")


def _resolve_via_public_dns(hostname: str) -> str | None:
    """Resolve A record via 8.8.8.8 if local system DNS refuses the query."""
    try:
        tid = b"\xaa\xbb"
        header = tid + b"\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00"
        qname = b"".join(
            bytes([len(part)]) + part.encode("ascii")
            for part in hostname.split(".")
        ) + b"\x00"
        packet = header + qname + b"\x00\x01\x00\x01"
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(3.0)
        sock.sendto(packet, ("8.8.8.8", 53))
        data, _ = sock.recvfrom(1024)
        sock.close()
        idx = 12 + len(qname) + 4
        ancount = struct.unpack("!H", data[6:8])[0]
        for _ in range(ancount):
            if idx >= len(data):
                break
            if (data[idx] & 0xC0) == 0xC0:
                idx += 2
            else:
                while idx < len(data) and data[idx] != 0:
                    idx += data[idx] + 1
                idx += 1
            rtype, _, _, rdlength = struct.unpack("!HHIH", data[idx : idx + 10])
            idx += 10
            if rtype == 1 and rdlength == 4:
                return socket.inet_ntoa(data[idx : idx + 4])
            idx += rdlength
    except Exception:
        return None
    return None


def _pg_connect(cursor_factory=None):
    global _resolved_hostaddr
    kwargs = {"connect_timeout": 6}
    if cursor_factory is not None:
        kwargs["cursor_factory"] = cursor_factory
    if _resolved_hostaddr:
        kwargs["hostaddr"] = _resolved_hostaddr
    try:
        return psycopg2.connect(Config.DATABASE_URL, **kwargs)
    except psycopg2.OperationalError as exc:
        if "could not translate host name" in str(exc) and not _resolved_hostaddr:
            host = urlparse(Config.DATABASE_URL).hostname
            if host:
                ip = _resolve_via_public_dns(host)
                if ip:
                    _resolved_hostaddr = ip
                    kwargs["hostaddr"] = ip
                    return psycopg2.connect(Config.DATABASE_URL, **kwargs)
        raise


class Json:
    """Wrapper for JSON values compatible with both PostgreSQL JSONB and SQLite TEXT."""

    def __init__(self, value):
        self.value = value


def _pg_json_or_raw(val):
    if isinstance(val, Json):
        return PgJson(val.value)
    return val


def _sqlite_val(val):
    if isinstance(val, Json):
        return json.dumps(val.value)
    if isinstance(val, datetime):
        return val.isoformat()
    return val


def _parse_sqlite_row(row):
    if row is None:
        return None
    d = dict(row)
    for col in ("inputs", "comparison", "risk_assessment"):
        if col in d and isinstance(d[col], str):
            try:
                d[col] = json.loads(d[col])
            except Exception:
                pass
    if "created_at" in d:
        val = d["created_at"]
        if isinstance(val, str):
            try:
                d["created_at"] = datetime.fromisoformat(val.replace("Z", "+00:00"))
            except Exception:
                d["created_at"] = datetime.now(timezone.utc)
        elif val is None:
            d["created_at"] = datetime.now(timezone.utc)
    if "id" in d:
        d["_id"] = d["id"]
    return d


class _SqliteCursorWrapper:
    def __init__(self, cur):
        self._cur = cur

    def execute(self, sql, params=()):
        q = sql.replace("%s", "?").replace("NOW()", "CURRENT_TIMESTAMP")
        returning_id = False
        if re.search(r"RETURNING\s+id\s*;?", q, re.IGNORECASE):
            returning_id = True
            q = re.sub(r"RETURNING\s+id\s*;?", ";", q, flags=re.IGNORECASE)
        converted = tuple(_sqlite_val(p) for p in params)
        self._cur.execute(q, converted)
        self._returning_id = returning_id

    def fetchone(self):
        if getattr(self, "_returning_id", False):
            return {"id": self._cur.lastrowid}
        return _parse_sqlite_row(self._cur.fetchone())

    def fetchall(self):
        return [_parse_sqlite_row(r) for r in self._cur.fetchall()]


def _init_sqlite():
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            status TEXT NOT NULL DEFAULT 'active',
            age INTEGER,
            gender TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            user_name TEXT NOT NULL,
            user_email TEXT NOT NULL,
            inputs TEXT NOT NULL,
            predicted_annual_inr REAL NOT NULL,
            predicted_monthly_inr REAL NOT NULL,
            comparison TEXT NOT NULL,
            model_name TEXT NOT NULL,
            risk_assessment TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            subject TEXT NOT NULL,
            message TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'new',
            created_at TEXT NOT NULL
        );
        """
    )
    cur.execute("SELECT id FROM users WHERE role = 'admin' LIMIT 1;")
    if not cur.fetchone():
        cur.execute(
            """
            INSERT INTO users (full_name, username, email, phone, password_hash, role, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'admin', 'active', ?);
            """,
            (
                "System Administrator",
                Config.ADMIN_USERNAME,
                Config.ADMIN_EMAIL.lower(),
                "+91 90000 00000",
                generate_password_hash(Config.ADMIN_PASSWORD),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
    conn.commit()
    conn.close()


def _ensure_schema():
    global _initialized, _use_sqlite
    if _initialized:
        return

    if Config.DATABASE_URL:
        try:
            with _pg_connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS users (
                            id SERIAL PRIMARY KEY,
                            full_name VARCHAR(150) NOT NULL DEFAULT 'User',
                            username VARCHAR(100),
                            email VARCHAR(180) UNIQUE NOT NULL,
                            phone VARCHAR(40),
                            password_hash TEXT NOT NULL DEFAULT '',
                            role VARCHAR(20) NOT NULL DEFAULT 'user',
                            status VARCHAR(20) NOT NULL DEFAULT 'active',
                            age INTEGER,
                            gender VARCHAR(20),
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );

                        ALTER TABLE users ADD COLUMN IF NOT EXISTS full_name VARCHAR(150) NOT NULL DEFAULT 'User';
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS username VARCHAR(100);
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS phone VARCHAR(40);
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS password_hash TEXT NOT NULL DEFAULT '';
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS role VARCHAR(20) NOT NULL DEFAULT 'user';
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'active';
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS age INTEGER;
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS gender VARCHAR(20);
                        ALTER TABLE users ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

                        DO $$
                        DECLARE r RECORD;
                        BEGIN
                            FOR r IN
                                SELECT table_name, column_name
                                FROM information_schema.columns
                                WHERE table_schema = 'public'
                                  AND table_name IN ('users', 'predictions', 'feedback')
                                  AND is_nullable = 'NO'
                                  AND column_name NOT IN ('id', 'email')
                            LOOP
                                EXECUTE format('ALTER TABLE %I ALTER COLUMN %I DROP NOT NULL', r.table_name, r.column_name);
                            END LOOP;
                        END $$;

                        CREATE TABLE IF NOT EXISTS predictions (
                            id SERIAL PRIMARY KEY,
                            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                            user_name VARCHAR(150) NOT NULL DEFAULT '',
                            user_email VARCHAR(180) NOT NULL DEFAULT '',
                            inputs JSONB NOT NULL DEFAULT '{}'::jsonb,
                            predicted_annual_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                            predicted_monthly_inr DOUBLE PRECISION NOT NULL DEFAULT 0,
                            comparison JSONB NOT NULL DEFAULT '{}'::jsonb,
                            model_name VARCHAR(120) NOT NULL DEFAULT 'Random Forest Regressor',
                            risk_assessment JSONB NOT NULL DEFAULT '{}'::jsonb,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );

                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS user_id INTEGER;
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS user_name VARCHAR(150) NOT NULL DEFAULT '';
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS user_email VARCHAR(180) NOT NULL DEFAULT '';
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS inputs JSONB NOT NULL DEFAULT '{}'::jsonb;
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS predicted_annual_inr DOUBLE PRECISION NOT NULL DEFAULT 0;
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS predicted_monthly_inr DOUBLE PRECISION NOT NULL DEFAULT 0;
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS comparison JSONB NOT NULL DEFAULT '{}'::jsonb;
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS model_name VARCHAR(120) NOT NULL DEFAULT 'Random Forest Regressor';
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS risk_assessment JSONB NOT NULL DEFAULT '{}'::jsonb;
                        ALTER TABLE predictions ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

                        CREATE TABLE IF NOT EXISTS feedback (
                            id SERIAL PRIMARY KEY,
                            name VARCHAR(150) NOT NULL,
                            email VARCHAR(180) NOT NULL,
                            subject VARCHAR(200) NOT NULL,
                            message TEXT NOT NULL,
                            status VARCHAR(20) NOT NULL DEFAULT 'new',
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        ALTER TABLE feedback ADD COLUMN IF NOT EXISTS subject VARCHAR(200) NOT NULL DEFAULT 'General Inquiry';
                        ALTER TABLE feedback ADD COLUMN IF NOT EXISTS status VARCHAR(20) NOT NULL DEFAULT 'new';
                        ALTER TABLE feedback ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
                        """
                    )
                    cur.execute("SELECT id FROM users WHERE role = 'admin' LIMIT 1;")
                    if not cur.fetchone():
                        cur.execute(
                            """
                            INSERT INTO users (full_name, username, email, phone, password_hash, role, status, created_at)
                            VALUES (%s, %s, %s, %s, %s, 'admin', 'active', %s);
                            """,
                            (
                                "System Administrator",
                                Config.ADMIN_USERNAME,
                                Config.ADMIN_EMAIL.lower(),
                                "+91 90000 00000",
                                generate_password_hash(Config.ADMIN_PASSWORD),
                                datetime.now(timezone.utc),
                            ),
                        )
                conn.commit()
            _use_sqlite = False
            _initialized = True
            return
        except psycopg2.OperationalError as exc:
            print(f"[DB] Neon PostgreSQL unreachable ({exc}). Falling back to local SQLite: {SQLITE_PATH}")

    _init_sqlite()
    _use_sqlite = True
    _initialized = True


class _PgCursorWrapper:
    def __init__(self, cur):
        self._cur = cur

    def execute(self, sql, params=()):
        converted = tuple(_pg_json_or_raw(p) for p in params)
        self._cur.execute(sql, converted)

    def fetchone(self):
        return _parse_sqlite_row(self._cur.fetchone())

    def fetchall(self):
        return [_parse_sqlite_row(r) for r in self._cur.fetchall()]


@contextmanager
def get_cursor(commit: bool = False):
    """Yield a database cursor (Neon PostgreSQL, or local SQLite fallback if offline)."""
    _ensure_schema()
    if _use_sqlite:
        conn = sqlite3.connect(SQLITE_PATH)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            yield _SqliteCursorWrapper(cur)
            if commit:
                conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        conn = _pg_connect(cursor_factory=RealDictCursor)
        try:
            with conn.cursor() as cur:
                yield _PgCursorWrapper(cur)
            if commit:
                conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def with_id_alias(row):
    """Attach `_id` alias to a dict row so existing templates work seamlessly."""
    if row is None:
        return None
    d = dict(row)
    if "id" in d:
        d["_id"] = d["id"]
    return d


def with_id_aliases(rows):
    return [with_id_alias(r) for r in rows]


__all__ = ["get_cursor", "Json", "with_id_alias", "with_id_aliases"]
