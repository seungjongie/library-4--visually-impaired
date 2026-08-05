# -*- coding: utf-8 -*-
"""완료된 인터뷰를 감상문 형태로 SQLite에 누적 저장한다.

별도 DB 서버 없이 로컬 파일 하나로 굴러가야 해서(GPU 서버 프로토타입 단계)
SQLite를 쓴다. 실제 서비스로 갈 땐 book_key를 진짜 ISBN으로 교체하고,
Postgres 등으로 옮기는 것을 권장.
"""
import datetime
import os
import sqlite3

DB_PATH = os.environ.get(
    "VOICE_RAG_REVIEW_DB",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reviews.db"),
)


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_title TEXT NOT NULL,
            book_key TEXT NOT NULL,
            review_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )"""
    )
    return conn


def save_review(book_title: str, book_key: str, review_text: str) -> None:
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO reviews (book_title, book_key, review_text, created_at) VALUES (?, ?, ?, ?)",
            (book_title, book_key, review_text, datetime.datetime.utcnow().isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def get_reviews_for_book(book_key: str) -> list:
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT book_title, review_text, created_at FROM reviews WHERE book_key = ? ORDER BY created_at DESC",
            (book_key,),
        ).fetchall()
        return [{"book_title": r[0], "review_text": r[1], "created_at": r[2]} for r in rows]
    finally:
        conn.close()
