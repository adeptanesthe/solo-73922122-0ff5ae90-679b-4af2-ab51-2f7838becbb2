"""报价批次的 SQLite 持久化。

任意时刻至多一个批次处于 active；换批在单个事务里原子完成，
估值读取在同一读事务内取快照，保证一次估值的两个端点用同一批报价。
"""

import sqlite3
import threading
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    status     TEXT NOT NULL CHECK (status IN ('active', 'superseded'))
);
CREATE TABLE IF NOT EXISTS bonds (
    batch_id INTEGER NOT NULL REFERENCES batches(id),
    idx      INTEGER NOT NULL,
    name     TEXT NOT NULL,
    c1 INTEGER NOT NULL, c2 INTEGER NOT NULL,
    c3 INTEGER NOT NULL, c4 INTEGER NOT NULL,
    bid INTEGER NOT NULL, ask INTEGER NOT NULL,
    PRIMARY KEY (batch_id, idx)
);
"""


class Store:
    def __init__(self, path):
        self.path = str(path)
        self._swap_lock = threading.Lock()
        conn = self._connect()
        try:
            conn.executescript(SCHEMA)
        finally:
            conn.close()

    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _read_snapshot(self, conn, row):
        """在读事务内取一个批次的一致性快照（批号 + 状态 + 债券）。"""
        bonds = conn.execute(
            "SELECT name, c1, c2, c3, c4, bid, ask FROM bonds"
            " WHERE batch_id = ? ORDER BY idx",
            (row["id"],),
        ).fetchall()
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "status": row["status"],
            "bonds": [
                {
                    "name": b["name"],
                    "cfs": [b["c1"], b["c2"], b["c3"], b["c4"]],
                    "bid": b["bid"],
                    "ask": b["ask"],
                }
                for b in bonds
            ],
        }

    def active_batch(self):
        """当前生效批的一致性快照（批号 + 债券），无生效批时返回 None。"""
        conn = self._connect()
        try:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT id, created_at, status FROM batches WHERE status = 'active'"
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            snap = self._read_snapshot(conn, row)
            conn.commit()  # 读事务结束；快照内部必然一致
            return snap
        finally:
            conn.close()

    def get_batch(self, batch_id):
        """按批号取任意状态批次的快照（验单用，superseded 旧批亦可查）。

        批次只增不改不删，因此换批后旧估值单仍可凭批号验算；
        批号不存在时返回 None。
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT id, created_at, status FROM batches WHERE id = ?",
                (batch_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                return None
            snap = self._read_snapshot(conn, row)
            conn.commit()
            return snap
        finally:
            conn.close()

    def activate(self, bonds):
        """原子地把一批新报价置为生效（旧批转为 superseded），返回新批号。"""
        with self._swap_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    "UPDATE batches SET status = 'superseded' WHERE status = 'active'"
                )
                cur = conn.execute(
                    "INSERT INTO batches (created_at, status) VALUES (?, 'active')",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"),),
                )
                batch_id = cur.lastrowid
                conn.executemany(
                    "INSERT INTO bonds (batch_id, idx, name, c1, c2, c3, c4, bid, ask)"
                    " VALUES (?,?,?,?,?,?,?,?,?)",
                    [
                        (batch_id, i, b["name"], *b["cfs"], b["bid"], b["ask"])
                        for i, b in enumerate(bonds)
                    ],
                )
                conn.commit()
                return batch_id
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
