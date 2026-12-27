"""Read-only, parameterized SQL tools for querying HOSE Gold & Intraday tables."""

from __future__ import annotations

from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from config.settings import settings


def _serialize_row(row: Any) -> dict[str, Any]:
    """Convert SQLAlchemy RowMapping values to JSON-safe Python primitives."""
    result: dict[str, Any] = {}
    for key, value in dict(row).items():
        if hasattr(value, "isoformat"):
            result[key] = value.isoformat()
        elif isinstance(value, float):
            result[key] = round(value, 4)
        else:
            result[key] = value
    return result


class HOSEDatabaseReader:
    """Safe, read-only query interface over PostgreSQL HOSE Gold tables."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or create_engine(settings.postgres_url, pool_pre_ping=True)

    def get_stock_technicals(self, symbol: str, days: int = 5) -> dict[str, Any]:
        """Fetch latest OHLCV and technical indicators (RSI, MACD, SMA, BB) for a symbol."""
        clean_symbol = symbol.strip().upper()
        safe_days = max(1, min(int(days), 60))

        sql = text(
            """
            SELECT
                timestamp, symbol, open, high, low, close, prev_close, pct_change,
                volume, sma20, sma50, sma200, rsi14, macd, macd_signal, macd_hist,
                bb_upper, bb_middle, bb_lower, volume_ratio
            FROM stock_indicators
            WHERE UPPER(symbol) = :symbol
            ORDER BY timestamp DESC
            LIMIT :limit
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(sql, {"symbol": clean_symbol, "limit": safe_days}).mappings().all()

        records = [_serialize_row(r) for r in rows]
        return {
            "symbol": clean_symbol,
            "count": len(records),
            "latest": records[0] if records else None,
            "history": records,
        }

    def screen_hose_signals(
        self,
        *,
        signal_type: str | None = None,
        strength: str | None = None,
        max_rsi: float | None = None,
        min_rsi: float | None = None,
        min_volume_ratio: float | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Screen HOSE stocks by recent signals and/or latest technical indicator thresholds."""
        safe_limit = max(1, min(int(limit), 30))

        # Branch 1: Technical indicator screening (RSI / Volume Ratio) on latest trading session
        if max_rsi is not None or min_rsi is not None or min_volume_ratio is not None:
            clauses = ["1=1"]
            params: dict[str, Any] = {"limit": safe_limit}
            if max_rsi is not None:
                clauses.append("rsi14 <= :max_rsi")
                params["max_rsi"] = float(max_rsi)
            if min_rsi is not None:
                clauses.append("rsi14 >= :min_rsi")
                params["min_rsi"] = float(min_rsi)
            if min_volume_ratio is not None:
                clauses.append("volume_ratio >= :min_volume_ratio")
                params["min_volume_ratio"] = float(min_volume_ratio)

            where_sql = " AND ".join(clauses)
            sql = text(
                f"""
                WITH latest AS (
                    SELECT DISTINCT ON (symbol)
                        symbol, timestamp, close, pct_change, rsi14, macd,
                        macd_signal, volume, volume_ratio, sma20, sma50
                    FROM stock_indicators
                    ORDER BY symbol, timestamp DESC
                )
                SELECT *
                FROM latest
                WHERE {where_sql}
                ORDER BY rsi14 ASC NULLS LAST
                LIMIT :limit
                """
            )
            with self.engine.connect() as conn:
                rows = conn.execute(sql, params).mappings().all()
            return {
                "mode": "indicator_screen",
                "count": len(rows),
                "matches": [_serialize_row(r) for r in rows],
            }

        # Branch 2: Recent trading signals screening
        clauses = ["1=1"]
        params = {"limit": safe_limit}
        if signal_type:
            clauses.append("UPPER(signal_type) = UPPER(:signal_type)")
            params["signal_type"] = signal_type.strip()
        if strength:
            clauses.append("UPPER(signal_strength) = UPPER(:strength)")
            params["strength"] = strength.strip()

        where_sql = " AND ".join(clauses)
        sql = text(
            f"""
            SELECT timestamp, symbol, signal_type, signal_strength,
                   close_price, pct_change, description
            FROM stock_signals
            WHERE {where_sql}
            ORDER BY timestamp DESC
            LIMIT :limit
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        return {
            "mode": "recent_signals",
            "count": len(rows),
            "matches": [_serialize_row(r) for r in rows],
        }

    def get_intraday_anomalies(
        self,
        *,
        symbol: str | None = None,
        alert_type: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch recent HOSE intraday anomalies (whale trades, volume spikes, near ceiling/floor)."""
        safe_limit = max(1, min(int(limit), 30))
        clauses = ["1=1"]
        params: dict[str, Any] = {"limit": safe_limit}
        if symbol:
            clauses.append("UPPER(symbol) = UPPER(:symbol)")
            params["symbol"] = symbol.strip()
        if alert_type:
            clauses.append("UPPER(alert_type) = UPPER(:alert_type)")
            params["alert_type"] = alert_type.strip()

        where_sql = " AND ".join(clauses)
        sql = text(
            f"""
            SELECT detected_at, symbol, alert_type, price, pct_change,
                   volume, trade_value_vnd, severity, message
            FROM intraday_alerts
            WHERE {where_sql}
            ORDER BY detected_at DESC
            LIMIT :limit
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        return {
            "count": len(rows),
            "anomalies": [_serialize_row(r) for r in rows],
        }
