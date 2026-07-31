#!/usr/bin/env python3
"""
Convert penny bot CSV logs to SQLite for easier analysis.
Run periodically via cron to keep DB updated.
"""
import sqlite3
import csv
import os

DB_PATH = "/opt/polymarket-weather/btc5m.db"
DATA_DIR = "/opt/polymarket-weather"

def create_tables(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS trades (
            timestamp TEXT,
            slug TEXT,
            direction TEXT,
            price REAL,
            shares REAL,
            seconds_left INTEGER,
            latency_ms INTEGER,
            status TEXT,
            PRIMARY KEY (timestamp, slug, status)
        );

        CREATE TABLE IF NOT EXISTS prices (
            timestamp TEXT,
            slug TEXT,
            seconds_left INTEGER,
            up_ask REAL,
            down_ask REAL,
            leader TEXT,
            leader_price REAL,
            btc_binance REAL,
            btc_chainlink REAL,
            PRIMARY KEY (timestamp, slug)
        );

        CREATE TABLE IF NOT EXISTS book (
            timestamp TEXT,
            slug TEXT,
            seconds_left INTEGER,
            side TEXT,
            best_bid REAL,
            best_ask REAL,
            bid_depth_5c REAL,
            ask_depth_5c REAL,
            bid_levels INTEGER,
            ask_levels INTEGER,
            PRIMARY KEY (timestamp, slug, side)
        );

        CREATE TABLE IF NOT EXISTS resolutions (
            timestamp TEXT,
            slug TEXT,
            open_chainlink REAL,
            close_chainlink REAL,
            close_binance REAL,
            diff_cl REAL,
            direction TEXT,
            ctf_winner TEXT,
            ctf_payout_0 INTEGER,
            ctf_payout_1 INTEGER,
            PRIMARY KEY (slug)
        );

        CREATE INDEX IF NOT EXISTS idx_prices_slug ON prices(slug);
        CREATE INDEX IF NOT EXISTS idx_prices_secs ON prices(seconds_left);
        CREATE INDEX IF NOT EXISTS idx_book_slug ON book(slug);
        CREATE INDEX IF NOT EXISTS idx_trades_slug ON trades(slug);
        CREATE INDEX IF NOT EXISTS idx_trades_status ON trades(status);
    """)

def load_csv(conn, table, filepath, columns):
    if not os.path.exists(filepath):
        print(f"  {filepath}: not found, skipping")
        return 0

    rows = 0
    with open(filepath) as f:
        # Skip header
        header = f.readline().strip().split(",")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < len(columns):
                # Pad with empty strings
                parts.extend([""] * (len(columns) - len(parts)))

            values = []
            for i, col in enumerate(columns):
                val = parts[i] if i < len(parts) else ""
                values.append(val)

            placeholders = ",".join(["?"] * len(columns))
            try:
                conn.execute(
                    f"INSERT OR IGNORE INTO {table} VALUES ({placeholders})",
                    values
                )
                rows += 1
            except Exception as e:
                pass  # skip duplicates

    conn.commit()
    return rows

def main():
    conn = sqlite3.connect(DB_PATH)
    create_tables(conn)

    print("Loading CSVs into SQLite...")

    # Trades
    n = load_csv(conn, "trades", f"{DATA_DIR}/penny_log.csv",
        ["timestamp", "slug", "direction", "price", "shares", "seconds_left", "latency_ms", "status"])
    print(f"  trades: {n} rows")

    # Also load btc5m trades
    n = load_csv(conn, "trades", f"{DATA_DIR}/btc_5m_log.csv",
        ["timestamp", "slug", "direction", "price", "shares", "seconds_left", "latency_ms", "status"])
    print(f"  trades (btc5m): {n} rows")

    # Prices (penny)
    n = load_csv(conn, "prices", f"{DATA_DIR}/penny_prices.csv",
        ["timestamp", "slug", "seconds_left", "up_ask", "down_ask", "leader", "leader_price", "btc_binance", "btc_chainlink"])
    print(f"  prices (penny): {n} rows")

    # Prices (btc5m)
    n = load_csv(conn, "prices", f"{DATA_DIR}/btc_5m_prices.csv",
        ["timestamp", "slug", "seconds_left", "up_ask", "down_ask", "leader", "leader_price", "btc_binance", "btc_chainlink"])
    print(f"  prices (btc5m): {n} rows")

    # Book
    n = load_csv(conn, "book", f"{DATA_DIR}/btc_5m_book.csv",
        ["timestamp", "slug", "seconds_left", "side", "best_bid", "best_ask", "bid_depth_5c", "ask_depth_5c", "bid_levels", "ask_levels"])
    print(f"  book: {n} rows")

    # Resolutions
    n = load_csv(conn, "resolutions", f"{DATA_DIR}/btc_5m_resolutions.csv",
        ["timestamp", "slug", "open_chainlink", "close_chainlink", "close_binance", "diff_cl", "direction", "ctf_winner", "ctf_payout_0", "ctf_payout_1"])
    print(f"  resolutions: {n} rows")

    # Print summary
    print("\n=== Database summary ===")
    for table in ["trades", "prices", "book", "resolutions"]:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count} rows")

    slugs = conn.execute("SELECT COUNT(DISTINCT slug) FROM prices").fetchone()[0]
    print(f"  unique markets: {slugs}")

    # Quick analysis to verify
    print("\n=== Quick queries ===")

    wins = conn.execute("SELECT COUNT(*) FROM trades WHERE status LIKE '%WIN%'").fetchone()[0]
    losses = conn.execute("SELECT COUNT(*) FROM trades WHERE status = 'LOSS'").fetchone()[0]
    print(f"  Wins: {wins}, Losses: {losses}")

    # Markets with highest volatility
    print("\n  Top volatile markets (by price range):")
    rows = conn.execute("""
        SELECT slug,
               MAX(leader_price) - MIN(leader_price) as vol,
               COUNT(*) as snapshots
        FROM prices
        WHERE leader_price > 0.1
        GROUP BY slug
        HAVING snapshots > 5
        ORDER BY vol DESC
        LIMIT 5
    """).fetchall()
    for r in rows:
        print(f"    {r[0][-25:]}: vol={r[1]:.3f} ({r[2]} snapshots)")

    conn.close()
    print(f"\nDatabase saved to {DB_PATH}")
    print(f"Size: {os.path.getsize(DB_PATH) / 1024 / 1024:.1f} MB")

if __name__ == "__main__":
    main()
