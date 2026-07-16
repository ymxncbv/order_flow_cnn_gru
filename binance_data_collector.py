import json
import pymysql
import pymysql.cursors
from dbutils.pooled_db import PooledDB
import websocket
import time
import datetime
import threading
import requests
import queue
import logging
import backoff
import sys
import os
from typing import List
from ratelimit import limits, sleep_and_retry
from collections import defaultdict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

# Binance API and WebSocket configuration
BASE_URL = "https://fapi.binance.com"
WEBSOCKET_URL = "wss://fstream.binance.com/ws/{}@kline_{}"
LIQUIDATION_WEBSOCKET_URL = "wss://fstream.binance.com/ws/{}@forceOrder"
AGGTRADE_WEBSOCKET_URL = "wss://fstream.binance.com/ws/{}@aggTrade"
CALLS_PER_MINUTE = 1200
PERIOD = 60  # seconds
CLEANUP_INTERVAL = 24 * 60 * 60  # Run cleanup every 24 hours
RETENTION_DAYS = 30  # Keep liquidations, trades, and open interest for 30 days
LIQUIDATION_BATCH_INTERVAL = 10  # Seconds for liquidation batch
TRADE_BATCH_INTERVAL = 60  # Seconds for trade batch
BATCH_SIZE_LIMIT = 1000  # Process batch if size exceeds this
HEALTH_CHECK_INTERVAL = 5 * 60  # Check queue emptiness every 5 minutes
LARGE_LIQUIDATION_THRESHOLD = 0.1  # Alert for liquidations > 0.1 BTC

# Valid Binance timeframes
VALID_TIMEFRAMES = [
    "1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h",
    "1d", "3d", "1w", "1M"
]

# Default comment mapping for timeframes
TIMEFRAME_DEFAULT_COMMENT_MAP = {
    "1m": "short_term",
    "3m": "short_term",
    "5m": "short_term",
    "15m": "medium_term",
    "30m": "medium_term",
    "1h": "long_term",
    "2h": "long_term",
    "4h": "longer_term",
    "6h": "longer_term",
    "8h": "longer_term",
    "12h": "longer_term",
    "1d": "daily",
    "3d": "multi_day",
    "1w": "weekly",
    "1M": "monthly"
}

# Load MySQL configuration
if not os.path.exists("mysql_config.json"):
    logging.error("mysql_config.json not found in current directory")
    sys.exit(1)

with open("mysql_config.json", "r") as config_file:
    content = config_file.read()
    if not content.strip():
        logging.error("mysql_config.json is empty")
        sys.exit(1)
    try:
        config_data = json.loads(content)
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse mysql_config.json: {e}")
        sys.exit(1)

    MYSQL_CONFIG = config_data["mysql"]
    CONFIG = {
        "symbols": [config_data["symbol"]],
        "intervals": [
            {"timeframe": "5m", "comment": "Short term"},
            {"timeframe": "15m", "comment": "Mid term"},
            {"timeframe": "1h", "comment": "Long term"}
        ],
        "historical_days": 20,
        "database": {
            "prefix": "",
            "table_prefix": "kline",
            "trade_table": "trades",
            "open_interest_table": "open_interest"
        },
        "http_endpoint": "http://http_server:8000/candle",
        "kline_timeout": 10,
        "trade_timeout": 10
    }

# Global queues
liquidation_queue = queue.Queue()
trade_queue = queue.Queue()

# Global dictionaries to track last message timestamps
last_kline_message_time = {}  # Key: (symbol, timeframe), Value: timestamp
last_trade_message_time = {}  # Key: symbol, Value: timestamp

# Global shutdown event
shutdown_event = threading.Event()

# Database connection pool
_db_pool = {}

# Validate timeframes
def validate_intervals():
    invalid_timeframes = [
        interval["timeframe"] for interval in CONFIG["intervals"]
        if interval["timeframe"] not in VALID_TIMEFRAMES
    ]
    if invalid_timeframes:
        raise ValueError(f"Invalid timeframes: {invalid_timeframes}. Must be one of {VALID_TIMEFRAMES}")

# Initialize database and create tables
def init_db(db_name, table_name=None):
    if db_name not in _db_pool:
        logging.debug(f"Creating database connection pool for {db_name}")
        try:
            _db_pool[db_name] = PooledDB(
                creator=pymysql,
                host=MYSQL_CONFIG["host"],
                port=MYSQL_CONFIG["port"],
                user=MYSQL_CONFIG["user"],
                password=MYSQL_CONFIG["password"],
                database=MYSQL_CONFIG["database"],
                maxconnections=10,
                cursorclass=pymysql.cursors.DictCursor
            )
        except pymysql.Error as e:
            logging.error(f"MySQL connection pool error for {db_name}: {e}")
            raise
    conn = _db_pool[db_name].connection()
    with conn.cursor() as cursor:
        try:
            for interval_config in CONFIG["intervals"]:
                timeframe = interval_config["timeframe"]
                comment = interval_config.get("comment", TIMEFRAME_DEFAULT_COMMENT_MAP.get(timeframe, "default"))
                kline_table_name = f"{CONFIG['database']['table_prefix']}_{timeframe}_{comment.replace(' ', '_').lower()}"
                cursor.execute(f'''
                    CREATE TABLE IF NOT EXISTS {kline_table_name} (
                        open_time BIGINT PRIMARY KEY,
                        `open` DECIMAL(20,8),
                        high DECIMAL(20,8),
                        low DECIMAL(20,8),
                        `close` DECIMAL(20,8),
                        volume DECIMAL(20,8),
                        close_time BIGINT,
                        quote_asset_volume DECIMAL(20,8),
                        number_of_trades INTEGER,
                        taker_buy_base_asset_volume DECIMAL(20,8),
                        taker_buy_quote_asset_volume DECIMAL(20,8),
                        `ignore` DECIMAL(20,8)
                    )
                ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS liquidations (
                    symbol VARCHAR(20),
                    side VARCHAR(10),
                    order_type VARCHAR(20),
                    time_in_force VARCHAR(10),
                    quantity DECIMAL(20,8),
                    price DECIMAL(20,8),
                    average_price DECIMAL(20,8),
                    order_status VARCHAR(20),
                    last_filled_quantity DECIMAL(20,8),
                    filled_accumulated_quantity DECIMAL(20,8),
                    time BIGINT,
                    event_time BIGINT,
                    PRIMARY KEY (symbol, time)
                )
            ''')
            cursor.execute(f'''
                CREATE TABLE IF NOT EXISTS {CONFIG["database"]["trade_table"]} (
                    symbol VARCHAR(20),
                    price DECIMAL(20,8),
                    quantity DECIMAL(20,8),
                    is_buyer_maker INTEGER,
                    time BIGINT,
                    event_time BIGINT,
                    PRIMARY KEY (symbol, time)
                )
            ''')
            for interval_config in CONFIG["intervals"]:
                timeframe = interval_config["timeframe"]
                comment = interval_config.get("comment", TIMEFRAME_DEFAULT_COMMENT_MAP.get(timeframe, "default"))
                oi_table_name = f"open_interest_{timeframe}_{comment.replace(' ', '_').lower()}"
                cursor.execute(f'''
                    CREATE TABLE IF NOT EXISTS {oi_table_name} (
                        symbol VARCHAR(20),
                        sum_open_interest DECIMAL(20,8),
                        sum_open_interest_value DECIMAL(20,8),
                        circulating_supply DECIMAL(20,8),
                        timestamp BIGINT,
                        timeframe VARCHAR(10),
                        PRIMARY KEY (symbol, timestamp, timeframe)
                    )
                ''')
            conn.commit()
        except pymysql.Error as e:
            logging.error(f"MySQL error creating tables for {db_name}: {e}")
            conn.rollback()
            raise
    return conn, cursor

# Get the latest open_time from the database
def get_latest_open_time(db_name, table_name):
    conn = _db_pool[db_name].connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(f"SELECT MAX(open_time) FROM {table_name}")
            result = cursor.fetchone()
            return result['MAX(open_time)'] if result['MAX(open_time)'] is not None else 0
    except pymysql.Error as e:
        logging.error(f"MySQL error fetching latest open_time for {table_name}: {e}")
        return 0
    finally:
        conn.close()

# Get the latest open interest timestamp from the database
def get_latest_open_interest_timestamp(db_name, symbol, timeframe, comment):
    conn = _db_pool[db_name].connection()
    try:
        with conn.cursor() as cursor:
            oi_table_name = f"open_interest_{timeframe}_{comment.replace(' ', '_').lower()}"
            cursor.execute(f"SELECT MAX(timestamp) FROM {oi_table_name} WHERE symbol = %s AND timeframe = %s", (symbol, timeframe))
            result = cursor.fetchone()
            return result['MAX(timestamp)'] if result['MAX(timestamp)'] is not None else 0
    except pymysql.Error as e:
        logging.error(f"MySQL error fetching latest open interest timestamp for {oi_table_name}: {e}")
        return 0
    finally:
        conn.close()

# Convert timeframe to milliseconds
def timeframe_to_ms(timeframe: str) -> int:
    timeframe_map = {
        '1m': 60 * 1000,
        '3m': 3 * 60 * 1000,
        '5m': 5 * 60 * 1000,
        '15m': 15 * 60 * 1000,
        '30m': 30 * 60 * 1000,
        '1h': 60 * 60 * 1000,
        '2h': 2 * 60 * 1000,
        '4h': 4 * 60 * 1000,
        '6h': 6 * 60 * 1000,
        '8h': 8 * 60 * 1000,
        '12h': 12 * 60 * 1000,
        '1d': 24 * 60 * 60 * 1000,
        '3d': 3 * 24 * 60 * 60 * 1000,
        '1w': 7 * 24 * 60 * 60 * 1000,
        '1M': 30 * 24 * 60 * 60 * 1000
    }
    return timeframe_map.get(timeframe.lower(), 60 * 1000)

# Fetch historical klines with rate limiting
@sleep_and_retry
@limits(calls=CALLS_PER_MINUTE, period=PERIOD)
def get_klines(symbol: str, interval: str, start_time: int, limit: int = 1000) -> List:
    endpoint = "/fapi/v1/klines"
    params = {
        "symbol": symbol.upper(),
        "interval": interval,
        "startTime": start_time,
        "limit": limit
    }
    try:
        response = requests.get(BASE_URL + endpoint, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        logging.error(f"Error fetching klines for {symbol} ({interval}): {e}")
        return []

# Fetch open interest data with rate limiting
@sleep_and_retry
@limits(calls=CALLS_PER_MINUTE, period=PERIOD)
def get_open_interest(symbol: str, period: str, start_time: int = None, end_time: int = None, limit: int = 500) -> List:
    endpoint = "/futures/data/openInterestHist"
    params = {
        "symbol": symbol.upper(),
        "period": period,
        "limit": min(limit, 500)  # API max limit is 500
    }
    if start_time:
        params["startTime"] = start_time
    if end_time:
        params["endTime"] = end_time
    try:
        response = requests.get(BASE_URL + endpoint, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        logging.error(f"Error fetching open interest for {symbol} ({period}): {e}")
        return []

# Save kline data to MySQL and optionally send to HTTP endpoint
def save_kline(data, conn, table_name, comment, http_endpoint, db_name, timeframe, is_historical=False):
    with conn.cursor() as cursor:
        k = data['k'] if 'k' in data else data
        open_time = k['t'] if 'k' in data else k[0]
        values = (
            open_time,
            float(k['o'] if 'k' in data else k[1]),
            float(k['h'] if 'k' in data else k[2]),
            float(k['l'] if 'k' in data else k[3]),
            float(k['c'] if 'k' in data else k[4]),
            float(k['v'] if 'k' in data else k[5]),
            k['T'] if 'k' in data else k[6],
            float(k['q'] if 'k' in data else k[7]),
            k['n'] if 'k' in data else k[8],
            float(k['V'] if 'k' in data else k[9]),
            float(k['Q'] if 'k' in data else k[10]),
            0.0
        )
        try:
            cursor.execute(f'''
                INSERT INTO {table_name} (
                    open_time, `open`, high, low, `close`, volume, close_time,
                    quote_asset_volume, number_of_trades, taker_buy_base_asset_volume,
                    taker_buy_quote_asset_volume, `ignore`
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    `open` = VALUES(`open`),
                    high = VALUES(high),
                    low = VALUES(low),
                    `close` = VALUES(`close`),
                    volume = VALUES(volume),
                    close_time = VALUES(close_time),
                    quote_asset_volume = VALUES(quote_asset_volume),
                    number_of_trades = VALUES(number_of_trades),
                    taker_buy_base_asset_volume = VALUES(taker_buy_base_asset_volume),
                    taker_buy_quote_asset_volume = VALUES(taker_buy_quote_asset_volume),
                    `ignore` = VALUES(`ignore`)
            ''', values)
            conn.commit()
            if http_endpoint and not is_historical:
                try:
                    oi_table_name = f"open_interest_{timeframe}_{comment.replace(' ', '_').lower()}"
                    payload = {
                        "symbol": k['s'] if 'k' in data else data['symbol'],
                        "interval": k['i'] if 'k' in data else data['interval'],
                        "epoch_time": open_time,
                        "comment": comment if comment else TIMEFRAME_DEFAULT_COMMENT_MAP.get(k['i'] if 'k' in data else data['interval'], "default"),
                        "db_name": db_name,
                        "table_name": table_name,
                        "oi_table_name": oi_table_name
                    }
                    response = requests.post(http_endpoint, json=payload, timeout=5)
                    response.raise_for_status()
                    logging.info(f"HTTP request sent for {payload['symbol']} ({payload['interval']}, {payload['comment']}, oi_table: {payload['oi_table_name']}): {response.status_code}")
                except requests.RequestException as e:
                    logging.error(f"HTTP request failed for {payload['symbol']} ({payload['interval']}, {payload['comment']}, oi_table: {payload['oi_table_name']}): {e}")
        except pymysql.Error as e:
            logging.error(f"MySQL error saving kline to {table_name}: {e}")
            conn.rollback()

# Save open interest data to MySQL
def save_open_interest(data_list, conn, db_name, timeframe, comment):
    if not data_list:
        return
    with conn.cursor() as cursor:
        oi_table_name = f"open_interest_{timeframe}_{comment.replace(' ', '_').lower()}"
        try:
            values_list = [
                (
                    data['symbol'],
                    float(data['sumOpenInterest']),
                    float(data['sumOpenInterestValue']),
                    float(data['CMCCirculatingSupply']) if 'CMCCirculatingSupply' in data else 0.0,
                    data['timestamp'],
                    timeframe
                ) for data in data_list
            ]
            cursor.executemany(f'''
                INSERT INTO {oi_table_name} (
                    symbol, sum_open_interest, sum_open_interest_value,
                    circulating_supply, timestamp, timeframe
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    sum_open_interest = VALUES(sum_open_interest),
                    sum_open_interest_value = VALUES(sum_open_interest_value),
                    circulating_supply = VALUES(circulating_supply)
            ''', values_list)
            conn.commit()
            logging.info(f"Inserted {cursor.rowcount} open interest records into {db_name}.{oi_table_name}")
        except pymysql.Error as e:
            logging.error(f"MySQL error saving open interest to {db_name}.{oi_table_name}: {e}")
            conn.rollback()

# Save liquidation data to MySQL
def save_liquidation(data_list, conn, db_name):
    if not data_list:
        return
    with conn.cursor() as cursor:
        try:
            values_list = [
                (
                    o['o']['s'],
                    o['o']['S'],
                    o['o']['o'],
                    o['o']['f'],
                    float(o['o']['q']),
                    float(o['o']['p']),
                    float(o['o']['ap']),
                    o['o']['X'],
                    float(o['o']['l']),
                    float(o['o']['z']),
                    o['o']['T'],
                    o['E']
                ) for o in data_list
            ]
            cursor.executemany('''
                INSERT INTO liquidations (
                    symbol, side, order_type, time_in_force,
                    quantity, price, average_price, order_status,
                    last_filled_quantity, filled_accumulated_quantity,
                    time, event_time
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    side = VALUES(side),
                    order_type = VALUES(order_type),
                    time_in_force = VALUES(time_in_force),
                    quantity = VALUES(quantity),
                    price = VALUES(price),
                    average_price = VALUES(average_price),
                    order_status = VALUES(order_status),
                    last_filled_quantity = VALUES(last_filled_quantity),
                    filled_accumulated_quantity = VALUES(filled_accumulated_quantity),
                    event_time = VALUES(event_time)
            ''', values_list)
            conn.commit()
            logging.info(f"Inserted {cursor.rowcount} liquidation records into {db_name}")
        except pymysql.Error as e:
            logging.error(f"MySQL error saving liquidations to {db_name}: {e}")
            conn.rollback()

# Save trade data to MySQL
def save_trade(data_list, conn, db_name):
    if not data_list:
        return
    with conn.cursor() as cursor:
        try:
            cursor.executemany(f'''
                INSERT INTO {CONFIG["database"]["trade_table"]} (
                    symbol, price, quantity, is_buyer_maker, time, event_time
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON DUPLICATE KEY UPDATE
                    price = VALUES(price),
                    quantity = VALUES(quantity),
                    is_buyer_maker = VALUES(is_buyer_maker),
                    event_time = VALUES(event_time)
            ''', data_list)
            conn.commit()
            logging.info(f"Inserted {cursor.rowcount} aggregated trade records into {db_name}")
        except pymysql.Error as e:
            logging.error(f"MySQL error saving trades to {db_name}: {e}")
            conn.rollback()

# Process liquidation queue
def process_liquidation_queue(db_name):
    logging.info(f"Starting liquidation queue processor for {db_name} on thread {threading.current_thread().name}")
    while not shutdown_event.is_set():
        conn = _db_pool[db_name].connection()
        try:
            batch = []
            start_time = time.time()
            while time.time() - start_time < LIQUIDATION_BATCH_INTERVAL and len(batch) < BATCH_SIZE_LIMIT and not shutdown_event.is_set():
                try:
                    data = liquidation_queue.get_nowait()
                    batch.append(data)
                    liquidation_queue.task_done()
                    logging.debug(f"Current liquidation queue size for {db_name}: {liquidation_queue.qsize()}")
                except queue.Empty:
                    time.sleep(0.1)
                    continue
            if batch:
                save_liquidation(batch, conn, db_name)
                logging.info(f"Saved {len(batch)} liquidation orders for {db_name}")
            if time.time() - start_time > HEALTH_CHECK_INTERVAL:
                logging.warning(f"No liquidation data received for {db_name} in last {HEALTH_CHECK_INTERVAL/60} minutes")
            time.sleep(0.1)
        except Exception as e:
            logging.error(f"Error processing liquidation batch for {db_name}: {e}")
            time.sleep(1)
        finally:
            conn.close()
    logging.info(f"Shutting down liquidation queue processor for {db_name}")

# Process trade queue
def process_trade_queue(db_name):
    logging.info(f"Starting trade queue processor for {db_name} on thread {threading.current_thread().name}")
    last_process_time = time.time()
    while not shutdown_event.is_set():
        conn = _db_pool[db_name].connection()
        try:
            batch = []
            start_time = time.time()
            while time.time() - start_time < TRADE_BATCH_INTERVAL and len(batch) < BATCH_SIZE_LIMIT and not shutdown_event.is_set():
                try:
                    data = trade_queue.get_nowait()
                    batch.append(data)
                    trade_queue.task_done()
                    logging.debug(f"Current trade queue size for {db_name}: {trade_queue.qsize()}")
                except queue.Empty:
                    time.sleep(0.1)
                    continue
            if batch:
                aggregates = defaultdict(lambda: {
                    'quantity': 0,
                    'time': None,
                    'event_time': None
                })
                used_times = set()
                for trade in batch:
                    symbol = trade['s']
                    price = float(trade['p'])
                    quantity = float(trade['q'])
                    is_buyer_maker = int(trade['m'])
                    trade_time = trade['T']
                    event_time = trade['E']
                    key = (symbol, price, is_buyer_maker)
                    agg = aggregates[key]
                    agg['quantity'] += quantity
                    if agg['time'] is None:
                        while trade_time in used_times:
                            trade_time += 1
                        used_times.add(trade_time)
                        agg['time'] = trade_time
                        agg['event_time'] = event_time
                values_list = [
                    (
                        symbol,
                        price,
                        agg['quantity'],
                        is_buyer_maker,
                        agg['time'],
                        agg['event_time']
                    )
                    for (symbol, price, is_buyer_maker), agg in aggregates.items()
                ]
                save_trade(values_list, conn, db_name)
                logging.info(f"Saved {len(values_list)} aggregated trades for {db_name}")
                last_process_time = time.time()
            if time.time() - last_process_time > CONFIG["trade_timeout"]:
                logging.error(f"No trade data processed for {db_name} in {CONFIG['trade_timeout']} seconds. Queue size: {trade_queue.qsize()}. Shutting down.")
                shutdown_event.set()
                return
            if time.time() - start_time > HEALTH_CHECK_INTERVAL:
                logging.warning(f"No trade data received for {db_name} in last {HEALTH_CHECK_INTERVAL/60} minutes")
            time.sleep(0.1)
        except Exception as e:
            logging.error(f"Error processing trade batch for {db_name}: {e}")
            time.sleep(1)
        finally:
            conn.close()
    logging.info(f"Shutting down trade queue processor for {db_name}")

# Monitor WebSocket activity
def monitor_websocket_activity():
    logging.info(f"Starting WebSocket activity monitor on thread {threading.current_thread().name}")
    while not shutdown_event.is_set():
        current_time = time.time()
        logging.debug(f"Checking WebSocket activity: kline={last_kline_message_time}, trade={last_trade_message_time}")
        for (symbol, timeframe), last_time in list(last_kline_message_time.items()):
            time_diff = current_time - last_time
            logging.debug(f"Kline {symbol} ({timeframe}): {time_diff:.2f}s since last message")
            if time_diff > CONFIG["kline_timeout"]:
                logging.error(f"No kline WebSocket messages for {symbol} ({timeframe}) in {CONFIG['kline_timeout']} seconds. Shutting down.")
                shutdown_event.set()
                return
        for symbol, last_time in list(last_trade_message_time.items()):
            time_diff = current_time - last_time
            logging.debug(f"Trade {symbol}: {time_diff:.2f}s since last message")
            if time_diff > CONFIG["trade_timeout"]:
                logging.error(f"No trade WebSocket messages for {symbol} in {CONFIG['trade_timeout']} seconds. Shutting down.")
                shutdown_event.set()
                return
        time.sleep(1)
    logging.info("Shutting down WebSocket activity monitor")

# Fetch open interest for the last closed candlestick
def fetch_latest_open_interest(symbol, timeframe, db_name, open_time, comment):
    if shutdown_event.is_set():
        return
    conn = _db_pool[db_name].connection()
    try:
        timeframe_ms = timeframe_to_ms(timeframe)
        start_time = open_time - (open_time % timeframe_ms)
        end_time = start_time + timeframe_ms - 1
        logging.debug(f"Fetching open interest for {symbol} ({timeframe}) from {start_time} to {end_time}")
        data = get_open_interest(symbol, timeframe, start_time=start_time, end_time=end_time, limit=1)
        if not data:
            logging.warning(f"No open interest data for {symbol} ({timeframe}) at {datetime.datetime.fromtimestamp(open_time/1000)}, retrying with previous timeframe")
            start_time -= timeframe_ms
            end_time = start_time + timeframe_ms - 1
            data = get_open_interest(symbol, timeframe, start_time=start_time, end_time=end_time, limit=1)
        if data:
            save_open_interest(data, conn, db_name, timeframe, comment)
            logging.info(f"Fetched and saved open interest for {symbol} ({timeframe}) at {datetime.datetime.fromtimestamp(data[0]['timestamp']/1000)}")
        else:
            logging.warning(f"No open interest data available for {symbol} ({timeframe}) at {datetime.datetime.fromtimestamp(open_time/1000)} after retry")
    except Exception as e:
        logging.error(f"Error fetching latest open interest for {symbol} ({timeframe}): {e}")
    finally:
        conn.close()

# Clean up old liquidation, trade, and open interest records
def cleanup_old_data(db_name):
    logging.info(f"Starting cleanup thread for {db_name} on thread {threading.current_thread().name}")
    while not shutdown_event.is_set():
        conn = _db_pool[db_name].connection()
        try:
            with conn.cursor() as cursor:
                cutoff_time = int((time.time() - RETENTION_DAYS * 24 * 60 * 60) * 1000)
                cursor.execute('DELETE FROM liquidations WHERE time < %s', (cutoff_time,))
                deleted_liquidation_count = cursor.rowcount
                cursor.execute(f'DELETE FROM {CONFIG["database"]["trade_table"]} WHERE time < %s', (cutoff_time,))
                deleted_trade_count = cursor.rowcount
                for interval_config in CONFIG["intervals"]:
                    timeframe = interval_config["timeframe"]
                    comment = interval_config.get("comment", TIMEFRAME_DEFAULT_COMMENT_MAP.get(timeframe, "default"))
                    oi_table_name = f"open_interest_{timeframe}_{comment.replace(' ', '_').lower()}"
                    cursor.execute(f'DELETE FROM {oi_table_name} WHERE timestamp < %s', (cutoff_time,))
                    deleted_open_interest_count = cursor.rowcount
                    logging.info(f"Cleaned up {deleted_open_interest_count} old open interest records from {db_name}.{oi_table_name}")
                conn.commit()
                logging.info(f"Cleaned up {deleted_liquidation_count} old liquidation records, "
                             f"{deleted_trade_count} old trade records from {db_name}")
        except pymysql.Error as e:
            logging.error(f"Error during data cleanup for {db_name}: {e}")
            conn.rollback()
        finally:
            conn.close()
        time.sleep(CLEANUP_INTERVAL)
    logging.info(f"Shutting down cleanup for {db_name}")

# Download historical klines
def download_historical_klines(symbol: str, timeframe: str, comment: str, days: int, db_name: str, table_name: str, http_endpoint: str):
    if shutdown_event.is_set():
        return
    logging.info(f"Fetching historical {timeframe} klines for {symbol}...")
    conn = _db_pool[db_name].connection()
    try:
        latest_open_time = get_latest_open_time(db_name, table_name)
        end_time = int(time.time() * 1000)
        start_time = max(latest_open_time + 1, end_time - (days * 24 * 60 * 60 * 1000))
        batch_limit = 1000
        current_time = start_time
        while current_time < end_time and not shutdown_event.is_set():
            klines = get_klines(symbol, timeframe, current_time, batch_limit)
            if not klines:
                logging.info(f"No more historical data for {symbol} ({timeframe})")
                break
            for kline in klines:
                data = {
                    'symbol': symbol,
                    'interval': timeframe,
                    0: kline[0], 1: kline[1], 2: kline[2], 3: kline[3], 4: kline[4],
                    5: kline[5], 6: kline[6], 7: kline[7], 8: kline[8], 9: kline[9],
                    10: kline[10], 11: kline[11]
                }
                save_kline(data, conn, table_name, comment, http_endpoint, db_name, timeframe, is_historical=True)
            current_time = klines[-1][6] + 1
            progress = min(100, (current_time - start_time) / (end_time - start_time) * 100)
            logging.info(f"Progress for {symbol} ({timeframe}, {comment}): {progress:.2f}%")
            time.sleep(0.1)
        logging.info(f"Historical data fetch complete for {symbol} ({timeframe})")
    finally:
        conn.close()

# Download historical open interest
def download_historical_open_interest(symbol: str, timeframe: str, days: int, db_name: str, comment: str):
    if shutdown_event.is_set():
        return
    logging.info(f"Fetching historical {timeframe} open interest for {symbol}...")
    conn = _db_pool[db_name].connection()
    try:
        latest_timestamp = get_latest_open_interest_timestamp(db_name, symbol, timeframe, comment)
        end_time = int(time.time() * 1000)
        start_time = end_time - (days * 24 * 60 * 60 * 1000)
        if latest_timestamp > 0:
            start_time = max(latest_timestamp + 1, start_time)
        batch_limit = 500
        current_time = start_time
        max_iterations = 1000
        iteration_count = 0
        last_fetched_timestamp = None
        timeframe_ms = timeframe_to_ms(timeframe)
        while current_time < end_time and iteration_count < max_iterations and not shutdown_event.is_set():
            logging.debug(f"Fetching open interest for {symbol} ({timeframe}) from {current_time} to {end_time}")
            data = get_open_interest(symbol, timeframe, start_time=current_time, end_time=end_time, limit=batch_limit)
            logging.debug(f"API response for open interest ({symbol}, {timeframe}): {len(data)} records")
            if not data:
                logging.info(f"No more historical open interest data for {symbol} ({timeframe})")
                break
            if len(data) < batch_limit:
                logging.info(f"Received {len(data)} records for {symbol} ({timeframe}), expected up to {batch_limit}")
            save_open_interest(data, conn, db_name, timeframe, comment)
            if data:
                new_timestamp = int(data[-1]['timestamp'])
                if last_fetched_timestamp == new_timestamp:
                    logging.info(f"Reached most recent open interest data for {symbol} ({timeframe}) at timestamp {new_timestamp}")
                    break
                last_fetched_timestamp = new_timestamp
                current_time = new_timestamp + 1
                if end_time - current_time < timeframe_ms:
                    logging.info(f"Current time {current_time} is close to end time {end_time}, stopping fetch for {symbol} ({timeframe})")
                    break
            else:
                current_time += timeframe_ms
            progress = min(100, (current_time - start_time) / (end_time - start_time) * 100)
            logging.info(f"Progress for {symbol} ({timeframe} open interest): {progress:.2f}%")
            time.sleep(0.1)
            iteration_count += 1
        if iteration_count >= max_iterations:
            logging.error(f"Reached maximum iterations ({max_iterations}) for {symbol} ({timeframe})")
        logging.info(f"Historical open interest fetch complete for {symbol} ({timeframe})")
    finally:
        conn.close()

# WebSocket event handlers
def on_kline_message(ws, message, db_name, table_name, comment, http_endpoint):
    if shutdown_event.is_set():
        return
    global last_kline_message_time
    try:
        data = json.loads(message)
        key = (ws.symbol, ws.interval)
        last_kline_message_time[key] = time.time()
        if data['e'] == 'kline' and data['k']['x']:
            conn = _db_pool[db_name].connection()
            try:
                save_kline(data, conn, table_name, comment, http_endpoint, db_name, data['k']['i'])
                fetch_latest_open_interest(data['k']['s'], data['k']['i'], db_name, data['k']['t'], comment)
                logging.info(f"Saved closed kline and fetched open interest for {data['k']['s']} ({data['k']['i']}, {comment}) at {datetime.datetime.fromtimestamp(data['k']['t']/1000)}")
            finally:
                conn.close()
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse kline message for {ws.symbol} ({ws.interval}): {e}, raw message: {message}")
    except Exception as e:
        logging.error(f"Error processing kline message for {ws.symbol} ({ws.interval}): {e}, raw message: {message}")

def on_liquidation_message(ws, message, db_name):
    if shutdown_event.is_set():
        return
    logging.debug(f"Raw liquidation message received for {ws.symbol}: {message}")
    try:
        data = json.loads(message)
        if not isinstance(data, dict):
            logging.debug(f"Non-dict liquidation message for {ws.symbol}: {data}")
            return
        if 'e' not in data:
            logging.debug(f"Liquidation message missing 'e' key for {ws.symbol}: {data}")
            return
        if data['e'] != 'forceOrder':
            logging.debug(f"Non-forceOrder liquidation message for {ws.symbol}: {data}")
            return
        if 'o' not in data:
            logging.debug(f"Liquidation message missing 'o' key for {ws.symbol}: {data}")
            return
        quantity = float(data['o']['q'])
        logging.info(f"Liquidation event received for {data['o']['s']}: side={data['o']['S']}, quantity={quantity}, time={datetime.datetime.fromtimestamp(data['o']['T']/1000)}")
        if quantity > LARGE_LIQUIDATION_THRESHOLD:
            logging.warning(f"Large liquidation detected for {data['o']['s']}: quantity={quantity}, side={data['o']['S']}, time={datetime.datetime.fromtimestamp(data['o']['T']/1000)}")
        liquidation_queue.put(data)
        logging.info(f"Queued liquidation order for {data['o']['s']} at {datetime.datetime.fromtimestamp(data['o']['T']/1000)}")
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse liquidation message for {ws.symbol}: {e}, raw message: {message}")
    except KeyError as e:
        logging.error(f"KeyError in liquidation message for {ws.symbol}: {e}, raw message: {message}")
    except Exception as e:
        logging.error(f"Error queuing liquidation message for {ws.symbol}: {e}, raw message: {message}")

def on_aggtrade_message(ws, message):
    if shutdown_event.is_set():
        return
    global last_trade_message_time
    logging.debug(f"Raw trade message for {ws.symbol}: {message}")
    try:
        data = json.loads(message)
        if data.get('e') == 'aggTrade':
            last_trade_message_time[ws.symbol] = time.time()
            trade_queue.put(data)
            logging.debug(f"Queued trade for {data['s']} at {datetime.datetime.fromtimestamp(data['T']/1000)}")
        else:
            logging.debug(f"Non-trade message received for {ws.symbol}: {data}")
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse trade message for {ws.symbol}: {e}, raw message: {message}")
    except Exception as e:
        logging.error(f"Error queuing trade message for {ws.symbol}: {e}, raw message: {message}")

def on_error(ws, error):
    if shutdown_event.is_set():
        return
    logging.error(f"WebSocket error for {ws.symbol} ({getattr(ws, 'interval', 'liquidation or trade')}, {ws.comment}): {error}")
    logging.debug(f"Error details: {type(error).__name__}, {str(error)}")

def on_close(ws, close_status_code, close_msg):
    if shutdown_event.is_set():
        return
    logging.warning(f"WebSocket closed for {ws.symbol} ({getattr(ws, 'interval', 'liquidation or trade')}, {ws.comment}): "
                   f"Status={close_status_code}, Message={close_msg}")
    logging.debug(f"WebSocket state: Connected={(ws.sock.connected if ws.sock else False)}")

def on_open(ws):
    if shutdown_event.is_set():
        return
    logging.info(f"WebSocket connection opened for {ws.symbol} ({getattr(ws, 'interval', 'liquidation or trade')}, {ws.comment})")

# Start WebSocket connections
def start_kline_websocket(symbol, interval, comment, db_name, table_name, http_endpoint):
    logging.info(f"Starting kline WebSocket for {symbol} ({interval}, {comment}) on thread {threading.current_thread().name}")
    websocket_url = WEBSOCKET_URL.format(symbol.lower(), interval)
    ws = websocket.WebSocketApp(
        websocket_url,
        on_message=lambda ws, msg: on_kline_message(ws, msg, db_name, table_name, comment, http_endpoint),
        on_error=on_error,
        on_close=on_close,
        on_open=on_open
    )
    ws.symbol = symbol
    ws.interval = interval
    ws.comment = comment
    @backoff.on_exception(backoff.expo, Exception, max_tries=10, max_time=300)
    def run_websocket():
        logging.info(f"Running WebSocket for {symbol} ({interval}, {comment})")
        ws.run_forever(ping_interval=10, ping_timeout=5)
    while not shutdown_event.is_set():
        try:
            run_websocket()
            logging.info(f"WebSocket for {symbol} ({interval}, {comment}) exited, attempting to reconnect...")
            time.sleep(5)
        except Exception as e:
            logging.error(f"WebSocket critical error for {symbol} ({interval}, {comment}): {e}")
            if not shutdown_event.is_set():
                logging.info(f"Attempting to reconnect WebSocket for {symbol} ({interval}, {comment})")
                time.sleep(5)
    logging.info(f"Shutting down WebSocket for {symbol} ({interval}, {comment})")

def start_liquidation_websocket(symbol, db_name):
    logging.info(f"Starting liquidation WebSocket for {symbol} on thread {threading.current_thread().name}")
    websocket_url = LIQUIDATION_WEBSOCKET_URL.format(symbol.lower())
    ws = websocket.WebSocketApp(
        websocket_url,
        on_message=lambda ws, msg: on_liquidation_message(ws, msg, db_name),
        on_error=on_error,
        on_close=on_close,
        on_open=on_open
    )
    ws.symbol = symbol
    ws.comment = "liquidation"
    @backoff.on_exception(backoff.expo, Exception, max_tries=10, max_time=300)
    def run_websocket():
        logging.info(f"Running WebSocket for {symbol} (liquidation)")
        ws.run_forever(ping_interval=10, ping_timeout=5)
    while not shutdown_event.is_set():
        try:
            run_websocket()
            logging.info(f"WebSocket for {symbol} (liquidation) exited, attempting to reconnect...")
            time.sleep(5)
        except Exception as e:
            logging.error(f"WebSocket critical error for {symbol} (liquidation): {e}")
            if not shutdown_event.is_set():
                logging.info(f"Attempting to reconnect WebSocket for {symbol} (liquidation)")
                time.sleep(5)
    logging.info(f"Shutting down WebSocket for {symbol} (liquidation)")

def start_aggtrade_websocket(symbol, db_name):
    logging.info(f"Starting trade WebSocket for {symbol} on thread {threading.current_thread().name}")
    websocket_url = AGGTRADE_WEBSOCKET_URL.format(symbol.lower())
    ws = websocket.WebSocketApp(
        websocket_url,
        on_message=on_aggtrade_message,
        on_error=on_error,
        on_close=on_close,
        on_open=on_open
    )
    ws.symbol = symbol
    ws.comment = "trade"
    @backoff.on_exception(backoff.expo, Exception, max_tries=10, max_time=300)
    def run_websocket():
        logging.info(f"Running WebSocket for {symbol} (trade)")
        ws.run_forever(ping_interval=10, ping_timeout=5)
    while not shutdown_event.is_set():
        try:
            run_websocket()
            logging.info(f"WebSocket for {symbol} (trade) exited, attempting to reconnect...")
            time.sleep(5)
        except Exception as e:
            logging.error(f"WebSocket critical error for {symbol} (trade): {e}")
            if not shutdown_event.is_set():
                logging.info(f"Attempting to reconnect WebSocket for {symbol} (trade)")
                time.sleep(5)
    logging.info(f"Shutting down WebSocket for {symbol} (trade)")

# Main function
def main():
    validate_intervals()
    table_prefix = CONFIG["database"]["table_prefix"]
    db_prefix = CONFIG["database"]["prefix"]
    http_endpoint = CONFIG["http_endpoint"]
    days = CONFIG["historical_days"]
    for symbol in CONFIG["symbols"]:
        db_name = f"{db_prefix}{symbol.lower()}"
        init_db(db_name)
        for interval_config in CONFIG["intervals"]:
            timeframe = interval_config["timeframe"]
            comment = interval_config.get("comment", TIMEFRAME_DEFAULT_COMMENT_MAP.get(timeframe, "default"))
            table_name = f"{table_prefix}_{timeframe}_{comment.replace(' ', '_').lower()}"
            download_historical_klines(symbol, timeframe, comment, days, db_name, table_name, http_endpoint)
            download_historical_open_interest(symbol, timeframe, days, db_name, comment)
    threads = []
    for symbol in CONFIG["symbols"]:
        db_name = f"{db_prefix}{symbol.lower()}"
        for interval_config in CONFIG["intervals"]:
            timeframe = interval_config["timeframe"]
            comment = interval_config.get("comment", TIMEFRAME_DEFAULT_COMMENT_MAP.get(timeframe, "default"))
            table_name = f"{table_prefix}_{timeframe}_{comment.replace(' ', '_').lower()}"
            last_kline_message_time[(symbol, timeframe)] = time.time()
            thread = threading.Thread(
                target=start_kline_websocket,
                args=(symbol, timeframe, comment, db_name, table_name, http_endpoint),
                daemon=True
            )
            threads.append(thread)
            thread.start()
        last_trade_message_time[symbol] = time.time()
        thread = threading.Thread(
            target=start_liquidation_websocket,
            args=(symbol, db_name),
            daemon=True
        )
        threads.append(thread)
        thread.start()
        thread = threading.Thread(
            target=start_aggtrade_websocket,
            args=(symbol, db_name),
            daemon=True
        )
        threads.append(thread)
        thread.start()
        thread = threading.Thread(
            target=process_liquidation_queue,
            args=(db_name,),
            daemon=True
        )
        threads.append(thread)
        thread.start()
        thread = threading.Thread(
            target=process_trade_queue,
            args=(db_name,),
            daemon=True
        )
        threads.append(thread)
        thread.start()
        thread = threading.Thread(
            target=cleanup_old_data,
            args=(db_name,),
            daemon=True
        )
        threads.append(thread)
        thread.start()
    thread = threading.Thread(
        target=monitor_websocket_activity,
        daemon=True
    )
    threads.append(thread)
    thread.start()
    try:
        while not shutdown_event.is_set():
            time.sleep(1)
        logging.info("Shutdown event triggered, closing database connections...")
        for db_name in _db_pool:
            _db_pool[db_name].close()
            logging.info(f"Closed database connection pool for {db_name}")
        logging.info("Exiting main program")
        sys.exit(1)
    except KeyboardInterrupt:
        logging.info("Received KeyboardInterrupt, shutting down...")
        shutdown_event.set()
        for db_name in _db_pool:
            _db_pool[db_name].close()
            logging.info(f"Closed database connection pool for {db_name}")
        sys.exit(0)

if __name__ == "__main__":
    main()
