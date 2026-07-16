import websocket
import json

SYMBOL = "btcusdt"
# Use the new '/market/ws/' endpoint structure required by Binance Futures
WS_URL = f"wss://fstream.binance.com/market/ws/{SYMBOL}@aggTrade"

def on_message(ws, message):
    try:
        data = json.loads(message)
        print(f"Trade Data: {data}")
    except json.JSONDecodeError:
        print(f"Raw Message: {message}")

def on_error(ws, error):
    print(f"WebSocket Error: {error}")

def on_close(ws, close_status_code, close_msg):
    print(f"WebSocket Closed: {close_status_code} - {close_msg}")

def on_open(ws):
    print(f"Successfully connected to {WS_URL}")
    print("Waiting for trades...\n" + "-"*40)

if __name__ == "__main__":
    print("Initializing WebSocket connection...")
    ws = websocket.WebSocketApp(
        WS_URL,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
        on_open=on_open
    )
    
    ws.run_forever(ping_interval=10, ping_timeout=5)