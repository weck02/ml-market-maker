from dataclasses import dataclass


@dataclass
class Config:
    binance_symbol: str = "btcusdt"
    binance_ws: str = "wss://fstream.binance.com/stream?streams={s}@depth20@100ms"
    lighter_ws: str = "wss://mainnet.zklighter.elliot.ai/stream"
    lighter_market_id: int = 1  # ellenorizd a Lighter market ID-t a BTC perphez
    data_dir: str = "data"
    snapshot_ms: int = 100
    levels: int = 10
    horizon_s: int = 30
    toxic_spread_frac: float = 0.5
    model_path: str = "ml/model_store/lgbm_{side}.txt"
    p_toxic_max: float = 0.5


CFG = Config()
