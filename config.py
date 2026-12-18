from dataclasses import dataclass


@dataclass
class Config:
    symbols: tuple = ("SOL", "HYPE", "XRP", "SUI", "DOGE")
    binance_ws: str = "wss://fstream.binance.com/stream?streams="
    lighter_ws: str = "wss://mainnet.zklighter.elliot.ai/stream"
    lighter_rest: str = "https://mainnet.zklighter.elliot.ai/api/v1/orderBooks"
    data_dir: str = "data"
    snapshot_ms: int = 100
    levels: int = 10
    horizon_s: int = 30
    toxic_spread_frac: float = 0.5
    model_path: str = "ml/model_store/lgbm_{sym}_{side}.txt"
    p_toxic_max: float = 0.5


CFG = Config()
