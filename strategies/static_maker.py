class StaticMaker:
    def __init__(self, min_half_bps=3.0, vol_k=20.0, skew=3.0, max_pos=5.0):
        self.min_half_bps, self.vol_k, self.skew, self.max_pos = min_half_bps, vol_k, skew, max_pos

    def quote(self, row, pos):
        half = max(self.min_half_bps, self.vol_k * row["vol_100"]) / 1e4
        norm = max(-1.0, min(1.0, pos / self.max_pos))
        mid = row["mid"]
        bid = mid * (1 - half * max(0.0, 1 + self.skew * norm))
        ask = mid * (1 + half * max(0.0, 1 - self.skew * norm))
        return bid, ask
