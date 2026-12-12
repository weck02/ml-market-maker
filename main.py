import argparse
import asyncio

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["record", "train", "backtest"], required=True)
mode = p.parse_args().mode

if mode == "record":
    from feeds.l2_recorder import record
    asyncio.run(record())
elif mode == "train":
    from ml.train_lgbm import train
    train()
else:
    from research.walk_forward import run
    run()
