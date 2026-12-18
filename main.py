import argparse
import asyncio

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["record", "train", "backtest", "paper", "live"], required=True)
p.add_argument("--symbol", default="ETH")
args = p.parse_args()

if args.mode == "record":
    from feeds.l2_recorder import record
    asyncio.run(record())
elif args.mode == "train":
    from ml.train_lgbm import train
    train()
elif args.mode == "backtest":
    from research.walk_forward import run
    run()
elif args.mode == "paper":
    from live_bot import run_bot
    asyncio.run(run_bot(symbol=args.symbol, live=False))
else:
    from live_bot import run_bot
    asyncio.run(run_bot(symbol=args.symbol, live=True))
