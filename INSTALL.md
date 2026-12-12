# Telepites uj Ubuntu szerverre

```bash
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/weck02/ml-market-maker.git
cd ml-market-maker
chmod +x deploy/install_ubuntu.sh
./deploy/install_ubuntu.sh --service   # systemd szolgaltatas az L2 recorderhez
```

Szolgaltatas nelkul: `./deploy/install_ubuntu.sh` majd `.venv/bin/python main.py --mode record`.

Naplo: `journalctl -u mm-recorder -f`. Adatok: `data/*.parquet`.

Tanitas es backtest (par nap adat utan):

```bash
.venv/bin/python main.py --mode train
.venv/bin/python main.py --mode backtest
```

A repo nem tartalmaz kulcsokat. API-kulcsokat soha ne commitolj; hasznalj .env fajlt (.gitignore-ban).
