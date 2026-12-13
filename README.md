# PulseGuard

**Predictive maintenance for industrial equipment. Forecasts how many operating cycles a machine has left before failure, from live sensor data.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-model-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data-150458?style=flat-square&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

![PulseGuard screenshot](assets/screenshot.png)

**[▶ Watch the demo video](https://ahmedwalidbarakat.github.io/Portfolio-Ahmed/pulseguard-demo.mp4)**: the fleet status table, sensor trends, predicted vs. actual remaining life on a held-out machine, and a machine flagged for service.

## What it does

PulseGuard watches a fleet of machines' sensor readings (temperature, vibration, pressure) and predicts **Remaining Useful Life (RUL)**, meaning how many more operating cycles until failure, for each one. Instead of waiting for a breakdown or over-servicing on a fixed schedule, maintenance can be scheduled based on each machine's actual predicted wear.

This is the same class of problem behind real industrial predictive maintenance systems: organizations that operate expensive, safety-critical equipment at scale, such as power generation, manufacturing, aviation, or utilities, rely on exactly this kind of early-warning model to catch degrading equipment before it fails.

## Why synthetic data?

Real industrial sensor telemetry is almost always proprietary. Rather than faking that, PulseGuard ships a physics-inspired **synthetic run-to-failure simulator** ([simulate.py](simulate.py)): each machine's sensors drift and degrade non-linearly as it approaches end-of-life, with realistic noise, using the same run-to-failure structure used in real prognostics datasets (e.g. NASA's C-MAPSS benchmark), just self-contained and reproducible so anyone can clone this repo and get identical results, no dataset download or license required.

## How it works

1. **Simulation** ([simulate.py](simulate.py)): generates an 80-machine fleet, each run from healthy to failure over 120-300 cycles, with temperature, vibration, and pressure readings.
2. **Feature engineering + training** ([train.py](train.py)): computes rolling-window statistics per sensor, then trains a Gradient Boosting regressor to predict RUL. Evaluated on machines held out entirely from training (not just held-out timestamps), which is what makes the evaluation honest.
3. **Dashboard** ([app.py](app.py)): a Streamlit UI showing live fleet health status, per-unit sensor trends, and predicted-vs-actual RUL curves.

## Model performance

On machines never seen during training:

- **RMSE:** ~36 cycles
- **MAE:** ~24 cycles

(against a typical machine lifetime of 120-300 cycles). Predictions are noisiest early in a machine's life, when there's little to distinguish it from a healthy one, and sharpen considerably as it nears failure, which is exactly the behavior you want from a maintenance early-warning system.

## Tech stack

| Layer | Tool |
|---|---|
| Data | NumPy / Pandas (synthetic simulator) |
| Model | scikit-learn (Gradient Boosting) |
| UI | Streamlit |

## Setup

```bash
pip install -r requirements.txt
python simulate.py   # generate the synthetic sensor dataset
python train.py      # train the RUL model
streamlit run app.py # launch the dashboard
```

## Adapting this to real data

Swap [simulate.py](simulate.py)'s output for real sensor logs with the same shape (`unit_id`, `cycle`, sensor columns, and a `RUL` label if you have failure history) and the rest of the pipeline, feature engineering, training, dashboard, works unchanged.

## License

MIT. See [LICENSE](LICENSE).
