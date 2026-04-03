# MLOps Batch Signal Pipeline

A minimal, reproducible MLOps-style batch job that computes a rolling-mean trading signal from OHLCV data.

---

## Project Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Job configuration (seed, window, version)
├── data.csv         # Input dataset (10,000 rows OHLCV)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md        # This file
```

---

## What It Does

| Step | Detail |
|------|--------|
| **Load config** | Parses `config.yaml`, validates `seed`, `window`, `version` |
| **Set seed** | Calls `numpy.random.seed(seed)` for full reproducibility |
| **Load data** | Reads CSV, validates `close` column exists and file is non-empty |
| **Rolling mean** | `close.rolling(window).mean()` — first `window-1` rows are NaN (warm-up), excluded from metrics |
| **Signal** | `1` if `close > rolling_mean`, else `0` |
| **Output** | Writes `metrics.json` (always) and `run.log` with structured entries |

---

## Local Run

### Prerequisites

```bash
python --version   # 3.9+
pip install -r requirements.txt
```

### Command

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

The final metrics JSON is printed to **stdout**; logs go to both `run.log` and **stderr**.

---

## Docker Build & Run

```bash
# Build
docker build -t mlops-task .

# Run (produces metrics.json and run.log inside the container, prints JSON to stdout)
docker run --rm mlops-task
```

To retrieve output files from the container:

```bash
# Run with a named container, then copy files out
docker run --name mlops-run mlops-task
docker cp mlops-run:/app/metrics.json ./metrics.json
docker cp mlops-run:/app/run.log      ./run.log
docker rm mlops-run
```

Exit code is **0** on success, **non-zero** on failure.

---

## Example Output

### `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 26,
  "seed": 42,
  "status": "success"
}
```

> **Note on `rows_processed`:** With `window=5`, the first 4 rows have no valid rolling mean (warm-up period) and are excluded. So `rows_processed = 10000 − 4 = 9996`.

### `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['open', 'high', 'low', 'volume']",
  "latency_ms": 8
}
```

---

## Configuration Reference

| Key | Type | Description |
|-----|------|-------------|
| `seed` | int | NumPy random seed for reproducibility |
| `window` | int | Rolling mean window size (must be ≥ 1) |
| `version` | str | Pipeline version tag, included in output |

---

## Reproducibility

All runs with the same `config.yaml` and `data.csv` produce **identical** `metrics.json` output. The seed controls NumPy's global random state; no randomness is used in the core signal computation (rolling mean is deterministic), so the seed primarily guards any downstream stochastic extensions.

---

## Error Handling

The pipeline handles and reports the following failures gracefully (writes error JSON, exits non-zero):

- Config file not found
- Missing required config keys (`seed`, `window`, `version`)
- Wrong config value types
- Input CSV not found
- Malformed / unparseable CSV
- Empty CSV file
- Missing `close` column