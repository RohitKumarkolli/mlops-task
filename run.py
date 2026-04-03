"""
MLOps Batch Job - Rolling Mean Signal Pipeline
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MLOps batch signal pipeline")
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to YAML config file")
    parser.add_argument("--output",   required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path for log file")
    return parser.parse_args()


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


REQUIRED_CONFIG_KEYS = {"seed", "window", "version"}


def load_config(config_path: str, logger: logging.Logger) -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping")

    missing = REQUIRED_CONFIG_KEYS - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {sorted(missing)}")

    if not isinstance(cfg["seed"], int):
        raise TypeError(f"Config 'seed' must be an integer, got: {type(cfg['seed']).__name__}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise TypeError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise TypeError("Config 'version' must be a non-empty string")

    logger.info("Config loaded — seed=%d | window=%d | version=%s",
                cfg["seed"], cfg["window"], cfg["version"])
    return cfg


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    if df.empty:
        raise ValueError("Input CSV is empty (no rows)")

    if "close" not in df.columns:
        available = list(df.columns)
        raise ValueError(
            f"Required column 'close' not found. Available columns: {available}"
        )

    if df["close"].isna().all():
        raise ValueError("Column 'close' contains only NaN values")

    logger.info("Dataset loaded — rows=%d | columns=%s", len(df), list(df.columns))
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:

    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    valid_count = rolling_mean.notna().sum()
    logger.info(
        "Rolling mean computed — window=%d | valid_rows=%d | warm-up_rows=%d",
        window, valid_count, window - 1
    )
    return rolling_mean


def generate_signal(close: pd.Series, rolling_mean: pd.Series,
                    logger: logging.Logger) -> pd.Series:
    
    signal = pd.Series(np.nan, index=close.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)

    signal_valid = signal.dropna()
    logger.info(
        "Signal generated — valid_rows=%d | signal_1_count=%d | signal_0_count=%d",
        len(signal_valid),
        int((signal_valid == 1).sum()),
        int((signal_valid == 0).sum()),
    )
    return signal


def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Metrics written to %s", output_path)


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    start_time = time.perf_counter()
    logger.info("========== JOB START ==========")
    logger.info("Input: %s | Config: %s | Output: %s | Log: %s",
                args.input, args.config, args.output, args.log_file)

    version = "unknown"

    try:
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]

        np.random.seed(seed)
        logger.info("NumPy random seed set to %d", seed)

        df = load_dataset(args.input, logger)

        rolling_mean = compute_rolling_mean(df, window, logger)

        signal = generate_signal(df["close"], rolling_mean, logger)

        valid_signal = signal.dropna()
        rows_processed = len(valid_signal)
        signal_rate    = float(round(valid_signal.mean(), 4))
        elapsed_ms     = int((time.perf_counter() - start_time) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     elapsed_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics, logger)

        logger.info(
            "Metrics summary — rows_processed=%d | signal_rate=%.4f | latency_ms=%d",
            rows_processed, signal_rate, elapsed_ms
        )
        logger.info("========== JOB END | status=success ==========")

        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        logger.error("Pipeline failed: %s", exc, exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
            "latency_ms":    elapsed_ms,
        }
        write_metrics(args.output, error_metrics, logger)

        logger.info("========== JOB END | status=error ==========")
        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())