
import json
import os
import time

from prometheus_client import start_http_server, Gauge

JSON_FILE = os.getenv(
    "EXECUTION_TIMES_FILE",
    "/data/execution_times.json"
)

MODEL_DURATION = Gauge(
    "model_execution_duration_seconds",
    "Execution duration of each model",
    ["model"]
)

TOTAL_DURATION = Gauge(
    "orchestration_execution_duration_seconds",
    "Total orchestration execution duration"
)


def update_metrics():
    if not os.path.exists(JSON_FILE):
        print(f"[WAITING] File not found: {JSON_FILE}")
        return

    try:
        with open(JSON_FILE, "r", encoding="utf-8") as file:
            report = json.load(file)

        for model, values in report.get("models", {}).items():
            MODEL_DURATION.labels(model=model).set(
                values["duration_seconds"]
            )

        total = report.get("total_execution_time_seconds")

        if total is not None:
            TOTAL_DURATION.set(total)

        print("[SUCCESS] Metrics updated.")

    except (json.JSONDecodeError, KeyError, OSError) as error:
        print(f"[ERROR] {error}")


if __name__ == "__main__":
    start_http_server(8000)
    print("[INFO] Exporter running on port 8000")

    while True:
        update_metrics()
        time.sleep(5)
