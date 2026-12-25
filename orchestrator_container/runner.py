
import os
import uuid
import time
import json
import docker

from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (
    MODELS,
    SEEDS,
    DATA_DIR,
    OUTPUT_DIR,
    MODEL_OUTPUTS
)


DATA_VOLUME = os.getenv("DATA_VOLUME", "uq_orchestrator_data")
OUTPUT_VOLUME = os.getenv("OUTPUT_VOLUME", "uq_orchestrator_outputs")


class ModelRunner:

    def __init__(self):
        self.client = docker.from_env()
        self.execution_times = {}

    def save_execution_times(self, total_duration=None, mode=None):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        report = {
            "execution_mode": mode,
            "models": self.execution_times,
            "total_execution_time_seconds": (
                round(total_duration, 3)
                if total_duration is not None else None
            )
        }

        report_path = os.path.join(
            OUTPUT_DIR,
            "execution_times.json"
        )

        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        print(f"\n[INFO] Execution times saved to {report_path}")

    def run_model(self, model_name, image):
        output_dir = MODEL_OUTPUTS[model_name]
        os.makedirs(output_dir, exist_ok=True)

        container_name = f"uq-{model_name}-{uuid.uuid4().hex[:8]}"

        print(f"\n[START] {model_name}")

        start_time = time.perf_counter()

        try:
            container = self.client.containers.run(
                image=image,
                name=container_name,
                command=[
                    "--data-dir", DATA_DIR,
                    "--output-dir", output_dir,
                    "--seeds", *map(str, SEEDS)
                ],
                volumes={
                    DATA_VOLUME: {
                        "bind": DATA_DIR,
                        "mode": "ro"
                    },
                    OUTPUT_VOLUME: {
                        "bind": OUTPUT_DIR,
                        "mode": "rw"
                    }
                },
                detach=True,
                auto_remove=False
            )

            try:
                result = container.wait()

                logs = container.logs().decode(
                    "utf-8", errors="replace"
                )

                print(logs)

                exit_code = result.get("StatusCode", -1)

                if exit_code != 0:
                    raise RuntimeError(
                        f"{model_name} failed with exit code {exit_code}"
                    )

                print(f"[SUCCESS] {model_name} completed.")

                return container.id

            finally:
                container.remove(force=True)

        finally:
            duration = time.perf_counter() - start_time

            self.execution_times[model_name] = {
                "duration_seconds": round(duration, 3),
                "duration_minutes": round(duration / 60, 3)
            }

            print(
                f"[TIME] {model_name}: "
                f"{duration:.2f} seconds "
                f"({duration / 60:.2f} minutes)"
            )

    def run_parallel(self):
        print("\n[MODE] Parallel execution")

        errors = []

        with ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
            futures = {
                executor.submit(self.run_model, name, image): name
                for name, image in MODELS.items()
            }

            for future in as_completed(futures):
                model_name = futures[future]

                try:
                    future.result()
                except Exception as error:
                    errors.append(f"{model_name}: {error}")
                    print(f"[ERROR] {model_name}: {error}")

        if errors:
            raise RuntimeError(
                "One or more models failed:\n" + "\n".join(errors)
            )

    def run_sequential(self):
        print("\n[MODE] Sequential execution")

        for model_name, image in MODELS.items():
            self.run_model(model_name, image)

    def run(self, mode="parallel"):
        total_start = time.perf_counter()

        try:
            if mode == "parallel":
                self.run_parallel()

            elif mode == "sequential":
                self.run_sequential()

            else:
                raise ValueError(
                    f"Unsupported execution mode: {mode}"
                )

        finally:
            total_duration = time.perf_counter() - total_start

            self.save_execution_times(
                total_duration=total_duration,
                mode=mode
            )

            print(
                f"\n[TOTAL TIME] "
                f"{total_duration:.2f} seconds "
                f"({total_duration / 60:.2f} minutes)"
            )
