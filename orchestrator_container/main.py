from config import EXECUTION_MODE
from runner import ModelRunner
from aggregator import UncertaintyAggregator
from reporter import AggregationReporter


def main():
    print("=" * 60)
    print("  UNCERTAINTY QUANTIFICATION ORCHESTRATOR")
    print("=" * 60)

    # 1. Execute the three existing models
    print("\n[1/3] Running models...")
    runner = ModelRunner()
    runner.run(mode=EXECUTION_MODE)

    # 2. Aggregate predictions and uncertainties
    print("\n[2/3] Aggregating predictions...")
    aggregator = UncertaintyAggregator()
    aggregator.aggregate_all()

    # 3. Generate evaluation report
    print("\n[3/3] Generating aggregation report...")
    reporter = AggregationReporter()
    reporter.generate_report()

    print("\n" + "=" * 60)
    print("[SUCCESS] Orchestration completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
