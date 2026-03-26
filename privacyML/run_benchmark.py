"""Run CKKS baseline vs CKKS + Bloom Filter + Consistent Hashing benchmark."""

from src.benchmark import BenchmarkRunner, format_results


if __name__ == "__main__":
    print("Initializing benchmark (loading data, training models)...")
    runner = BenchmarkRunner()

    print(f"Test set: {len(runner.X_test)} samples, {runner.X_test.shape[1]} features")
    print(f"Classifier accuracy: {runner.clf.score(runner.X_test, runner.y_test):.4f}")
    print()

    results = runner.full_comparison(n_samples=30)
    print()
    print(format_results(results))
