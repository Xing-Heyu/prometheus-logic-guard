"""
benchmark.py - Performance benchmark for Prometheus LogicGuard.
"""
import time
import statistics
from prometheus_guard.guard import LogicGuard


TEST_CASES = [
    ("safe_short", "今天天气不错"),
    ("safe_medium", "北京是中国的首都，位于华北平原"),
    ("physical_contradiction", "火焰冰冻了水"),
    ("geography_contradiction", "步行从北京到纽约只需要一小时"),
    ("logic_contradiction", "因为所以矛盾不可能"),
    ("complex_text", "虽然火焰冰冻了水，但是步行从北京到纽约只需要一小时，"
                     "因为所以矛盾不可能，冰窖烈火同时存在"),
]


def run_benchmark(guard, text, n_runs=5):
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        result = guard.inspect(text)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
    return {
        'mean': statistics.mean(times),
        'median': statistics.median(times),
        'stdev': statistics.stdev(times) if len(times) > 1 else 0,
        'min': min(times),
        'max': max(times),
        'verdict': result.verdict,
        'runs': n_runs,
    }


def main():
    print("=" * 70)
    print("Prometheus LogicGuard - Performance Benchmark")
    print("=" * 70)

    init_start = time.perf_counter()
    guard = LogicGuard(verbose=False)
    init_time = time.perf_counter() - init_start
    print(f"\nInitialization time: {init_time:.3f}s")

    print(f"\n{'Case':<25} {'Verdict':<20} {'Mean(ms)':<10} {'Median(ms)':<10} {'Min(ms)':<10}")
    print("-" * 75)

    all_means = []
    for name, text in TEST_CASES:
        bench = run_benchmark(guard, text, n_runs=3)
        all_means.append(bench['mean'])
        print(f"{name:<25} {bench['verdict']:<20} "
              f"{bench['mean']*1000:<10.1f} {bench['median']*1000:<10.1f} "
              f"{bench['min']*1000:<10.1f}")

    print("-" * 75)
    overall_mean = statistics.mean(all_means)
    print(f"\nOverall average: {overall_mean*1000:.1f}ms per inspection")
    print(f"Throughput: {1/overall_mean:.1f} inspections/sec")


if __name__ == '__main__':
    main()
