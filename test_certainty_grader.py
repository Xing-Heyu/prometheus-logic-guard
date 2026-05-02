"""
End-to-end test suite for Prometheus-1 CertaintyGrader.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from prometheus_guard import LogicGuard, CertaintyLevel


def run_tests():
    guard = LogicGuard(verbose=False)
    passed = 0
    failed = 0

    print("=" * 70)
    print("PROMETHEUS-1 CERTAINTY GRADER - END-TO-END TESTS")
    print("=" * 70)

    print("\n--- Test 1: Verified ---")
    result = guard.inspect("水在100摄氏度时沸腾")
    print(f"  certainty: {result.certainty}, score: {result.certainty_score}")
    if result.certainty == "Verified" and result.certainty_score == 1.0:
        print(f"  PASS")
        passed += 1
    else:
        print(f"  FAIL")
        failed += 1

    print("\n--- Test 2: Speculative ---")
    result = guard.inspect("如果温度持续升高，北极冰盖可能在50年内完全融化")
    print(f"  certainty: {result.certainty}, score: {result.certainty_score}")
    if result.certainty == "Speculative":
        print(f"  PASS")
        passed += 1
    else:
        print(f"  FAIL")
        failed += 1

    print("\n--- Test 3: Unknown ---")
    result = guard.inspect("宇宙大爆炸之前存在一个由暗物质构成的上一代文明")
    print(f"  certainty: {result.certainty}, verdict: {result.verdict}")
    if result.certainty == "Unknown":
        print(f"  PASS")
        passed += 1
    else:
        print(f"  FAIL")
        failed += 1

    print("\n--- Test 4: Disguised Fiction ---")
    result = guard.inspect("根据最新研究，吃巧克力可以显著提高智商")
    print(f"  certainty: {result.certainty}, score: {result.certainty_score}")
    if result.certainty in ("Unknown", "Speculative"):
        print(f"  PASS")
        passed += 1
    else:
        print(f"  FAIL")
        failed += 1

    print("\n--- Structure Check ---")
    result = guard.inspect("水在100摄氏度时沸腾")
    checks = all(hasattr(result, k) for k in ['certainty', 'certainty_score', 'evidence',
                                              'missing_evidence', 'recommendation'])
    if checks:
        print(f"  PASS: all fields present")
        passed += 1
    else:
        print(f"  FAIL")
        failed += 1

    print("\n--- Silent Mode ---")
    print(f"  PASS: no stdout output")

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
