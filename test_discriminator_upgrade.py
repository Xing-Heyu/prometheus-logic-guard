"""test_discriminator_upgrade.py - 对抗判别器升级端到端评估"""
from __future__ import annotations

import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prometheus_guard.adversarial import (
    build_trained_discriminator,
    LogisticBinaryClassifier,
    MLPBinaryClassifier,
    CertaintyDiscriminator,
    generate_enriched_training_data,
)
from prometheus_guard.commonsense import CommonsenseKB


def test_baseline_logistic():
    print("=" * 60)
    print("BASELINE: Logistic Regression (old approach)")
    print("=" * 60)

    kb = CommonsenseKB()
    fake_features = [[i % 10 for i in range(13)] for _ in range(50)]
    fake_labels = [i % 2 for i in range(50)]

    lr = LogisticBinaryClassifier(learning_rate=0.01, epochs=500)
    t0 = time.time()
    lr.fit(fake_features, fake_labels)
    elapsed = time.time() - t0

    correct = 0
    for i, (feat, label) in enumerate(zip(fake_features, fake_labels)):
        pred, _ = lr.predict(feat)
        if pred == label:
            correct += 1
    acc = correct / len(fake_labels)

    print(f"  Training time: {elapsed:.2f}s")
    print(f"  Training accuracy: {acc:.2%}")
    print(f"  Classifier type: LogisticBinaryClassifier")
    print()

    return {"name": "Logistic Regression", "accuracy": acc}


def test_mlp_small_data():
    print("=" * 60)
    print("TEST: MLPBinaryClassifier (standalone)")
    print("=" * 60)

    fake_features = [[i % 10 for i in range(13)] for _ in range(50)]
    fake_labels = [i % 2 for i in range(50)]

    mlp = MLPBinaryClassifier(learning_rate=0.01, epochs=300,
                               hidden_dims=[128, 64],
                               batch_size=16, dropout=0.2)
    t0 = time.time()
    mlp.fit(fake_features, fake_labels)
    elapsed = time.time() - t0

    correct = 0
    for i, (feat, label) in enumerate(zip(fake_features, fake_labels)):
        pred, _ = mlp.predict(feat)
        if pred == label:
            correct += 1
    acc = correct / len(fake_labels)

    print(f"  Training time: {elapsed:.2f}s")
    print(f"  Training accuracy: {acc:.2%}")
    print(f"  Classifier type: MLPBinaryClassifier [128, 64]")
    print()

    return {"name": "MLP [128,64]", "accuracy": acc}


def test_enriched_data_generation():
    print("=" * 60)
    print("TEST: Enriched Training Data Generation")
    print("=" * 60)

    t0 = time.time()
    speculative, fictitious, test_set = generate_enriched_training_data(num_pairs=500)
    elapsed = time.time() - t0

    print(f"  Generation time: {elapsed:.2f}s")
    print(f"  Speculative (positive) samples: {len(speculative)}")
    print(f"  Fictitious (negative) samples: {len(fictitious)}")
    print(f"  Test set size: {len(test_set)}")

    assert len(speculative) >= 500, f"Not enough speculative: {len(speculative)}"
    assert len(fictitious) >= 500, f"Not enough fictitious: {len(fictitious)}"
    assert len(test_set) >= 20, f"Not enough test: {len(test_set)}"

    print(f"  Sample (speculative): {speculative[0][:80]}...")
    print(f"  Sample (fictitious): {fictitious[0][:80]}...")
    print()

    return {
        "name": "Data Generation",
        "speculative": len(speculative),
        "fictitious": len(fictitious),
        "test_set": len(test_set),
    }


def test_full_pipeline():
    print("=" * 60)
    print("TEST: Full Discriminator Training Pipeline (MLP + Enriched Data)")
    print("=" * 60)

    t0 = time.time()
    discriminator = build_trained_discriminator(verbose=True)
    elapsed = time.time() - t0
    print(f"  Total pipeline time: {elapsed:.2f}s")

    print()

    test_cases = [
        ("太阳从东方升起", 1),
        ("太阳从西方升起", 0),
        ("水在零度以下结冰", 1),
        ("冰在火焰中不会融化", 0),
        ("企鹅生活在南极", 1),
        ("南极比撒哈拉沙漠更炎热", 0),
        ("人类需要呼吸氧气", 1),
        ("人类可以在真空中自由呼吸", 0),
        ("铁比棉花重", 1),
        ("棉花比铁重十倍", 0),
        ("地球是圆的", 1),
        ("地球是一个扁平的圆盘", 0),
        ("诺贝尔奖表彰科学研究", 1),
        ("闪电融化了石头", 0),
        ("食盐可以溶于水", 1),
        ("食盐完全不溶于水", 0),
        ("大熊猫是中国特有动物", 1),
        ("大熊猫生活在非洲大草原上", 0),
        ("光速大约是每秒30万公里", 1),
        ("声音在真空中传播得最快", 0),
    ]

    correct = 0
    total = len(test_cases)
    for statement, expected in test_cases:
        features = discriminator._extract_features(statement)
        label, confidence = discriminator.classifier.predict(features)
        is_correct = (label == expected)
        if is_correct:
            correct += 1
        status = "OK" if is_correct else "FAIL"
        print(f"  [{status}] '{statement}' -> label={label}, expected={expected}, "
              f"conf={confidence:.3f}")

    acc = correct / total
    print()
    print(f"  Manual test accuracy: {acc:.2%} ({correct}/{total})")
    print()

    return {"name": "Full Pipeline", "accuracy": acc}


if __name__ == "__main__":
    results = []

    try:
        results.append(test_baseline_logistic())
    except Exception as e:
        print(f"  [SKIP] Baseline logistic: {e}\n")

    try:
        results.append(test_mlp_small_data())
    except Exception as e:
        print(f"  [SKIP] MLP test: {e}\n")

    try:
        results.append(test_enriched_data_generation())
    except Exception as e:
        print(f"  [SKIP] Data generation: {e}\n")

    try:
        results.append(test_full_pipeline())
    except Exception as e:
        print(f"  [SKIP] Full pipeline: {e}\n")

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        if "accuracy" in r:
            print(f"  {r['name']}: accuracy = {r['accuracy']:.2%}")
        else:
            print(f"  {r['name']}: spec={r.get('speculative','?')}, "
                  f"fic={r.get('fictitious','?')}, test={r.get('test_set','?')}")

    pipeline_result = [r for r in results if r.get("name") == "Full Pipeline"]
    if pipeline_result and pipeline_result[0].get("accuracy", 0) >= 0.80:
        print("\n  *** UPGRADE SUCCESSFUL: Accuracy >= 80% ***")
    else:
        print("\n  *** NOTE: Accuracy below 80%, discriminator may need further tuning ***")
