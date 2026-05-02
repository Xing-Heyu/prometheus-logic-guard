from setuptools import setup, find_packages
import re

with open('prometheus_guard/__init__.py', 'r', encoding='utf-8') as f:
    version_match = re.search(r"__version__\s*=\s*['\"]([^'\"]*)['\"]", f.read())
    version = version_match.group(1) if version_match else '0.0.0'

with open('README.md', 'r', encoding='utf-8') as f:
    long_description = f.read()

setup(
    name="prometheus-logic-guard",
    version=version,
    description="A pluggable logic quality-control plugin for any text generation model",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Prometheus-1",
    url="https://github.com/Prometheus-1/prometheus-logic-guard",
    license="MIT",
    packages=find_packages(include=["prometheus_guard", "prometheus_guard.*"]),
    install_requires=[
        "numpy>=1.21.0,<3.0.0",
        "jieba>=0.42.1",
        "PyYAML>=6.0",
        "scikit-learn>=1.0.0,<2.1.0",
        "filelock>=3.9.0",
    ],
    extras_require={
        "full": [
            "sentence-transformers>=2.2.0,<4.0.0",
            "torch>=1.12.0,<3.0.0",
            "spacy>=3.4.0,<4.0.0",
            "peft>=0.4.0",
            "transformers>=4.25.0",
        ],
        "semantic": [
            "sentence-transformers>=2.2.0,<4.0.0",
            "torch>=1.12.0,<3.0.0",
        ],
        "spacy": [
            "spacy>=3.4.0,<4.0.0",
        ],
        "peft": [
            "peft>=0.4.0",
            "transformers>=4.25.0",
            "torch>=1.12.0,<3.0.0",
        ],
    },
    python_requires=">=3.8",
    package_data={
        "prometheus_guard": [
            "data/*.json",
            "data/*.yaml",
            "config.yaml",
            "py.typed",
        ],
    },
    entry_points={
        "console_scripts": [
            "prometheus-guard=prometheus_guard.guard:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
