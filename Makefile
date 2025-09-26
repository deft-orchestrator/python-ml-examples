# Makefile untuk Python Machine Learning Examples Repository
# Provides convenient commands untuk development dan testing

.PHONY: help setup install clean test run-all run-classification run-regression run-clustering run-dimred run-anomaly format lint docs

# Default target
help:
	@echo "Python Machine Learning Examples - Available Commands:"
	@echo "=================================================="
	@echo "setup          - Initial setup (install deps, create dirs)"
	@echo "install        - Install dependencies only"
	@echo "clean          - Clean generated files and cache"
	@echo "test           - Run all tests"
	@echo "run-all        - Run all examples"
	@echo "run-classification - Run classification examples"
	@echo "run-regression     - Run regression examples"
	@echo "run-clustering     - Run clustering examples"
	@echo "run-dimred         - Run dimensionality reduction examples"
	@echo "run-anomaly        - Run anomaly detection examples"
	@echo "format         - Format code with black"
	@echo "lint           - Lint code with flake8"
	@echo "docs           - Generate documentation"
	@echo "jupyter        - Start Jupyter notebook server"
	@echo "requirements   - Generate requirements.txt"

# Setup everything
setup:
	@echo "🚀 Setting up repository..."
	python setup.py
	@echo "✅ Setup completed!"

# Install dependencies
install:
	@echo "📦 Installing dependencies..."
	pip install -r requirements.txt
	@echo "✅ Dependencies installed!"

# Clean generated files
clean:
	@echo "🧹 Cleaning up..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -name "*.png" -path "*/results/*" -delete
	find . -name "*.jpg" -path "*/results/*" -delete
	@echo "✅ Cleanup completed!"

# Run tests (if test files exist)
test:
	@echo "🧪 Running tests..."
	@if [ -d "tests" ]; then \
		python -m pytest tests/ -v; \
	else \
		echo "No tests directory found. Running syntax check..."; \
		python -m py_compile classification/*.py; \
		python -m py_compile regression/*.py; \
		python -m py_compile clustering/*.py; \
		python -m py_compile dimensionality_reduction/*.py; \
		python -m py_compile anomaly_detection/*.py; \
		echo "✅ Syntax check passed!"; \
	fi

# Run all examples
run-all: run-classification run-regression run-clustering run-dimred run-anomaly

# Run classification examples
run-classification:
	@echo "🍷 Running Classification Examples..."
	@echo "----------------------------------------"
	@if [ -f "classification/wine_classification.py" ]; then \
		echo "Running Wine Classification..."; \
		(cd classification && python wine_classification.py); \
	fi
	@if [ -f "classification/digit_classification.py" ]; then \
		echo "Running Digit Classification..."; \
		(cd classification && python digit_classification.py); \
	fi
	@echo "✅ Classification examples completed!"

# Run regression examples
run-regression:
	@echo "🏠 Running Regression Examples..."
	@echo "-----------------------------------"
	@if [ -f "regression/housing_regression.py" ]; then \
		echo "Running Housing Regression..."; \
		(cd regression && python housing_regression.py); \
	fi
	@echo "✅ Regression examples completed!"

# Run clustering examples
run-clustering:
	@echo "🌸 Running Clustering Examples..."
	@echo "----------------------------------"
	@if [ -f "clustering/iris_clustering.py" ]; then \
		echo "Running Iris Clustering..."; \
		(cd clustering && python iris_clustering.py); \
	fi
	@echo "✅ Clustering examples completed!"

# Run dimensionality reduction examples
run-dimred:
	@echo "📉 Running Dimensionality Reduction Examples..."
	@echo "-----------------------------------------------"
	@if [ -f "dimensionality_reduction/dimensionality_reduction.py" ]; then \
		echo "Running PCA & t-SNE..."; \
		(cd dimensionality_reduction && python dimensionality_reduction.py); \
	fi
	@echo "✅ Dimensionality reduction examples completed!"

# Run anomaly detection examples
run-anomaly:
	@echo "🚨 Running Anomaly Detection Examples..."
	@echo "----------------------------------------"
	@if [ -f "anomaly_detection/anomaly_detection.py" ]; then \
		echo "Running Isolation Forest & Multi-Method..."; \
		(cd anomaly_detection && python anomaly_detection.py); \
	fi
	@echo "✅ Anomaly detection examples completed!"

# Format code with black
format:
	@echo "🎨 Formatting code..."
	@if command -v black >/dev/null 2>&1; then \
		black --line-length 88 .; \
		echo "✅ Code formatted!"; \
	else \
		echo "❌ Black not installed. Install with: pip install black"; \
	fi

# Lint code with flake8
lint:
	@echo "🔍 Linting code..."
	@if command -v flake8 >/dev/null 2>&1; then \
		flake8 --max-line-length 88 --ignore E203,W503 .; \
		echo "✅ Linting completed!"; \
	else \
		echo "❌ Flake8 not installed. Install with: pip install flake8"; \
	fi

# Start Jupyter notebook
jupyter:
	@echo "📓 Starting Jupyter notebook server..."
	@if command -v jupyter >/dev/null 2>&1; then \
		jupyter notebook notebooks/; \
	else \
		echo "❌ Jupyter not installed. Install with: pip install jupyter"; \
	fi

# Generate documentation
docs:
	@echo "📚 Generating documentation..."
	@echo "Creating method comparison table..."
	@python -c "import pandas as pd; import os; methods = {'Method': ['Random Forest', 'SVM', 'Ridge Regression', 'K-Means', 'PCA', 'Isolation Forest'], 'Type': ['Classification', 'Classification', 'Regression', 'Clustering', 'Dim Reduction', 'Anomaly Detection'], 'Dataset': ['Wine', 'Digits', 'Housing', 'Iris', 'Digits', 'Synthetic'], 'Expected Performance': ['95-100%', '95-98%', 'R²: 0.6-0.7', 'ARI: 0.7-0.9', '90% var: ~25 comp', 'F1: 0.7-0.8'], 'Best For': ['Tabular data', 'High-dim data', 'Linear relationships', 'Spherical clusters', 'Visualization', 'Outlier detection']}; df = pd.DataFrame(methods); os.makedirs('docs', exist_ok=True); df.to_markdown('docs/method_comparison.md', index=False); print('✅ Method comparison table created: docs/method_comparison.md')"
	@echo "✅ Documentation generated!"

# Generate fresh requirements.txt from current environment
requirements:
	@echo "📋 Generating requirements.txt..."
	pip freeze | grep -E "(scikit-learn|pandas|numpy|matplotlib|seaborn|jupyter)" > requirements_generated.txt
	@echo "✅ Generated requirements_generated.txt"

# Quick demo - run one example from each category
demo:
	@echo "🎬 Running Quick Demo (one example from each category)..."
	@echo "========================================================="
	@echo "1/5 Classification Demo..."
	@(cd classification && python wine_classification.py > /dev/null 2>&1 && echo "✅ Classification OK" || echo "❌ Classification failed")
	
	@echo "2/5 Regression Demo..."
	@(cd regression && python housing_regression.py > /dev/null 2>&1 && echo "✅ Regression OK" || echo "❌ Regression failed")
	
	@echo "3/5 Clustering Demo..."
	@(cd clustering && python iris_clustering.py > /dev/null 2>&1 && echo "✅ Clustering OK" || echo "❌ Clustering failed")
	
	@echo "4/5 Dimensionality Reduction Demo..."
	@(cd dimensionality_reduction && python dimensionality_reduction.py > /dev/null 2>&1 && echo "✅ Dim Reduction OK" || echo "❌ Dim Reduction failed")
	
	@echo "5/5 Anomaly Detection Demo..."
	@(cd anomaly_detection && python anomaly_detection.py > /dev/null 2>&1 && echo "✅ Anomaly Detection OK" || echo "❌ Anomaly Detection failed")
	
	@echo "🎉 Demo completed!"

# Development helpers
dev-install:
	@echo "🔧 Installing development dependencies..."
	pip install black flake8 pytest jupyter ipykernel
	@echo "✅ Dev dependencies installed!"

# Create example run script
create-runner:
	@echo "#!/bin/bash" > run_examples.sh
	@echo "# Auto-generated script to run all examples" >> run_examples.sh
	@echo "echo '🚀 Running all ML examples...'" >> run_examples.sh
	@echo "make run-all" >> run_examples.sh
	@chmod +x run_examples.sh
	@echo "✅ Created run_examples.sh script"

# Check system compatibility.
check:
	@echo "🔍 System Compatibility Check..."
	@echo "================================"
	@python --version
	@echo "Python path: $$(which python)"
	@echo "Pip version: $$(pip --version)"
	@echo ""
	@echo "Required packages check:"
	@python -c "
import sys
packages = ['sklearn', 'pandas', 'numpy', 'matplotlib', 'seaborn']
for pkg in packages:
    try:
        __import__(pkg)
        print(f'✅ {pkg}')
    except ImportError:
        print(f'❌ {pkg} - Not installed')
"
	@echo "✅ Compatibility check completed!"

# Install specific example dependencies
install-classification:
	pip install scikit-learn pandas numpy matplotlib seaborn

install-regression:
	pip install scikit-learn pandas numpy matplotlib seaborn

install-clustering:
	pip install scikit-learn pandas numpy matplotlib seaborn

install-dimred:
	pip install scikit-learn pandas numpy matplotlib seaborn

install-anomaly:
	pip install scikit-learn pandas numpy matplotlib seaborn