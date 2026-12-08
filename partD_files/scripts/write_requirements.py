"""Write requirements.txt with the exact versions installed in the environment you actually used.
Run from the repository root:  python scripts/write_requirements.py
"""
from importlib.metadata import version

PKGS = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "torch", "joblib", "transformers", "sentence-transformers", "chromadb", "langchain-text-splitters"]
lines = [f"{p}=={version(p)}" for p in PKGS]
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
