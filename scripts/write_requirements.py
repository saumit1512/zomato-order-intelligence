"""Write requirements.txt with the exact versions installed in the environment you actually used.
Run from the repository root:  python scripts/write_requirements.py
"""
from importlib.metadata import version

PKGS = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "torch", "joblib", "transformers", "sentence-transformers", "chromadb", "langchain-text-splitters", "fastapi", "uvicorn", "pydantic", "httpx"]
lines = [f"{p}=={version(p).split('+')[0]}" for p in PKGS]   # drop local build tags such as +cpu or +cu121
open("requirements.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
