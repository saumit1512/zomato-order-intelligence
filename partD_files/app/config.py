"""Central settings for the Part D support assistant (all paths relative to the repository root)."""
import json
import os

HELP_CENTER_PATH = "data/help_center.json"
GOLDEN_PATH = "data/golden_set.json"
OOS_PATH = "data/oos_questions.json"
TICKETS_PATH = "data/tickets.csv"
CHROMA_PATH = "chroma_store"
COLLECTION_NAME = "help_center"
BEST_RETRIEVER_PATH = "data/best_retriever.json"
THRESHOLD_PATH = "data/rag_threshold.json"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

REFUSAL = "I don't have information about that. Please contact support."
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
RRF_K = 60
SEED = 42


def force_stub():
    """FORCE_STUB=1 (set it in the shell) skips every model download: TF-IDF instead of embeddings,
    deterministic rules instead of the language model, no cross-encoder."""
    return os.environ.get("FORCE_STUB") == "1"


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
