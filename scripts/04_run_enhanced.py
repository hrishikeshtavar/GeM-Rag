"""
Runs the enhanced pipeline against the full 40-query test set.
Usage: python scripts/04_run_enhanced.py
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipelines.enhanced import run_enhanced_batch
from config import cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    with open(cfg.test_set_path) as f:
        test_set = json.load(f)

    logger.info(f"Running enhanced pipeline on {len(test_set)} queries...")
    results = run_enhanced_batch(test_set)

    out_path = Path(cfg.results_dir) / "enhanced_results.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Enhanced results saved to {out_path}")

    print("\n--- Sample Output ---")
    for r in results[:3]:
        print(f"\nQ: {r['query']}")
        print(f"Expanded Q: {r.get('expanded_query', '')[:100]}")
        print(f"A: {r['answer'][:200]}...")


if __name__ == "__main__":
    main()
