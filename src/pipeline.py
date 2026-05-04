"""
STEP 4b: Pipeline orchestrator — ties retrieval and generation together.

Usage:
    from src.pipeline import query
    result = query("33 Grade OPC cement for structural concrete")
    # {'retrieved_standards': ['IS 269: 1989', ...], 'rationale': '...', 'latency_seconds': 1.23}
"""

import time
import sys
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent))
from retrieve import retrieve
from generate import generate_rationale


def query(product_description: str, top_k: int = 5) -> Dict:
    """
    Full pipeline: product description → retrieved standards + rationale.

    Returns:
        {
            'retrieved_standards': ["IS 269: 1989", ...],  # IS identifier strings
            'rationale': "...",
            'latency_seconds': 1.23,
        }
    """
    start = time.time()

    standards, _ = retrieve(product_description, top_k_final=top_k)
    rationale = generate_rationale(product_description, standards)

    latency = round(time.time() - start, 3)

    return {
        'retrieved_standards': standards,
        'rationale': rationale,
        'latency_seconds': latency,
    }


if __name__ == '__main__':
    test_query = sys.argv[1] if len(sys.argv) > 1 else "OPC cement for structural concrete"
    print(f"\nQuery: {test_query}")
    result = query(test_query)
    print(f"\nRetrieved standards: {result['retrieved_standards']}")
    print(f"Rationale: {result['rationale']}")
    print(f"Latency: {result['latency_seconds']}s")
