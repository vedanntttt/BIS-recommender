"""
STEP 5: MANDATORY judge entry point.

Usage:
    python inference.py --input data/public_test_set.json --output data/results/public_results.json

Output format (matches sample_output.json):
    [
      {"id": "PUB-01", "retrieved_standards": ["IS 269: 1989", ...], "latency_seconds": 1.24},
      ...
    ]

NOTE: retrieved_standards must be IS identifier strings like "IS 269: 1989",
NOT chunk IDs like "std_IS_269_1989_0". The eval script normalises and compares
these strings directly — wrong format = score of 0.
"""

import argparse
import json
import sys
from pathlib import Path

import time

sys.path.insert(0, str(Path(__file__).parent / 'src'))
from retrieve import retrieve


def run_inference(input_path: str, output_path: str) -> None:
    with open(input_path, 'r', encoding='utf-8') as f:
        test_set = json.load(f)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Pre-warm: load embedding model + reranker before timed queries
    print("[warm-up] Loading models...")
    retrieve("cement", top_k_final=1)
    print("[warm-up] Done.\n")

    results = []
    for item in test_set:
        item_id = item.get('id', item.get('query_id', ''))
        product_desc = item.get('query', item.get('product_description', ''))

        print(f"[{item_id}] {product_desc[:70]}...")

        start = time.time()
        standards, _ = retrieve(product_desc, top_k_final=5)
        latency = round(time.time() - start, 3)

        output_item = {
            'id': item_id,
            'retrieved_standards': standards,
            'latency_seconds': latency,
        }
        if 'expected_standards' in item:
            output_item['expected_standards'] = item['expected_standards']
        results.append(output_item)

        print(f"  -> {standards}  ({latency}s)")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    avg_latency = sum(r['latency_seconds'] for r in results) / len(results) if results else 0
    print(f"\nSaved {len(results)} results -> {output_path}")
    print(f"Average latency: {avg_latency:.2f}s")


def main():
    parser = argparse.ArgumentParser(description='BIS Standards Retrieval Inference')
    parser.add_argument('--input', required=True, help='Path to test set JSON')
    parser.add_argument('--output', required=True, help='Path to output results JSON')
    args = parser.parse_args()
    run_inference(args.input, args.output)


if __name__ == '__main__':
    main()
