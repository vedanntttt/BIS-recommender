"""
STEP 4a: LLM generation — produce a human-readable rationale for recommendations.

Uses Groq (qwen/qwen3-32b). Anti-hallucination measures:
  - temperature=0.1
  - strict system prompt forbidding invented IS numbers
  - post-process: strip <think> reasoning block, bracket any IS number not in retrieved set
"""

import re
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent))
from config import GROQ_API_KEY, LLM_MODEL, HYDE_MODEL

from groq import Groq

_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def generate_rationale(query: str, standards: List[str], context_chunks: List[dict] = None) -> str:
    """
    Generate a short rationale explaining why standards apply to the query.

    Args:
        query: original product description
        standards: list of IS identifier strings, e.g. ["IS 269: 1989", ...]
        context_chunks: optional list of chunk dicts for grounding (title + snippet)

    Returns:
        2-3 sentence rationale string
    """
    if not standards:
        return "No applicable BIS standards found."

    context_text = ""
    if context_chunks:
        for chunk in context_chunks[:3]:
            sid = chunk.get('standard_id', '')
            title = chunk.get('title', '')
            snippet = chunk.get('text', '')[:300]
            context_text += f"\n{sid} — {title}\n{snippet}\n"

    system_prompt = (
        "You are a BIS (Bureau of Indian Standards) expert assistant. "
        "Explain concisely (2-3 sentences) why the provided IS standards apply to the product. "
        "CRITICAL: Never invent or mention any IS standard number not in the provided list. "
        "Only reference standards from the given list."
    )

    user_prompt = (
        f"Product description: {query}\n\n"
        f"Applicable BIS standards: {', '.join(standards)}\n"
    )
    if context_text:
        user_prompt += f"\nReference context:{context_text}\n"
    user_prompt += "\nBriefly explain why these standards apply."

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=800,
            temperature=0.1,
        )
        rationale = response.choices[0].message.content.strip()
        # Qwen3 reasoning models emit <think>...</think> before the answer — strip it
        rationale = re.sub(r'<think>.*?</think>', '', rationale, flags=re.DOTALL).strip()

        # Post-process: bracket any IS number the model invented
        valid_norm = {s.lower().replace(' ', '') for s in standards}
        def _check_match(m):
            candidate = m.group(0)
            norm = candidate.lower().replace(' ', '')
            if any(norm in v or v in norm for v in valid_norm):
                return candidate
            return f"[{candidate}]"  # flag invented reference

        rationale = re.sub(
            r'IS\s+\d+(?:\s*\([^)]+\))?(?:\s*:\s*\d{4})?',
            _check_match,
            rationale,
            flags=re.IGNORECASE,
        )
        return rationale

    except Exception:
        return f"These standards govern the specifications for: {query}"


def generate_per_standard_rationale(
    query: str,
    standards: List[str],
    titles: dict = None,
    chunk_texts: dict = None,
) -> dict:
    """
    Generate one-sentence rationale for each standard in a single LLM call.
    chunk_texts grounds the LLM in actual document content to prevent hallucination.

    Returns:
        {standard_id: one-sentence-explanation}
    """
    if not standards:
        return {}

    indexed_lines = []
    for i, sid in enumerate(standards):
        title = (titles or {}).get(sid, "")
        snippet = (chunk_texts or {}).get(sid, "")
        line = f"[{i}] {sid}"
        if title:
            line += f" — {title}"
        if snippet:
            line += f"\n    Excerpt: {snippet[:300]}"
        indexed_lines.append(line)

    user_prompt = (
        f"Product: {query}\n\n"
        f"For each BIS standard below, write one factual sentence (≤20 words) describing "
        f"what it specifies, drawn from the excerpt. Connect it to the product where the excerpt supports it.\n"
        f"Never say 'does not apply' — always describe what the standard covers.\n"
        f"Output exactly {len(standards)} lines. Each line: [N] your sentence.\n"
        f"Example: [0] Specifies cement composition and sulfate resistance requirements for marine concrete.\n\n"
        f"Standards:\n" + "\n".join(indexed_lines) + "\n\n"
        f"Now write your {len(standards)} lines:"
    )

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=HYDE_MODEL,
            messages=[
                {"role": "system", "content": "You are a BIS standards expert. Describe each standard factually based on its excerpt. Output only the numbered lines, nothing else."},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=500,
            temperature=0.1,
        )
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()

        result: dict = {}
        for line in raw.split('\n'):
            line = line.strip()
            if not line:
                continue
            # Accept [N] (0-indexed) or "N." / "N)" (1-indexed — common LLM fallback)
            m = re.match(r'^\[(\d+)\]\s*(.*)', line)
            if m:
                idx = int(m.group(1))
                explanation = m.group(2).strip()
            else:
                m = re.match(r'^(\d+)[.)]\s*(.*)', line)
                if not m:
                    continue
                num = int(m.group(1))
                idx = num - 1 if num > 0 else num   # convert 1-indexed → 0-indexed
                explanation = m.group(2).strip()
            # Strip leftover XML-style tags the model occasionally emits
            explanation = re.sub(r'^</?explanation>', '', explanation).strip()
            if 0 <= idx < len(standards) and explanation:
                result[standards[idx]] = explanation

        # Fallback for any standard the model skipped
        for s in standards:
            if s not in result:
                result[s] = ""

        return result

    except Exception:
        return {s: "" for s in standards}
