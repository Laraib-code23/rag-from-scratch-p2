import json
import os
import numpy as np
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

import rag
from hybrid import BM25Index, top_k_rrf

# Gemini 3.1 Flash-Lite approximate pricing per 1M tokens (USD)
INPUT_PRICE_PER_1M = 0.10
OUTPUT_PRICE_PER_1M = 0.40


def main() -> None:
    rag.load_env_file()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

    client = genai.Client(api_key=api_key)
    golden = json.loads(open("golden.json", encoding="utf-8").read())[:10]

    emb = SentenceTransformer(rag.EMBED_MODEL)
    doc_vecs, chunks = rag.build_or_load_index(emb)
    bm25 = BM25Index([c["text"] for c in chunks])

    total_in = 0
    total_out = 0

    for item in golden:
        q = item["question"]
        qv = emb.encode([q], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        hits = top_k_rrf(q, qv, doc_vecs, bm25, k=5)
        retrieved = [{**chunks[i], "score": s} for s, i in hits]

        context_blocks = "\n\n".join(
            f"[{c['chunk_id']} | source: {c['source_file']}]\n{c['text']}"
            for c in retrieved
        )
        prompt = (
            "Answer the user's question using ONLY the retrieved chunks below.\n"
            'If unsupported, set answer to "I don\'t know" and citations to [].\n\n'
            f"Question: {q}\n\nRetrieved chunks:\n{context_blocks}"
        )

        resp = client.models.generate_content(
            model=rag.GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=rag.RagAnswer,
                temperature=0.0,
            ),
        )
        usage = resp.usage_metadata
        in_tok = usage.prompt_token_count or 0
        out_tok = usage.candidates_token_count or 0
        total_in += in_tok
        total_out += out_tok
        print(f"Q{item['id']}: in={in_tok}, out={out_tok}")

    n = len(golden)
    avg_in = total_in / n
    avg_out = total_out / n
    avg_cost = (avg_in / 1_000_000) * INPUT_PRICE_PER_1M + (avg_out / 1_000_000) * OUTPUT_PRICE_PER_1M

    print(f"\nAverage over {n} questions:")
    print(f"  Input tokens : {avg_in:.1f}")
    print(f"  Output tokens: {avg_out:.1f}")
    print(f"  Est. cost/ans: ${avg_cost:.6f} USD")


if __name__ == "__main__":
    main()