import argparse
import json
import numpy as np
from sentence_transformers import SentenceTransformer

import rag
from hybrid import BM25Index, top_k_rrf


def run_eval(golden_path: str, k: int, mode: str) -> dict[str, bool]:
    golden = json.loads(open(golden_path, encoding="utf-8").read())
    emb = SentenceTransformer(rag.EMBED_MODEL)
    doc_vecs, chunks = rag.build_or_load_index(emb)
    bm25 = BM25Index([c["text"] for c in chunks]) if mode == "v1" else None

    hits = 0
    answerable = 0
    results: dict[str, bool] = {}

    print(f"\n=== Mode: {mode} (k={k}) ===")
    for item in golden:
        q_text = item["question"]
        qid = str(item["id"])
        expected = item.get("expected_chunks", [])

        qv = emb.encode([q_text], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
        if mode == "v0":
            top = rag.top_k_cosine(qv, doc_vecs, k=k)
        elif mode == "v1":
            top = top_k_rrf(q_text, qv, doc_vecs, bm25, k=k)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        ids = [chunks[i]["chunk_id"] for _, i in top]
        if not expected:
            print(f"{qid:>2} REFUSE  top_score={top[0][0]:.3f}  {q_text}")
            continue

        answerable += 1
        hit = any(c in ids for c in expected)
        hits += int(hit)
        results[qid] = hit
        print(f"{qid:>2} {'HIT ' if hit else 'MISS'}  [{item['type']}]  {q_text}")

    recall = hits / answerable if answerable else 0.0
    print(f"Recall@{k} ({mode}) = {hits}/{answerable} = {recall:.2f}")
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--golden", "-golden", default="golden.json")
    p.add_argument("-k", "--k", type=int, default=5)
    p.add_argument("--mode", choices=["v0", "v1", "both"], default="both")
    args = p.parse_args()

    if args.mode in ("v0", "both"):
        v0_res = run_eval(args.golden, args.k, "v0")
    if args.mode in ("v1", "both"):
        v1_res = run_eval(args.golden, args.k, "v1")

    if args.mode == "both":
        changed = [qid for qid in v0_res if v0_res[qid] != v1_res[qid]]
        print(f"\nChanged answerable questions (v0 -> v1): {changed or 'None'}")


if __name__ == "__main__":
    main()