"""Run real Ollama evaluation: python -m scripts.eval data/Sound.pdf --label baseline"""
import argparse
import json
import re
from pathlib import Path

from app import config as C, extract, chunker, llm, rag, images


def normalized(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--label", choices=["baseline","tuned"], default="baseline")
    args = parser.parse_args()
    gold = json.loads((C.BASE_DIR / "tests" / "golden.json").read_text(encoding="utf-8"))
    chunks = chunker.chunk_pages(extract.extract_pages(args.pdf))
    vectors = llm.embed([c["text"] for c in chunks])
    items = images.load_images()
    iv = images.build_image_index(items)

    rows = []
    for n, g in enumerate(gold, start=1):
        result = rag.answer(g["q"], chunks, vectors)
        img = images.pick_image(g["q"], result["answer"], items, iv, result["grounded"])
        expected_grounded = not g.get("expect_refusal", False)
        gate_ok = result["grounded"] == expected_grounded
        # Keywords are only a proxy, not a factual-verification system.
        answer_ok = gate_ok and (not expected_grounded or all(
            normalized(w) in normalized(result["answer"]) for w in g.get("expect_words", [])
        ))
        image_id = img["id"] if img else None
        image_ok = image_id == g["expect_image"]
        row = {**g, "answer": result["answer"], "sources": result["sources"],
               "top_score": result["top_score"], "reason": result["reason"],
               "grounded": result["grounded"], "actual_image": image_id,
               "gate_ok": gate_ok, "keyword_proxy_ok": answer_ok, "image_ok": image_ok,
               "manual_supported": None}
        rows.append(row)
        print(f"[{n:02}/{len(gold)}] gate={gate_ok!s:5} words={answer_ok!s:5} image={image_ok!s:5} score={result['top_score']:.3f} {g['q']}", flush=True)

    totals = {name: sum(r[name] for r in rows) for name in ("gate_ok","keyword_proxy_ok","image_ok")}
    report = {"label":args.label,"models":[C.GEN_MODEL,C.EMBED_MODEL],
              "chunk_words":C.CHUNK_WORDS,"overlap":C.CHUNK_OVERLAP,"top_k":C.TOP_K,
              "min_sim":C.MIN_SIM,"img_min_sim":C.IMG_MIN_SIM,
              "chunks":len(chunks),"total":len(rows),"totals":totals,"rows":rows,
              "note":"Review each answer against sources; automated keyword scores are proxies."}
    path = C.DATA_DIR / "reports" / f"eval_{args.label}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    for name, count in totals.items():
        print(f"{name}: {count}/{len(rows)} ({100*count/len(rows):.1f}%)")
    print("Report:",path)

if __name__ == "__main__":
    main()
