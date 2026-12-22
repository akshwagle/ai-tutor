"""Real retrieval experiment: python -m scripts.calibrate data/Sound.pdf"""
import argparse
import json
import re
from pathlib import Path

from app import config as C, extract, chunker, llm, rag, images

# Calibration questions are different from the final golden evaluation.
# Confirm these expected anchors and image labels against your actual chapter.
CALIBRATION = [
    ("What makes a ringing school bell create noise?", ["bell", "vibrat"], "img_001"),
    ("Describe the motion of a rubber band after plucking.", ["rubber band", "vibrat"], "img_002"),
    ("Which structure in the larynx makes our voice?", ["vocal cord"], "img_003"),
    ("How do musical instruments make their sounds?", ["musical instrument", "vibrat"], "img_004"),
    ("What are high and low pressure regions in air called?", ["compression", "rarefaction"], "img_005"),
    ("State the law of reflection of sound.", ["reflect", "angle"], "img_006"),
    ("What is the SI unit used for measuring how many oscillations occur each second?", ["hertz"], None),
    ("Can a sound wave travel without matter?", ["medium", "vacuum"], None),
    ("What is the minimum frequency of a typical human's hearing?", ["20"], None),
    ("Explain why a sound with higher amplitude is louder.", ["amplitude", "loud"], None),
]
OUT = [
    "Describe the rules of football.",
    "How do you write a Python dictionary?",
    "What ingredients are used in a pizza?",
    "Who painted the Mona Lisa?",
    "Why do plants make chlorophyll?",
    "What is the currency of Japan?",
]
REPORTS = Path(C.DATA_DIR) / "reports"


def normalize(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def anchors_present(hits, anchors):
    combined = normalize(" ".join(h["text"] for h in hits))
    return all(normalize(a) in combined for a in anchors)


def best_threshold(rows, field, truth):
    values = sorted({r[field] for r in rows})
    candidates = [values[0] - 0.001, values[-1] + 0.001]
    candidates.extend((a+b)/2 for a,b in zip(values, values[1:]))
    def quality(t):
        tp = sum(r[field] >= t and truth(r) for r in rows)
        tn = sum(r[field] < t and not truth(r) for r in rows)
        fp = sum(r[field] >= t and not truth(r) for r in rows)
        return tp+tn, -fp
    return max(candidates, key=quality)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--images", action="store_true", help="also run slower answer-based image threshold calibration")
    args = parser.parse_args()
    pages = extract.extract_pages(args.pdf)
    results = []
    indexes = {}
    print("Chunk size | chunks | anchor hits/top-K | minimum in | maximum out | suggested threshold")
    for size in (80, 140, 250):
        chunks = chunker.chunk_pages(pages, target_words=size, overlap_words=C.CHUNK_OVERLAP)
        vectors = llm.embed([c["text"] for c in chunks])
        indexes[size] = (chunks, vectors)
        rows = []
        for q, anchors, expected_image in CALIBRATION:
            hits = rag.retrieve(q, chunks, vectors)
            rows.append({"q": q, "in_scope": True, "score": hits[0]["score"],
                         "anchor_hit": anchors_present(hits, anchors)})
        for q in OUT:
            hits = rag.retrieve(q, chunks, vectors)
            rows.append({"q": q, "in_scope": False, "score": hits[0]["score"]})
        ins = [r["score"] for r in rows if r["in_scope"]]
        outs = [r["score"] for r in rows if not r["in_scope"]]
        count = sum(r.get("anchor_hit", False) for r in rows)
        threshold = best_threshold(rows, "score", lambda r:r["in_scope"])
        print(f"{size:10} | {len(chunks):6} | {count}/{len(CALIBRATION):<17} | {min(ins):.4f} | {max(outs):.4f} | {threshold:.4f}")
        if min(ins) <= max(outs):
            print("  Scores overlap: no perfect single cutoff. Inspect retrieval errors.")
        results.append({"chunk_size": size, "chunks": len(chunks), "anchor_hits": count,
                        "anchor_total": len(CALIBRATION), "min_in": min(ins), "max_out": max(outs),
                        "suggested_min_sim": threshold, "rows": rows})
    report = {"model": C.EMBED_MODEL, "results": results,
              "note":"Anchor matching is a retrieval proxy; inspect retrieved excerpts manually."}
    chosen = next((r for r in results if r["chunk_size"] == C.CHUNK_WORDS), None)
    if args.images and chosen:
        chunks, vectors = indexes[C.CHUNK_WORDS]
        items = images.load_images()
        iv = images.build_image_index(items)
        rows = []
        print("\nImage calibration (may take a few minutes):")
        for q, _, expected in CALIBRATION:
            res = rag.answer(q, chunks, vectors, min_sim=chosen["suggested_min_sim"])
            if not res["grounded"]:
                rows.append({"q":q, "expected":expected, "winner":None, "score":None, "refused":True})
                print("REFUSED:", q)
                continue
            ranked = images.rank_images(q, res["answer"], items, iv)
            rows.append({"q":q, "expected":expected, "winner":ranked[0]["id"],
                         "score":ranked[0]["score"], "refused":False})
        valid = [r for r in rows if r["score"] is not None]
        if valid:
            values = sorted({r["score"] for r in valid})
            candidates = [values[0]-0.001, values[-1]+0.001] + [(a+b)/2 for a,b in zip(values,values[1:])]
            def quality(t):
                correct = sum((r["winner"] if r["score"] is not None and r["score"] >= t else None)==r["expected"] for r in rows)
                wrong = sum(r["score"] is not None and r["score"] >= t and r["winner"]!=r["expected"] for r in rows)
                return correct,-wrong
            t = max(candidates,key=quality)
            report["image_calibration"] = {"suggested_img_min_sim":t,"correct":quality(t)[0],"total":len(rows),"rows":rows}
            print(f"Suggested IMG_MIN_SIM={t:.4f}: {quality(t)[0]}/{len(rows)} expected decisions on calibration questions")
    REPORTS.mkdir(parents=True,exist_ok=True)
    path = REPORTS / "calibration.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Full results:",path)
    print("No settings changed automatically. Choose a chunk size and thresholds based on these results.")

if __name__ == "__main__":
    main()
