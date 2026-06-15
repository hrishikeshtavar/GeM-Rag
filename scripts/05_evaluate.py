import sys, re, json, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import cfg

def tokenise(text):
    return set(re.findall(r"[a-zA-Z0-9]{3,}", text.lower()))

def overlap(a, b):
    ta, tb = tokenise(a), tokenise(b)
    if not ta or not tb: return 0.0
    return len(ta & tb) / len(ta | tb)

def context_text(chunks):
    return " ".join(c.get("text","") for c in chunks)

def evaluate_generation(results, label):
    in_scope  = [r for r in results if r.get("query_type") != "out_of_scope"]
    out_scope = [r for r in results if r.get("query_type") == "out_of_scope"]
    answered  = [r for r in in_scope  if "Insufficient information" not in r["answer"]]
    abstained = [r for r in out_scope if "Insufficient information" in r["answer"]]
    cited     = [r for r in answered  if re.search(r"GEM/\d{4}/[A-Z]/\d+", r["answer"])]
    ctx = [overlap(r["answer"], context_text(r.get("chunks_used",[]))) for r in answered]
    qry = [overlap(r["answer"], r["query"]) for r in answered]
    return {
        "pipeline":           label,
        "answer_rate":        round(len(answered)/max(len(in_scope),1), 4),
        "abstention_accuracy":round(len(abstained)/max(len(out_scope),1), 4),
        "citation_rate":      round(len(cited)/max(len(answered),1), 4),
        "context_overlap":    round(sum(ctx)/max(len(ctx),1), 4),
        "query_coverage":     round(sum(qry)/max(len(qry),1), 4),
        "answered":           len(answered),
        "in_scope_total":     len(in_scope),
    }

def evaluate_retrieval(results):
    precision, recall, mrr = [], [], []
    for r in results:
        if r.get("query_type") == "out_of_scope": continue
        gt = r.get("ground_truth","").lower()
        if not gt or "insufficient" in gt: continue
        gt_tokens = tokenise(gt)
        chunks = r.get("chunks_used", [])
        hits = [1 if len(gt_tokens & tokenise(c.get("text",""))) / max(len(gt_tokens),1) > 0.15 else 0
                for c in chunks]
        if not hits: continue
        precision.append(sum(hits)/len(hits))
        recall.append(min(sum(hits),1))
        mrr.append(next((1.0/(i+1) for i,h in enumerate(hits) if h), 0.0))
    return {
        "precision_at_k": round(sum(precision)/max(len(precision),1), 4),
        "recall_at_k":    round(sum(recall)/max(len(recall),1), 4),
        "mrr":            round(sum(mrr)/max(len(mrr),1), 4),
    }

def main():
    results_dir = Path(cfg.results_dir)
    with open(results_dir/"baseline_results.json") as f: baseline = json.load(f)
    with open(results_dir/"enhanced_results.json") as f: enhanced = json.load(f)
    with open(cfg.test_set_path) as f:
        qt = {q["query"]: q["type"] for q in json.load(f)}
    for r in baseline + enhanced:
        r["query_type"] = qt.get(r["query"], "unknown")

    b = evaluate_generation(baseline, "baseline")
    e = evaluate_generation(enhanced, "enhanced")
    br = evaluate_retrieval(baseline)
    er = evaluate_retrieval(enhanced)

    W = 62
    print("="*W)
    print("EVALUATION RESULTS — GeM Tender RAG System")
    print("="*W)

    print("\nGeneration Metrics:")
    print(f"  {'Metric':<32} {'Baseline':>10} {'Enhanced':>10} {'Delta':>8}")
    print("  "+"-"*60)
    labels = [("answer_rate","Answer Rate (in-scope)"),
              ("abstention_accuracy","Abstention Accuracy"),
              ("citation_rate","Citation Rate"),
              ("context_overlap","Context Overlap (Jaccard)"),
              ("query_coverage","Query Coverage (Jaccard)")]
    for key, label in labels:
        bv, ev = b[key], e[key]
        d = ev - bv
        print(f"  {label:<32} {bv:>10.4f} {ev:>10.4f} {('+' if d>0 else '')+str(round(d,4)):>8}")
    print(f"\n  Answered: {b['answered']}/{b['in_scope_total']} baseline  ->  {e['answered']}/{e['in_scope_total']} enhanced")

    print("\nRetrieval Metrics (keyword-overlap proxy):")
    print(f"  {'Metric':<32} {'Baseline':>10} {'Enhanced':>10} {'Delta':>8}")
    print("  "+"-"*60)
    for key, label in [("precision_at_k","Precision@k"),("recall_at_k","Recall@k"),("mrr","MRR")]:
        bv, ev = br[key], er[key]
        d = ev - bv
        print(f"  {label:<32} {bv:>10.4f} {ev:>10.4f} {('+' if d>0 else '')+str(round(d,4)):>8}")

    with open(results_dir/"evaluation_summary.csv","w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(b.keys())+list(br.keys()))
        w.writeheader()
        w.writerow({**b, **br})
        w.writerow({**e, **er})
    print("\n  Saved to results/evaluation_summary.csv")

if __name__ == "__main__":
    main()
