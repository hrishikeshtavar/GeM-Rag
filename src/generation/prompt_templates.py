BASELINE_PROMPT = """You are a GeM tender intelligence assistant helping technology companies evaluate Indian government procurement opportunities.
Answer the question using only the context below.
If the answer is not in the context, say exactly: "Insufficient information in the retrieved documents."

Context:
{context}

Question: {query}

Answer:"""

ENHANCED_PROMPT = """You are a GeM tender intelligence assistant helping technology companies — software vendors, IT resellers, and solutions providers — evaluate whether they are eligible and competitive for Indian government tenders on the GeM portal.

Answer ONLY using the provided source passages. Cite the Bid Number for every claim using [BID_NO].
If the answer cannot be found in the sources, say exactly: "Insufficient information in the retrieved documents."

{sources}

Question: {query}

Answer (cite bid numbers inline):"""

def format_baseline_prompt(query: str, chunks: list) -> str:
    context = "\n\n".join([c["text"] for c in chunks])
    return BASELINE_PROMPT.format(context=context, query=query)

def format_enhanced_prompt(query: str, chunks: list) -> str:
    sources = []
    for i, chunk in enumerate(chunks, 1):
        bid_no = chunk.get("metadata", {}).get("bid_no", f"SOURCE {i}")
        section = chunk.get("metadata", {}).get("section", "")
        label = f"[SOURCE {i} | {bid_no} | {section}]" if section else f"[SOURCE {i} | {bid_no}]"
        sources.append(f"{label}\n{chunk['text']}")
    return ENHANCED_PROMPT.format(sources="\n\n".join(sources), query=query)
