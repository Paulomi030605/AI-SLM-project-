
"""Grounded local question answering over retrieved PDF chunks."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from prompt_format import DOCUMENT_ASSISTANCE_POLICY, format_prompt

ROOT = Path(__file__).parent
DEFAULT_QWEN_PATH = ROOT / "models" / "Qwen2.5-0.5B-Instruct-7ae5576"

ABSTENTION = "I could not find that information in the uploaded document(s)."

STOP_WORDS = {
    "what", "when", "where", "which", "who", "why", "how",
    "the", "and", "for", "are", "was", "is", "about", "does",
    "do", "did", "can", "could", "would", "should", "will",
    "this", "that", "these", "those", "from", "with", "into",
    "give", "tell", "explain", "please", "document", "documents",
    "according", "mentioned", "information", "summarize", "summary",
    "main", "objective", "purpose", "overview",
}


def _citation(hit):
    metadata = hit["metadata"]
    return (
        f"[Document: {metadata['document_name']}, "
        f"PDF page: {metadata['page']}]"
    )


def _context_from_hits(hits):
    blocks = []

    for hit in hits:
        metadata = hit["metadata"]
        blocks.append(
            f"[Document: {metadata['document_name']}; "
            f"PDF page: {metadata['page']}]\n{hit['text'][:2200]}"
        )

    return "\n\n---\n\n".join(blocks)


def _expanded_question(question):
    """Improve retrieval for broad document-level questions."""
    q = question.casefold()

    if any(term in q for term in (
        "main objective", "main purpose", "purpose of this document",
        "objective of this document", "what is this document about",
        "overview of this document"
    )):
        return (
            question
            + " Ministry of Defence annual review 2024 overview "
            + "major achievements government initiatives "
            + "defence production exports indigenisation "
            + "modernisation operational readiness "
            + "defence cooperation"
        )

    if "summarize" in q or "summary" in q:
        return (
            question
            + " key highlights achievements important developments "
            + "initiatives defence production exports"
        )

    return question


def _ollama_answer(question, context):
    base_url = os.environ.get(
        "OLLAMA_BASE_URL",
        "http://127.0.0.1:11434"
    )

    requested_model = os.environ.get("OLLAMA_MODEL", "").strip()

    try:
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/tags"
        )

        with urllib.request.urlopen(request, timeout=3) as response:
            models = json.loads(
                response.read().decode("utf-8")
            ).get("models", [])

        available = [
            model.get("name", "")
            for model in models
            if model.get("name")
        ]

        if not available:
            return None

        model = requested_model or next(
            (name for name in available if "qwen" in name.casefold()),
            available[0]
        )

        if model not in available:
            return None

        instruction = (
            "Answer using only the supplied PDF passages. "
            "Do not invent facts. Give a direct, useful answer. "
            f"If the answer is unavailable, reply exactly: {ABSTENTION}\n\n"
            f"Question: {question}"
        )

        prompt = format_prompt(instruction, context)

        body = json.dumps({
            "model": model,
            "stream": False,
            "messages": [
                {
                    "role": "system",
                    "content": DOCUMENT_ASSISTANCE_POLICY
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "options": {"temperature": 0}
        }).encode("utf-8")

        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))

        answer = result.get("message", {}).get("content", "").strip()

        if answer:
            return answer, f"Ollama ({model})"

    except Exception:
        return None

    return None


@lru_cache(maxsize=1)
def _load_local_qwen(model_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(min(4, os.cpu_count() or 1))

    path = Path(model_path)

    if not path.is_dir():
        raise FileNotFoundError(f"Local Qwen model not found: {path}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(path),
        local_files_only=True
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        local_files_only=True,
        torch_dtype=torch.float32
    )

    model.eval()
    return tokenizer, model, torch


def _local_qwen_answer(question, context):
    model_path = Path(
        os.environ.get("DEFENCE_QWEN_MODEL", str(DEFAULT_QWEN_PATH))
    ).resolve()

    tokenizer, model, torch = _load_local_qwen(str(model_path))

    instruction = (
        "Answer using only the PDF passages. "
        "Do not invent information. "
        f"If the answer is missing, say: {ABSTENTION}\n\n"
        f"Question: {question}"
    )

    prompt = format_prompt(instruction, context, tokenizer=tokenizer)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096
    )

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[1]
    answer = tokenizer.decode(
        output[0, input_length:],
        skip_special_tokens=True
    ).strip()

    return answer or ABSTENTION, "Local Qwen"


def _extractive_answer(question, hits):
    """Build an answer from the most relevant sentences in retrieved text."""

    q = question.casefold()
    broad_question = any(term in q for term in (
        "main objective", "main purpose", "purpose of this document",
        "objective of this document", "what is this document about",
        "overview of this document", "summarize", "summary"
    ))

    query_terms = {
        word.casefold().rstrip("s")
        for word in re.findall(r"[A-Za-z0-9]+", question)
        if word.casefold() not in STOP_WORDS and len(word) > 2
    }

    overview_terms = {
        "ministry", "defence", "defense", "review", "achievement",
        "initiative", "production", "export", "indigenisation",
        "indigenization", "modernisation", "modernization",
        "readiness", "cooperation", "security", "development",
        "government", "2024", "policy", "military"
    }

    candidates = []

    for hit in hits:
        metadata = hit["metadata"]

        sentences = re.split(
            r"(?<=[.!?])\s+",
            hit["text"]
        )

        for sentence in sentences:
            sentence = sentence.strip()

            if len(sentence) < 35:
                continue

            words = {
                word.casefold().rstrip("s")
                for word in re.findall(r"[A-Za-z0-9]+", sentence)
            }

            matched = len(query_terms.intersection(words))
            overview_matched = len(overview_terms.intersection(words))

            if broad_question:
                score = overview_matched + matched
            else:
                score = matched

            if score > 0:
                candidates.append({
                    "score": score,
                    "text": sentence,
                    "metadata": metadata
                })

    if not candidates:
        return None

    candidates.sort(key=lambda item: item["score"], reverse=True)

    selected = []
    seen = set()

    for item in candidates:
        sentence = item["text"]

        if sentence in seen:
            continue

        selected.append(item)
        seen.add(sentence)

        if len(selected) >= (3 if broad_question else 2):
            break

    if not selected:
        return None

    parts = []

    for item in selected:
        metadata = item["metadata"]
        citation = (
            f"[Document: {metadata['document_name']}, "
            f"PDF page: {metadata['page']}]"
        )
        parts.append(f"{item['text']} {citation}")

    return "\n\n".join(parts)


def citation_labels(hits):
    labels = []
    seen = set()

    for hit in hits:
        metadata = hit["metadata"]
        label = (
            f"{metadata['document_name']}, "
            f"PDF page {metadata['page']}"
        )

        if label not in seen:
            labels.append(label)
            seen.add(label)

    return labels


def retrieve_and_answer(
    question,
    store,
    embedder,
    *,
    top_k=8,
    minimum_similarity=0.10
):
    """Retrieve relevant PDF passages and answer locally."""

    question = question.strip()

    if not question:
        return {
            "answer": "Please enter a question.",
            "hits": [],
            "citations": [],
            "backend": "None"
        }

    try:
        retrieval_question = _expanded_question(question)

        query_embedding = embedder.encode([retrieval_question])[0]

        hits = store.search(query_embedding, top_k=top_k)

        if not hits:
            return {
                "answer": ABSTENTION,
                "hits": [],
                "citations": [],
                "backend": "No retrieved passages"
            }

        hits = [
            hit for hit in hits
            if hit.get("similarity", 0) >= minimum_similarity
        ]

        if not hits:
            return {
                "answer": ABSTENTION,
                "hits": [],
                "citations": [],
                "backend": "No sufficiently relevant passage"
            }

        context = _context_from_hits(hits)

        answer = None
        backend = None

        # First try Ollama.
        ollama_result = _ollama_answer(question, context)

        if ollama_result:
            answer, backend = ollama_result
        else:
            # Then try the locally saved Qwen model.
            try:
                answer, backend = _local_qwen_answer(question, context)
            except Exception:
                answer = None

        # If both AI options fail, use sentences from the PDF.
        if (
            not answer
            or ABSTENTION.casefold() in answer.casefold()
            or len(answer.strip()) < 5
        ):
            answer = _extractive_answer(question, hits)
            backend = "Extractive evidence fallback"

        if not answer:
            answer = ABSTENTION
            backend = backend or "No answer found"

        return {
            "answer": answer,
            "hits": hits,
            "citations": citation_labels(hits),
            "backend": backend or "Local QA"
        }

    except Exception as exc:
        return {
            "answer": f"Local search error: {type(exc).__name__}: {exc}",
            "hits": [],
            "citations": [],
            "backend": "Error"
        }


def generate_grounded_answer(question, hits):
    if not hits:
        return ABSTENTION, "No retrieved passages"

    context = _context_from_hits(hits)

    result = _ollama_answer(question, context)

    if result:
        return result

    return _local_qwen_answer(question, context)
