#!/usr/bin/env python3
"""Build the append-only embedding cache for the method corpus."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.embeddings import (
    EmbeddingError,
    OllamaEmbedder,
    append_vector_cache,
    cache_key,
    cache_status_rows,
    collect_section_texts,
    estimate_tokens,
    load_vector_cache,
    model_cache_dir,
    normalize_vectors,
    resolve_ollama_model,
    split_text_windows,
)


def load_environment(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as error:
        raise EmbeddingError(f"Invalid environment file {path}: {error}") from error


def write_environment(path, environment):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(environment, indent=2), encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--input-root", default=None)
    parser.add_argument("--output-root", default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    input_root = Path(args.input_root or config["_out_dir"]).resolve()
    output_root = Path(args.output_root or config["_out_dir"]).resolve()
    methods = config["methods"]
    embedding_config = methods["embedding"]
    model = embedding_config["model"]
    backend_name = embedding_config.get("backend", "ollama")
    if backend_name != "ollama":
        raise SystemExit(f"Unsupported embedding backend: {backend_name}")

    sections_path = output_root / "data" / "processed" / "methods" / "sections.jsonl"
    items = collect_section_texts(
        sections_path,
        target_doc_types=("gt_jd", "gt_cv", "pool_cv"),
        max_chars=int(embedding_config.get("max_chars", 24000)),
    )
    input_environment_path = input_root / "results" / "methods" / "environment.json"
    output_environment_path = output_root / "results" / "methods" / "environment.json"
    environment = load_environment(input_environment_path if input_environment_path.exists()
                                    else output_environment_path)
    embedding_environment = environment.get("embedding", {})
    digest = embedding_environment.get("model_digest")
    context_length = embedding_environment.get("context_length")
    base_url = config["ollama"]["base_url"]
    status_path = output_root / "results" / "methods" / "embedding_cache_status.csv"
    misses_path = output_root / "results" / "methods" / "embedding_cache_misses.csv"
    truncation_path = output_root / "results" / "methods" / "embedding_truncation.csv"
    input_cache_root = input_root / embedding_config["cache_dir"]
    output_cache_root = output_root / embedding_config["cache_dir"]
    model_digest = digest or "unresolved"
    read_cache_dir = model_cache_dir(input_cache_root, digest) if digest else None
    index, vectors = load_vector_cache(read_cache_dir) if read_cache_dir else ({}, np.empty((0, 0), dtype=np.float32))

    def assign_cache_keys(resolved_digest):
        for item in items:
            item["cache_key"] = cache_key(backend_name, model, resolved_digest, item["text"])

    def find_missing(current_index):
        missing = {}
        for item in items:
            key = item["cache_key"]
            if key not in current_index:
                missing.setdefault(key, item)
        return missing

    assign_cache_keys(model_digest)
    missing_items = find_missing(index)

    if not args.audit_only and not args.offline and missing_items:
        try:
            model_info = resolve_ollama_model(base_url, model, timeout=10)
            judge_config = methods["m2"]["judge"]
            judge_model_info = resolve_ollama_model(base_url, judge_config["model"], timeout=10)
        except EmbeddingError as error:
            status = cache_status_rows(items, set(index))
            status.to_csv(status_path, index=False)
            pd.DataFrame(list(missing_items.values())).to_csv(misses_path, index=False)
            print(str(error), file=sys.stderr)
            sys.exit(2)
        digest = model_info["model_digest"]
        model_digest = digest
        context_length = int(model_info["context_length"])
        embedding_environment = {
            "backend": backend_name,
            "model_tag": model,
            "model_digest": digest,
            "context_length": context_length,
            "ollama_version": model_info["ollama_version"],
            "token_count_method": "ceil_chars_div_3",
        }
        environment["embedding"] = embedding_environment
        environment["judge"] = {
            "backend": judge_config["backend"],
            "model_tag": judge_config["model"],
            "model_digest": judge_model_info["model_digest"],
            "context_length": int(judge_model_info["context_length"]),
            "ollama_version": judge_model_info["ollama_version"],
        }
        write_environment(output_environment_path, environment)
        read_cache_dir = model_cache_dir(input_cache_root, digest)
        index, vectors = load_vector_cache(read_cache_dir)
        assign_cache_keys(model_digest)
        missing_items = find_missing(index)

    status = cache_status_rows(items, set(index))
    status.to_csv(status_path, index=False)
    misses = list(missing_items.values())

    if args.audit_only:
        print(json.dumps({
            "mode": "audit-only",
            "model_digest": model_digest,
            "context_length": context_length,
            "n_texts": len({item["cache_key"] for item in items}),
            "n_cached": len({item["cache_key"] for item in items} & set(index)),
            "n_missing": len(misses),
        }, indent=2))
        return

    if not digest or not context_length:
        pd.DataFrame(misses, columns=["doc_id", "doc_type", "section", "text", "truncation_action"]).to_csv(
            misses_path, index=False
        )
        print("Embedding model digest/context is not recorded; run online mode first.", file=sys.stderr)
        sys.exit(2)
    if args.offline and misses:
        pd.DataFrame(misses, columns=["doc_id", "doc_type", "section", "text", "truncation_action"]).to_csv(
            misses_path, index=False
        )
        print(f"Offline embedding cache has {len(misses)} misses; see {misses_path}.", file=sys.stderr)
        sys.exit(2)
    if not misses:
        print(json.dumps({"new_calls": 0, "cache_hits": len({item['cache_key'] for item in items}), "n_missing": 0}, indent=2))
        return

    truncation_rows = []
    windows_by_key = {}
    flat_windows = []
    owners = []
    for key, item in missing_items.items():
        text = item["text"]
        token_estimate = estimate_tokens(text)
        windows = split_text_windows(text, int(context_length)) if token_estimate > int(context_length) else [text]
        action = item.get("truncation_action", "none")
        if len(windows) > 1:
            action = "windowed"
        if action != "none" or len(windows) > 1:
            truncation_rows.append({
                "doc_id": item["doc_id"], "doc_type": item["doc_type"],
                "section": item["section"], "estimated_tokens": token_estimate,
                "context_length": context_length, "action": action,
            })
        windows_by_key[key] = len(windows)
        flat_windows.extend(windows)
        owners.extend([key] * len(windows))

    embedder = OllamaEmbedder(base_url, model, timeout=int(config["ollama"].get("timeout", 300)))
    batch_size = int(embedding_config.get("batch_size", 16))
    window_vectors = []
    try:
        for start in range(0, len(flat_windows), batch_size):
            window_vectors.extend(embedder.embed(flat_windows[start:start + batch_size]))
    except EmbeddingError as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)

    grouped = {key: [] for key in windows_by_key}
    for key, vector in zip(owners, window_vectors):
        grouped[key].append(vector)
    key_to_vector = {}
    for key, owned_vectors in grouped.items():
        mean_vector = np.mean(np.vstack(owned_vectors), axis=0)
        key_to_vector[key] = normalize_vectors(mean_vector)[0]
    write_cache_dir = model_cache_dir(output_cache_root, digest)
    index, vectors = append_vector_cache(write_cache_dir, key_to_vector, index, vectors)
    pd.DataFrame(truncation_rows, columns=[
        "doc_id", "doc_type", "section", "estimated_tokens", "context_length", "action"
    ]).to_csv(truncation_path, index=False)
    status = cache_status_rows(items, set(index))
    status.to_csv(status_path, index=False)
    pd.DataFrame(columns=["doc_id", "doc_type", "section", "text", "truncation_action"]).to_csv(
        misses_path, index=False
    )
    environment["embedding"].update({"dimension": int(vectors.shape[1])})
    write_environment(output_environment_path, environment)
    print(json.dumps({"new_calls": len(flat_windows), "cache_hits": len(index) - len(key_to_vector),
                      "n_missing": 0, "dimension": int(vectors.shape[1])}, indent=2))


if __name__ == "__main__":
    main()