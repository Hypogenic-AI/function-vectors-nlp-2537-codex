#!/usr/bin/env python3
"""Run function-vector-inspired summarization steering experiments with real LLM APIs."""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import load_from_disk
from openai import OpenAI
from rouge_score import rouge_scorer
from tenacity import retry, stop_after_attempt, wait_exponential
from tqdm import tqdm


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def normalize_tokens(text: str) -> list[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return [t for t in cleaned.split() if t]


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def trigram_overlap(summary: str, source: str) -> float:
    s_tri = ngrams(normalize_tokens(summary), 3)
    if not s_tri:
        return 0.0
    src_tri = ngrams(normalize_tokens(source), 3)
    return len(s_tri.intersection(src_tri)) / max(1, len(s_tri))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class Config:
    seed: int = 42
    model_primary: str = "gpt-4.1-mini"
    model_fallback: str = "gpt-4.1"
    embedding_model: str = "text-embedding-3-large"
    temperature: float = 0.2
    max_output_tokens: int = 220
    vector_train_size: int = 20
    eval_per_dataset: int = 8
    exemplar_count: int = 2


class APICache:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store: dict[str, Any] = {}
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    self.store[rec["key"]] = rec["value"]

    def get(self, key: str) -> Any | None:
        return self.store.get(key)

    def set(self, key: str, value: Any) -> None:
        self.store[key] = value
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


class OpenAIWrapper:
    def __init__(self, cfg: Config, text_cache: APICache, emb_cache: APICache):
        self.cfg = cfg
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.text_cache = text_cache
        self.emb_cache = emb_cache

    @retry(wait=wait_exponential(multiplier=1, min=1, max=30), stop=stop_after_attempt(5))
    def _responses_create(self, model: str, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.cfg.temperature,
            max_output_tokens=self.cfg.max_output_tokens,
        )
        text = (resp.output_text or "").strip()
        if not text:
            raise RuntimeError("Empty response text")
        return text

    def summarize(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "sys": system_prompt,
            "usr": user_prompt,
            "t": self.cfg.temperature,
            "max_out": self.cfg.max_output_tokens,
            "mp": self.cfg.model_primary,
            "mf": self.cfg.model_fallback,
        }
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        cached = self.text_cache.get(key)
        if cached is not None:
            return str(cached)

        last_err = None
        for model in [self.cfg.model_primary, self.cfg.model_fallback]:
            try:
                text = self._responses_create(model, system_prompt, user_prompt)
                self.text_cache.set(key, text)
                return text
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(0.5)
        raise RuntimeError(f"All model attempts failed: {last_err}")

    @retry(wait=wait_exponential(multiplier=1, min=1, max=30), stop=stop_after_attempt(5))
    def _embed_create(self, text: str) -> list[float]:
        resp = self.client.embeddings.create(model=self.cfg.embedding_model, input=text)
        return resp.data[0].embedding

    def embed(self, text: str) -> np.ndarray:
        payload = {"model": self.cfg.embedding_model, "text": text}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        cached = self.emb_cache.get(key)
        if cached is not None:
            return np.array(cached, dtype=np.float32)
        emb = self._embed_create(text)
        self.emb_cache.set(key, emb)
        return np.array(emb, dtype=np.float32)


def dataset_text_fields(dataset_name: str) -> tuple[str, str]:
    if dataset_name == "cnn_dailymail_3_0_0":
        return "article", "highlights"
    if dataset_name == "xsum":
        return "document", "summary"
    if dataset_name == "samsum":
        return "dialogue", "summary"
    raise ValueError(dataset_name)


def build_user_prompt(source: str, control: str | None = None, exemplars: list[dict[str, str]] | None = None) -> str:
    parts = []
    if control:
        parts.append(f"Control objective: {control}")
    if exemplars:
        parts.append("Function-vector anchor exemplars:")
        for i, ex in enumerate(exemplars, start=1):
            src = ex["source"][:650].replace("\n", " ").strip()
            smy = ex["summary"].replace("\n", " ").strip()
            parts.append(f"Example {i} Source: {src}")
            parts.append(f"Example {i} Summary: {smy}")
    parts.append("Now summarize the following input.")
    parts.append(f"Input: {source}")
    parts.append("Return only the summary.")
    return "\n\n".join(parts)


def evaluate_summary(summary: str, source: str, reference: str, rs: rouge_scorer.RougeScorer) -> dict[str, float]:
    scores = rs.score(reference, summary)
    summary_wc = len(normalize_tokens(summary))
    source_wc = len(normalize_tokens(source))
    ref_wc = max(1, len(normalize_tokens(reference)))
    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
        "summary_wc": float(summary_wc),
        "source_wc": float(source_wc),
        "reference_wc": float(ref_wc),
        "length_ratio_ref": float(summary_wc / ref_wc),
        "compression_ratio": float(summary_wc / max(1, source_wc)),
        "extractive_trigram_overlap": trigram_overlap(summary, source),
    }


def control_spec() -> dict[str, str]:
    return {
        "short": "Produce a concise summary in 35-50 words.",
        "long": "Produce a detailed summary in 110-150 words.",
        "extractive": "Produce an extractive-style summary that reuses key source phrases directly.",
        "abstractive": "Produce an abstractive summary with paraphrasing and minimal phrase copying.",
    }


def compliance(row: pd.Series) -> int:
    t = row["target"]
    wc = row["summary_wc"]
    ex = row["extractive_trigram_overlap"]
    if t == "short":
        return int(wc <= 55)
    if t == "long":
        return int(wc >= 95)
    if t == "extractive":
        return int(ex >= 0.20)
    if t == "abstractive":
        return int(ex <= 0.12)
    return 0


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)

    root = Path(__file__).resolve().parents[1]
    results_dir = root / "results"
    plots_dir = results_dir / "plots"
    results_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    text_cache = APICache(results_dir / "api_text_cache.jsonl")
    emb_cache = APICache(results_dir / "api_embedding_cache.jsonl")
    api = OpenAIWrapper(cfg, text_cache, emb_cache)

    datasets_cfg = ["cnn_dailymail_3_0_0", "xsum", "samsum"]
    rs = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    system_prompt = (
        "You are a careful summarization assistant. Preserve important facts and avoid fabrication. "
        "Follow control instructions exactly when provided."
    )

    # Step 1: build vector training pairs from CNN/DailyMail train split.
    cnn = load_from_disk(str(root / "datasets" / "cnn_dailymail_3_0_0"))
    train_df = cnn["train"].to_pandas().sample(n=cfg.vector_train_size, random_state=cfg.seed).reset_index(drop=True)

    ctrl = control_spec()
    vector_rows: list[dict[str, Any]] = []
    print("Generating contrastive summaries for vector construction...")
    for i, row in tqdm(train_df.iterrows(), total=len(train_df)):
        source = row["article"]
        for target in ["short", "long", "extractive", "abstractive"]:
            prompt = build_user_prompt(source, control=ctrl[target])
            summary = api.summarize(system_prompt, prompt)
            emb = api.embed(summary)
            vector_rows.append(
                {
                    "train_id": int(i),
                    "target": target,
                    "source": source,
                    "summary": summary,
                    "embedding": emb.tolist(),
                }
            )

    vector_df = pd.DataFrame(vector_rows)
    vector_df.to_json(results_dir / "vector_training_outputs.jsonl", orient="records", lines=True)

    # Step 2: compute function-vector-like directions and pole centroids.
    grouped = {t: np.vstack(vector_df[vector_df["target"] == t]["embedding"].values) for t in ctrl.keys()}
    centroids = {t: grouped[t].mean(axis=0) for t in grouped}
    vectors = {
        "length": centroids["short"] - centroids["long"],
        "style": centroids["extractive"] - centroids["abstractive"],
    }

    with (results_dir / "function_vectors.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "centroids": {k: v.tolist() for k, v in centroids.items()},
                "vectors": {k: v.tolist() for k, v in vectors.items()},
                "config": cfg.__dict__,
            },
            f,
            indent=2,
        )

    # Step 3: evaluate across datasets and conditions.
    eval_rows: list[dict[str, Any]] = []
    pool_by_target = {
        t: vector_df[vector_df["target"] == t][["source", "summary", "embedding"]].to_dict("records")
        for t in ctrl.keys()
    }

    print("Running evaluation conditions...")
    for ds_name in datasets_cfg:
        ds = load_from_disk(str(root / "datasets" / ds_name))["test"]
        text_col, ref_col = dataset_text_fields(ds_name)
        sample_df = ds.to_pandas().sample(n=cfg.eval_per_dataset, random_state=cfg.seed).reset_index(drop=True)

        for i, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc=ds_name):
            source = str(row[text_col])
            reference = str(row[ref_col])
            doc_emb = api.embed(source[:7000])

            # no-control baseline
            base_prompt = build_user_prompt(source, control=None)
            base_summary = api.summarize(system_prompt, base_prompt)
            m = evaluate_summary(base_summary, source, reference, rs)
            eval_rows.append(
                {
                    "dataset": ds_name,
                    "example_id": f"{ds_name}_{i}",
                    "target": "none",
                    "condition": "no_control",
                    "summary": base_summary,
                    "reference": reference,
                    "source": source,
                    **m,
                }
            )

            for target in ["short", "long", "extractive", "abstractive"]:
                # prompt-only condition
                po_prompt = build_user_prompt(source, control=ctrl[target])
                po_summary = api.summarize(system_prompt, po_prompt)
                m_po = evaluate_summary(po_summary, source, reference, rs)
                eval_rows.append(
                    {
                        "dataset": ds_name,
                        "example_id": f"{ds_name}_{i}",
                        "target": target,
                        "condition": "prompt_only",
                        "summary": po_summary,
                        "reference": reference,
                        "source": source,
                        **m_po,
                    }
                )

                # vector-steered: select exemplars aligned with target centroid and nearest doc embedding.
                cand = pool_by_target[target]
                scored = []
                for c in cand:
                    s_emb = np.array(c["embedding"], dtype=np.float32)
                    score = 0.7 * cosine(doc_emb, api.embed(c["source"][:7000])) + 0.3 * cosine(
                        s_emb, centroids[target]
                    )
                    scored.append((score, c))
                scored.sort(key=lambda x: x[0], reverse=True)
                exemplars = [x[1] for x in scored[: cfg.exemplar_count]]

                vs_prompt = build_user_prompt(source, control=ctrl[target], exemplars=exemplars)
                vs_summary = api.summarize(system_prompt, vs_prompt)
                m_vs = evaluate_summary(vs_summary, source, reference, rs)
                eval_rows.append(
                    {
                        "dataset": ds_name,
                        "example_id": f"{ds_name}_{i}",
                        "target": target,
                        "condition": "vector_steered",
                        "summary": vs_summary,
                        "reference": reference,
                        "source": source,
                        **m_vs,
                    }
                )

    eval_df = pd.DataFrame(eval_rows)
    eval_df["compliance"] = eval_df.apply(compliance, axis=1)
    eval_df.to_csv(results_dir / "eval_outputs.csv", index=False)
    eval_df.to_json(results_dir / "eval_outputs.jsonl", orient="records", lines=True)

    # default constraints inferred from no-control outputs.
    defaults = (
        eval_df[eval_df["condition"] == "no_control"]
        .groupby("dataset")[["summary_wc", "extractive_trigram_overlap", "compression_ratio", "rougeL"]]
        .mean()
        .reset_index()
    )
    defaults.to_csv(results_dir / "default_constraints.csv", index=False)

    run_meta = {
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "not_set"),
        "seed": cfg.seed,
        "model_primary": cfg.model_primary,
        "model_fallback": cfg.model_fallback,
        "embedding_model": cfg.embedding_model,
        "temperature": cfg.temperature,
        "max_output_tokens": cfg.max_output_tokens,
        "vector_train_size": cfg.vector_train_size,
        "eval_per_dataset": cfg.eval_per_dataset,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
    }
    with (results_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    print("Saved outputs to results/")


if __name__ == "__main__":
    main()
