"""
Pinecone Medium Pipeline — Airflow DAG
=======================================
Ingests the Medium articles dataset and prepares it for vector search.

Stages:
  1. download_medium_data    – fetch CSV from S3 and save to disk
  2. preprocess_medium_data  – clean, build metadata, write JSONL
  3. create_pinecone_index   – create index (serverless, dotproduct, dim=384) if absent
  4. embed_and_upsert        – encode text with MiniLM-L6-v2, upsert vectors to Pinecone
  5. query_pinecone          – encode query, run top-5 search, save results to JSON
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta

import pandas as pd
import requests
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

from airflow.decorators import dag, task
from airflow.models import Variable

DATA_DIR        = "/opt/airflow/data"
RAW_CSV         = f"{DATA_DIR}/medium_data.csv"
PROCESSED_JSONL = f"{DATA_DIR}/medium_input.jsonl"
SOURCE_URL      = "https://s3-geospatial.s3.us-west-2.amazonaws.com/medium_data.csv"
MAX_ROWS        = 200

logger = logging.getLogger(__name__)


@dag(
    dag_id       = "pinecone_medium_pipeline",
    description  = "Download and preprocess Medium articles for Pinecone vector search",
    schedule     = None,
    start_date   = datetime(2026, 4, 1),
    catchup      = False,
    default_args = {
        "owner":       "ml-team",
        "retries":     1,
        "retry_delay": timedelta(minutes=2),
    },
    tags = ["mlops", "nlp", "pinecone"],
)
def pinecone_medium_pipeline():

    # ── 1. Download raw CSV ───────────────────────────────────────────────────

    @task()
    def download_medium_data() -> str:
        os.makedirs(DATA_DIR, exist_ok=True)

        response = requests.get(SOURCE_URL, timeout=60)
        response.raise_for_status()

        with open(RAW_CSV, "wb") as f:
            f.write(response.content)

        df = pd.read_csv(RAW_CSV)
        logger.info("Saved file  : %s", RAW_CSV)
        logger.info("Row count   : %d", len(df))
        logger.info("Columns     : %s", df.columns.tolist())

        return RAW_CSV

    # ── 2. Preprocess and write JSONL ─────────────────────────────────────────

    @task()
    def preprocess_medium_data(raw_path: str) -> str:
        df = pd.read_csv(raw_path)

        df = df.fillna("")

        if "id" not in df.columns:
            df["id"] = df.index.astype(str)
        else:
            df["id"] = df["id"].astype(str)

        title    = df.get("title",    pd.Series([""] * len(df))).astype(str).str.strip()
        subtitle = df.get("subtitle", pd.Series([""] * len(df))).astype(str).str.strip()

        df["metadata"] = [
            {"title": (t + " " + s).strip()}
            for t, s in zip(title, subtitle)
        ]
        df["text"] = df["metadata"].apply(lambda m: m["title"])

        df = df[df["text"] != ""].reset_index(drop=True)
        df = df.head(MAX_ROWS)

        os.makedirs(DATA_DIR, exist_ok=True)
        with open(PROCESSED_JSONL, "w") as f:
            for _, row in df.iterrows():
                record = {
                    "id":       row["id"],
                    "text":     row["text"],
                    "metadata": row["metadata"],
                }
                f.write(json.dumps(record) + "\n")

        logger.info("Processed output : %s", PROCESSED_JSONL)
        logger.info("Processed rows   : %d", len(df))

        return PROCESSED_JSONL

    # ── 3. Create Pinecone index ──────────────────────────────────────────────

    @task()
    def create_pinecone_index(jsonl_path: str) -> dict:
        api_key    = Variable.get("PINECONE_API_KEY")
        index_name = Variable.get("PINECONE_INDEX_NAME")

        pc             = Pinecone(api_key=api_key)
        existing_names = [idx.name for idx in pc.list_indexes()]
        logger.info("Existing indexes : %s", existing_names)

        if index_name not in existing_names:
            logger.info("Creating index '%s' ...", index_name)
            pc.create_index(
                name      = index_name,
                dimension = 384,
                metric    = "dotproduct",
                spec      = ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        else:
            logger.info("Index '%s' already exists — skipping creation", index_name)

        while not pc.describe_index(index_name).status["ready"]:
            logger.info("Waiting for index '%s' to become ready ...", index_name)
            time.sleep(5)

        logger.info("Index '%s' is ready", index_name)
        return {"index_name": index_name}

    # ── 4. Embed and upsert to Pinecone ──────────────────────────────────────

    @task()
    def embed_and_upsert(index_info: dict) -> dict:
        api_key    = Variable.get("PINECONE_API_KEY")
        index_name = Variable.get("PINECONE_INDEX_NAME")

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

        records = []
        with open(PROCESSED_JSONL, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        logger.info("Total records read : %d", len(records))

        pc    = Pinecone(api_key=api_key)
        index = pc.Index(index_name)

        batch_size  = 50
        total_count = 0
        for i in range(0, len(records), batch_size):
            batch   = records[i : i + batch_size]
            texts   = [r["text"] for r in batch]
            vectors = model.encode(texts, show_progress_bar=False).tolist()

            upsert_batch = [
                {
                    "id":       r["id"],
                    "values":   vec,
                    "metadata": r["metadata"],
                }
                for r, vec in zip(batch, vectors)
            ]
            index.upsert(vectors=upsert_batch)
            total_count += len(upsert_batch)
            logger.info(
                "Upserted batch %d-%d  (running total: %d)",
                i + 1, i + len(batch), total_count,
            )

        logger.info("Total vectors upserted : %d", total_count)
        return {"upserted_count": total_count}

    # ── 5. Query Pinecone ─────────────────────────────────────────────────────

    @task()
    def query_pinecone(upsert_info: dict) -> dict:
        QUERY_TEXT   = "what is ethics in AI"
        RESULTS_FILE = f"{DATA_DIR}/search_results.json"
        TOP_K        = 5

        api_key    = Variable.get("PINECONE_API_KEY")
        index_name = Variable.get("PINECONE_INDEX_NAME")

        model     = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        query_vec = model.encode(QUERY_TEXT).tolist()

        pc    = Pinecone(api_key=api_key)
        index = pc.Index(index_name)

        logger.info("Query text : %s", QUERY_TEXT)
        response = index.query(vector=query_vec, top_k=TOP_K, include_metadata=True)

        results = []
        for match in response.matches:
            title = match.metadata.get("title", "") if match.metadata else ""
            logger.info("  score=%.4f  title=%s", match.score, title)
            results.append({"id": match.id, "score": match.score, "title": title})

        os.makedirs(DATA_DIR, exist_ok=True)
        with open(RESULTS_FILE, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to : %s", RESULTS_FILE)

        return {"search_results_file": RESULTS_FILE, "top_k": TOP_K}

    # ── Wire the DAG ──────────────────────────────────────────────────────────

    raw         = download_medium_data()
    processed   = preprocess_medium_data(raw)
    index_info  = create_pinecone_index(processed)
    upsert_info = embed_and_upsert(index_info)
    query_pinecone(upsert_info)


pinecone_medium_pipeline()
