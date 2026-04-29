# Assignment 10 - Pinecone Airflow Pipeline

## Overview

This project implements a Pinecone vector search workflow as an Apache Airflow DAG. The pipeline downloads a Medium articles dataset, preprocesses it, creates a Pinecone index, generates sentence embeddings, upserts vectors into Pinecone, and runs a semantic search query — all as orchestrated Airflow tasks.

## Pipeline Steps

1. Download the Medium articles CSV from S3
2. Preprocess the data and write a clean JSONL input file
3. Create a Pinecone serverless index if it does not already exist
4. Encode article text into sentence embeddings and upsert vectors into Pinecone
5. Run a semantic search query against the Pinecone index and save results

## Tech Stack

- Apache Airflow
- Python
- Pinecone
- sentence-transformers
- Docker Compose
- pandas
- requests

## Project Structure

```
dags/pinecone_medium_pipeline.py   # Airflow DAG with all pipeline tasks
docker-compose-mlflow.yaml         # Docker Compose configuration
README.md
```

## Airflow Variables

The following Airflow Variables must be set before running the DAG (Admin > Variables in the Airflow UI):

| Variable | Description |
|---|---|
| `PINECONE_API_KEY` | Your Pinecone API key |
| `PINECONE_INDEX_NAME` | Name of the Pinecone index to create or use |

## Dataset

The pipeline uses a Medium articles CSV hosted at:

```
https://s3-geospatial.s3.us-west-2.amazonaws.com/medium_data.csv
```

The file is downloaded at runtime by the first DAG task and saved to `/opt/airflow/data/medium_data.csv` inside the container.

## How to Run

1. Start Docker Desktop
2. Start the stack:
   ```bash
   docker compose -f docker-compose-mlflow.yaml up
   ```
3. Open the Airflow UI at [http://localhost:8081](http://localhost:8081)
4. Go to Admin > Variables and add `PINECONE_API_KEY` and `PINECONE_INDEX_NAME`
5. Trigger the DAG `pinecone_medium_pipeline` manually
6. Monitor task logs for each step in the Airflow UI

## DAG Tasks

| Task | Description |
|---|---|
| `download_medium_data` | Downloads the Medium CSV from S3 and saves it locally |
| `preprocess_medium_data` | Cleans the data and writes a JSONL file for vector ingestion |
| `create_pinecone_index` | Creates the Pinecone serverless index if it does not exist |
| `embed_and_upsert` | Generates sentence embeddings and upserts vectors into Pinecone |
| `query_pinecone` | Encodes a query, runs semantic search, and saves results to JSON |

## Example Search Query

The `query_pinecone` task runs the following query against the index:

```
what is ethics in AI
```

Results are saved to `/opt/airflow/data/search_results.json` inside the container.

## Submission Note

Screenshots and report materials for this assignment are submitted separately and are not included in this repository.

## GitHub Repository

[https://github.com/farzaandalwai/assignment10](https://github.com/farzaandalwai/assignment10)
