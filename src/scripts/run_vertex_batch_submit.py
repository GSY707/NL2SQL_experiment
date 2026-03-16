"""
Submit true Vertex Gemini batch jobs for NL2SQL prompts.

This script supports prompt preparation + optional submission for strategies that
can be expressed as a single LLM request per sample:
  - baseline_direct
  - baseline_fewshot

Compared with run_batch_test --batch (high-concurrency online calls), this script
uses Vertex batch jobs backed by GCS input/output, which is suitable for cost-
oriented asynchronous processing.

Examples:
  # 1) Prepare local JSONL requests only
  python -m src.scripts.run_vertex_batch_submit \
    --dataset spider \
    --strategy baseline_direct \
    --model gemini-3.1-flash-lite-preview \
    --samples 20

  # 2) Prepare + upload + submit
  python -m src.scripts.run_vertex_batch_submit \
    --dataset spider \
    --strategy baseline_direct \
    --model gemini-3.1-flash-lite-preview \
    --samples 20 \
    --input-uri gs://your-bucket/nl2sql/requests/ \
    --output-uri-prefix gs://your-bucket/nl2sql/outputs/ \
    --project-id your-project-id \
    --location us-central1 \
    --upload --submit --wait
"""

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from typing import Any

import yaml
from google import genai
from google.genai import types

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader.factory import DataLoaderFactory
from src.strategies.baseline_direct import DirectBaseline
from src.strategies.baseline_fewshot import FewShotBaseline
from src.strategies.prompt_builder import PromptBuilder

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

SUPPORTED_STRATEGIES = {"baseline_direct", "baseline_fewshot"}


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_vertex_api_key(keys_path: str) -> str:
    keys = _load_yaml(keys_path)
    api_key = keys.get("api_keys", {}).get("vertex_custom")
    if not api_key:
        raise ValueError("Missing 'api_keys.vertex_custom' in keys.yaml")
    return api_key


def _build_effective_config(
    config: dict[str, Any],
    samples: int,
    seed: int,
    difficulties: list[str] | None,
) -> dict[str, Any]:
    effective = dict(config)
    sampling = dict(effective.get("sampling", {}))
    sampling["enabled"] = True
    sampling["n_per_difficulty"] = samples
    sampling["seed"] = seed
    if difficulties:
        sampling["difficulties"] = difficulties
    effective["sampling"] = sampling
    return effective


def _build_request_object(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    top_p: float,
    max_output_tokens: int,
) -> dict[str, Any]:
    request = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt}],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
            "topP": top_p,
            "maxOutputTokens": max_output_tokens,
        },
    }
    if system_prompt:
        request["systemInstruction"] = {
            "parts": [{"text": system_prompt}],
        }
    return request


def _request_hash(request_obj: dict[str, Any]) -> str:
    canonical = json.dumps(
        request_obj,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _resolve_remote_input_uri(input_uri: str, local_path: str) -> str:
    if input_uri.endswith("/"):
        return f"{input_uri}{os.path.basename(local_path)}"
    return input_uri


def _ensure_gsutil() -> None:
    if shutil.which("gsutil") is None:
        raise RuntimeError(
            "gsutil not found in PATH. Install gcloud SDK or disable --upload."
        )


def _upload_to_gcs(local_path: str, remote_uri: str) -> None:
    _ensure_gsutil()
    subprocess.run(
        ["gsutil", "cp", local_path, remote_uri],
        check=True,
        capture_output=False,
        text=True,
    )


def _state_name(state_obj: Any) -> str:
    if hasattr(state_obj, "name"):
        return str(state_obj.name)
    return str(state_obj)


def _is_terminal_state(state_name: str) -> bool:
    upper = state_name.upper()
    terminal_markers = [
        "SUCCEEDED",
        "FAILED",
        "CANCELLED",
        "EXPIRED",
        "PAUSED",
    ]
    return any(marker in upper for marker in terminal_markers)


def _prepare_requests(
    dataset: str,
    strategy: str,
    model: str,
    samples: int,
    seed: int,
    difficulties: list[str] | None,
    config_path: str,
    path_config_path: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    config = _load_yaml(config_path)
    path_config = _load_yaml(path_config_path)

    effective_config = _build_effective_config(
        config=config,
        samples=samples,
        seed=seed,
        difficulties=difficulties,
    )

    bundle = DataLoaderFactory.load_dataset(
        dataset_name=dataset,
        paths=path_config,
        config=effective_config,
        apply_sampling=True,
    )

    if not bundle.samples:
        raise ValueError("No samples loaded for batch request preparation")

    if strategy == "baseline_direct":
        direct_strategy = DirectBaseline(config)
        fewshot_strategy = None
    elif strategy == "baseline_fewshot":
        direct_strategy = None
        fewshot_strategy = FewShotBaseline(config)
    else:
        raise ValueError(
            f"Unsupported strategy '{strategy}' for true batch mode. "
            f"Supported: {sorted(SUPPORTED_STRATEGIES)}"
        )

    request_lines: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for index, sample in enumerate(bundle.samples, start=1):
        if direct_strategy is not None:
            schema_text = direct_strategy._serialize_schema(sample, sample.question)
        else:
            assert fewshot_strategy is not None
            schema_text = fewshot_strategy._serialize_schema(sample, sample.question)

        if strategy == "baseline_direct":
            system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
                db_id=sample.db_id,
                schema=schema_text,
                question=sample.question,
            )
        else:
            assert fewshot_strategy is not None
            examples = fewshot_strategy._get_fewshot_examples(sample, config)
            system_prompt, user_prompt = PromptBuilder.build_fewshot_prompt(
                db_id=sample.db_id,
                schema=schema_text,
                question=sample.question,
                examples=examples,
            )

        request_obj = _build_request_object(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            top_p=1.0,
            max_output_tokens=1024,
        )

        request_lines.append({"request": request_obj})
        req_hash = _request_hash(request_obj)
        manifest_rows.append(
            {
                "line_no": index,
                "request_hash": req_hash,
                "sample_id": sample.sample_id,
                "db_id": sample.db_id,
                "difficulty": sample.difficulty,
                "question": sample.question,
                "gold_sql": sample.gold_sql,
                "db_path": sample.db_path,
            }
        )

    return request_lines, manifest_rows


def _write_jsonl(path: str, records: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare/submit Vertex Gemini batch jobs")
    parser.add_argument("--dataset", required=True, choices=["spider", "bird", "cosql", "spider2"])
    parser.add_argument("--strategy", required=True, choices=sorted(SUPPORTED_STRATEGIES))
    parser.add_argument("--model", required=True, help="Gemini model name, e.g. gemini-3.1-flash-lite-preview")
    parser.add_argument("--samples", type=int, default=100, help="Samples per difficulty")
    parser.add_argument("--difficulties", nargs="+", default=None, help="Optional difficulty filter")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--keys", default="keys.yaml")

    parser.add_argument(
        "--request-local-path",
        default=None,
        help="Local JSONL path for generated requests (default: log/batch_requests/...)",
    )

    parser.add_argument("--input-uri", default=None, help="GCS URI for batch input JSONL")
    parser.add_argument("--output-uri-prefix", default=None, help="GCS prefix for batch outputs")
    parser.add_argument("--project-id", default=None, help="GCP project ID")
    parser.add_argument("--location", default="us-central1", help="GCP location")

    parser.add_argument("--upload", action="store_true", help="Upload generated JSONL to --input-uri via gsutil cp")
    parser.add_argument("--submit", action="store_true", help="Submit batch job to Vertex")
    parser.add_argument("--wait", action="store_true", help="Wait until batch job reaches a terminal state")
    parser.add_argument("--poll-interval", type=int, default=60, help="Polling interval (seconds) when --wait is enabled")

    args = parser.parse_args()

    if args.submit and (not args.input_uri or not args.output_uri_prefix):
        parser.error("--submit requires both --input-uri and --output-uri-prefix")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{args.dataset}_{args.strategy}_{args.model}_{timestamp}"

    request_local_path = args.request_local_path or os.path.join(
        "log",
        "batch_requests",
        f"{base_name}.jsonl",
    )
    manifest_path = os.path.join("log", "batch_requests", f"{base_name}.manifest.json")

    logger.info("Preparing batch requests...")
    request_lines, manifest_rows = _prepare_requests(
        dataset=args.dataset,
        strategy=args.strategy,
        model=args.model,
        samples=args.samples,
        seed=args.seed,
        difficulties=args.difficulties,
        config_path=args.config,
        path_config_path=args.path_config,
    )

    _write_jsonl(request_local_path, request_lines)
    logger.info(f"Prepared {len(request_lines)} request lines")
    logger.info(f"Local request file: {request_local_path}")

    manifest: dict[str, Any] = {
        "created_at": datetime.now().isoformat(),
        "dataset": args.dataset,
        "strategy": args.strategy,
        "model": args.model,
        "samples_per_difficulty": args.samples,
        "seed": args.seed,
        "difficulties": args.difficulties,
        "request_local_path": request_local_path,
        "request_count": len(request_lines),
        "rows": manifest_rows,
    }

    remote_input_uri = None
    if args.input_uri:
        remote_input_uri = _resolve_remote_input_uri(args.input_uri, request_local_path)
        manifest["input_uri"] = remote_input_uri

    if args.upload:
        if not remote_input_uri:
            parser.error("--upload requires --input-uri")
        logger.info(f"Uploading request file to GCS: {remote_input_uri}")
        _upload_to_gcs(request_local_path, remote_input_uri)
        logger.info("Upload completed")

    if args.submit:
        api_key = _load_vertex_api_key(args.keys)
        client = genai.Client(
            vertexai=True,
            api_key=api_key,
            project=args.project_id,
            location=args.location,
        )

        if not remote_input_uri:
            parser.error("--submit requires --input-uri")

        logger.info("Submitting Vertex batch job...")
        cfg = types.CreateBatchJobConfig(
            display_name=base_name,
            dest=args.output_uri_prefix,
        )
        job = client.batches.create(
            model=args.model,
            src=remote_input_uri,
            config=cfg,
        )

        if not job.name:
            raise RuntimeError("Batch job created without a valid job name")
        job_name = job.name

        state = _state_name(job.state)
        logger.info(f"Batch job created: {job_name}")
        logger.info(f"Initial state: {state}")

        manifest["job"] = {
            "name": job_name,
            "state": state,
            "output_uri_prefix": args.output_uri_prefix,
            "project_id": args.project_id,
            "location": args.location,
            "submitted_at": datetime.now().isoformat(),
        }

        if args.wait:
            logger.info("Waiting for job completion...")
            while True:
                time.sleep(max(args.poll_interval, 5))
                job = client.batches.get(name=job_name)
                state = _state_name(job.state)
                logger.info(f"Current state: {state}")
                if _is_terminal_state(state):
                    break

            manifest["job"]["state"] = state
            manifest["job"]["finished_at"] = datetime.now().isoformat()
            if getattr(job, "error", None):
                manifest["job"]["error"] = str(job.error)

            if "SUCCEEDED" in state.upper():
                logger.info("Batch job finished successfully")
            else:
                logger.warning(f"Batch job finished with state: {state}")

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logger.info(f"Manifest saved: {manifest_path}")

    if not args.submit:
        logger.info(
            "Next step: upload JSONL to GCS and run this command again with --submit "
            "(optionally add --wait)."
        )


if __name__ == "__main__":
    main()
