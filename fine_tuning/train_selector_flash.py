#!/usr/bin/env python3
"""Fine-tune Gemini 1.5 Flash as binary selector via Vertex AI SFT.

Platform: Google Cloud Vertex AI
Requires: training data uploaded to GCS via upload_to_gcs.py
"""

import argparse
import sys
from pathlib import Path

import yaml
import vertexai
from vertexai.tuning import sft

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.logger import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finetune_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)["flash"]

    vertexai.init(
        project=config["vertex_ai_project"],
        location=config["vertex_ai_location"],
    )

    logger.info(f"Starting Vertex AI SFT job")
    logger.info(f"  Source model: {config['source_model']}")
    logger.info(f"  Train dataset: {config['train_dataset_gcs']}")
    logger.info(f"  Val dataset: {config['val_dataset_gcs']}")

    job = sft.train(
        source_model=config["source_model"],
        train_dataset=config["train_dataset_gcs"],
        validation_dataset=config["val_dataset_gcs"],
        epochs=config["epochs"],
        adapter_size=config["adapter_size"],
        learning_rate_multiplier=config["learning_rate_multiplier"],
        tuned_model_display_name=config["tuned_model_display_name"],
    )

    logger.info(f"Tuning job completed")
    logger.info(f"Tuned model name: {job.tuned_model_name}")
    logger.info(f"Add to configs/config.yaml as: vertex_tuned_model_name: {job.tuned_model_name}")


if __name__ == "__main__":
    main()
