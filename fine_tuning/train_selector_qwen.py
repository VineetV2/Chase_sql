#!/usr/bin/env python3
"""Fine-tune Qwen2.5-Coder as binary selector for CHASE-SQL.

Platform: NJIT Wulver HPC (A100)
4-bit quantization, LoRA, device_map="auto"
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
import jsonlines
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.logger import get_logger

logger = get_logger(__name__)

SELECTION_PROMPT_TEMPLATE = """Given a question and two SQL queries, which one is more likely correct?
Answer with only the letter A or B. No explanation.

Question: {question}
Evidence: {evidence}
Schema: {schema}

SQL A: {sql_a}
Result A (first 5 rows): {result_a}

SQL B: {sql_b}
Result B (first 5 rows): {result_b}"""


def load_pairs(path: str) -> list:
    pairs = []
    with jsonlines.open(path) as reader:
        for item in reader:
            pairs.append(item)
    return pairs


def format_for_training(pairs: list, tokenizer) -> list:
    """Format pairs into Qwen chat template."""
    formatted = []
    for p in pairs:
        user_msg = SELECTION_PROMPT_TEMPLATE.format(
            question=p["question"],
            evidence=p.get("evidence", ""),
            schema=p["schema"],
            sql_a=p["sql_a"],
            result_a=p["result_a"],
            sql_b=p["sql_b"],
            result_b=p["result_b"],
        )
        messages = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": p["label"]},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        formatted.append({"text": text})
    return formatted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/finetune_config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)["qwen"]

    base_model = config["base_model"]
    output_dir = config["output_dir"]

    logger.info(f"Loading base model: {base_model}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Load and format data
    train_pairs = load_pairs(config["dataset_train"])
    val_pairs = load_pairs(config["dataset_val"])

    train_formatted = format_for_training(train_pairs, tokenizer)
    val_formatted = format_for_training(val_pairs, tokenizer)

    def tokenize(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            max_length=config["max_seq_length"],
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    train_dataset = Dataset.from_list(train_formatted).map(
        tokenize, remove_columns=["text"]
    )
    val_dataset = Dataset.from_list(val_formatted).map(
        tokenize, remove_columns=["text"]
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        fp16=config["fp16"],
        save_steps=config["save_steps"],
        eval_steps=config["eval_steps"],
        eval_strategy="steps",
        save_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    logger.info("Starting training...")
    trainer.train()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Model saved to {output_dir}")


if __name__ == "__main__":
    main()
