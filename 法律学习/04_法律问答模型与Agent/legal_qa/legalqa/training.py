"""Reviewed-data gate and optional real QLoRA training; no samples are fabricated."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from .corpus import Corpus


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def audit_data(corpus, train, dev, blind):
    errors, counts, groups, fingerprints, sample_ids = [], {}, {}, {}, set()
    required = {"sample_id", "group_id", "origin", "messages", "evidence_ids", "snapshot_id", "review"}
    for split, path in (("train", train), ("dev", dev), ("blind", blind)):
        records = read_jsonl(path)
        counts[split] = len(records)
        if not records:
            errors.append(f"{split}:empty_split")
        for index, item in enumerate(records, 1):
            prefix = f"{split}:{index}:"
            if not isinstance(item, dict) or set(item) != required:
                errors.append(prefix+"sample_schema_mismatch")
                continue
            for field in ("sample_id", "group_id", "origin"):
                if not isinstance(item[field], str) or not item[field].strip():
                    errors.append(prefix+"invalid_"+field)
            if not all(isinstance(item[field], str) for field in ("sample_id", "group_id")):
                continue
            if item["sample_id"] in sample_ids:
                errors.append(prefix+"duplicate_sample_id")
            sample_ids.add(item["sample_id"])
            group = item["group_id"]
            if group in groups and groups[group] != split:
                errors.append(prefix+"group_leakage")
            groups[group] = split
            if item["snapshot_id"] != corpus.snapshot_id:
                errors.append(prefix+"snapshot_mismatch")
            review = item["review"]
            if not isinstance(review, dict) or set(review) != {"status", "reviewer_id", "pii_status", "usage_basis", "legal_review_status"}:
                errors.append(prefix+"review_metadata_missing")
            elif review["status"] != "approved" or review["legal_review_status"] != "approved" or review["pii_status"] not in ("redacted", "no_personal_data") or not all(isinstance(review[key], str) and review[key].strip() for key in ("reviewer_id", "usage_basis")):
                errors.append(prefix+"review_not_approved")
            ids = item["evidence_ids"]
            if not isinstance(ids, list) or not ids:
                errors.append(prefix+"evidence_ids_missing")
            else:
                for key in ids:
                    if not isinstance(key, str) or key not in corpus.articles:
                        errors.append(prefix+"unknown_evidence_id")
                    elif corpus.live_integrity(corpus.get(key)):
                        errors.append(prefix+"evidence_integrity_failed")
            messages = item["messages"]
            if not isinstance(messages, list) or not messages:
                errors.append(prefix+"messages_missing")
                continue
            first_user, has_assistant = None, False
            for message in messages:
                if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] not in ("system", "user", "assistant", "tool") or not isinstance(message["content"], str) or not message["content"].strip():
                    errors.append(prefix+"message_schema_mismatch")
                    continue
                if message["role"] == "user" and first_user is None:
                    first_user = message["content"]
                has_assistant |= message["role"] == "assistant"
            if first_user is None or not has_assistant:
                errors.append(prefix+"user_or_assistant_missing")
            else:
                normalized = re.sub(r"\s+", "", unicodedata.normalize("NFKC", first_user)).lower()
                fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
                if fingerprint in fingerprints and fingerprints[fingerprint] != split:
                    errors.append(prefix+"question_duplicate_across_splits")
                fingerprints[fingerprint] = split
    return {"passed": not errors, "counts": counts, "errors": errors, "snapshot_id": corpus.snapshot_id,
            "scope": "字段、分组、精确问题去重和依据完整性检查；元数据不能替代人工审阅或语义泄漏检查。"}


def tokenize_assistant_turns(tokenizer, messages, maximum):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
    if len(ids) > maximum:
        raise ValueError("training_sample_too_long: split or revise it, never truncate authoritative evidence")
    labels = [-100] * len(ids)
    previous = 0
    for index, message in enumerate(messages):
        prefix = tokenizer.apply_chat_template(messages[:index+1], tokenize=True, add_generation_prompt=False, enable_thinking=False)
        if ids[:len(prefix)] != prefix or len(prefix) < previous:
            raise ValueError("chat_template_prefix_unstable")
        if message["role"] == "assistant":
            labels[previous:len(prefix)] = ids[previous:len(prefix)]
        previous = len(prefix)
    if all(label == -100 for label in labels):
        raise ValueError("no_assistant_training_tokens")
    return {"input_ids": ids, "attention_mask": [1]*len(ids), "labels": labels}


def main():
    parser = ArgumentParser(description="QLoRA gated by reviewed, disjoint data")
    for name in ("root", "db", "train", "dev", "blind", "model", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/qlora.json"))
    args = parser.parse_args()
    corpus = Corpus(args.db, args.root)
    audit = audit_data(corpus, args.train, args.dev, args.blind)
    if not audit["passed"]:
        raise ValueError(json.dumps(audit, ensure_ascii=False))
    config = json.loads(args.config.read_text())
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("training_output_must_be_empty")
    import torch
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available():
        raise ValueError("QLoRA requires a usable CUDA GPU; none is visible")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    train_tokens = [tokenize_assistant_turns(tokenizer, item["messages"], config["max_seq_length"]) for item in read_jsonl(args.train)]
    dev_tokens = [tokenize_assistant_turns(tokenizer, item["messages"], config["max_seq_length"]) for item in read_jsonl(args.dev)]

    class Samples(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, index):
            return self.data[index]

    def collate(samples):
        length = max(len(sample["input_ids"]) for sample in samples)
        return {key: torch.tensor([sample[key]+[pad]*(length-len(sample[key])) for sample in samples])
                for key, pad in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0), ("labels", -100))}

    compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=False, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute))
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
                                          target_modules=config["target_modules"], bias="none", task_type="CAUSAL_LM"))
    arguments = TrainingArguments(output_dir=str(args.output), num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["micro_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"], learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"], weight_decay=config["weight_decay"], lr_scheduler_type="cosine",
        optim="paged_adamw_8bit", bf16=compute == torch.bfloat16, fp16=compute == torch.float16,
        gradient_checkpointing=True, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        logging_steps=10, report_to="none", seed=config["seed"], data_seed=config["seed"], remove_unused_columns=False)
    trainer = Trainer(model=model, args=arguments, train_dataset=Samples(train_tokens), eval_dataset=Samples(dev_tokens), data_collator=collate)
    trainer.train()
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    (args.output / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    (args.output / "training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
