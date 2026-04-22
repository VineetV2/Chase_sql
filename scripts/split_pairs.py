import jsonlines
import random

with jsonlines.open("data/finetune/raw_pairs.jsonl") as r:
    pairs = list(r)
random.shuffle(pairs)
split = int(len(pairs) * 0.8)
with jsonlines.open("data/finetune/train_pairs.jsonl", "w") as w:
    for p in pairs[:split]:
        w.write(p)
with jsonlines.open("data/finetune/val_pairs.jsonl", "w") as w:
    for p in pairs[split:]:
        w.write(p)
print(f"Train: {split}, Val: {len(pairs)-split}")
