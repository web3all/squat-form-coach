import argparse
import itertools
import random
from pathlib import Path

import torch

from squatform.feedback.annotate import read_jsonl
from squatform.feedback.feedback_model import (FEEDBACK_MODEL_ID, apply_lora, encode_example, load_feedback_processor,
                                               train_feedback_model)


def load_image(image_path):
    from PIL import Image
    return Image.open(image_path).convert("RGB")


def seeded_epoch_shuffle(records, seed):
    epoch_counter = itertools.count()

    def next_epoch_order():
        epoch_order = list(records)
        random.Random(seed + next(epoch_counter)).shuffle(epoch_order)
        return epoch_order

    return next_epoch_order


def main():
    from transformers import AutoModelForImageTextToText

    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--model-id", type=Path, default=FEEDBACK_MODEL_ID)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    processor = load_feedback_processor(args.model_id)
    model = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device)
    model = apply_lora(model, 16, 32)
    model.print_trainable_parameters()
    examples = read_jsonl(args.examples)

    def encoded(epoch_examples):
        def iterate():
            for example in epoch_examples:
                structured_input = None if args.image_only else example["structured_input"]
                yield encode_example(processor, load_image(example["image_path"]), structured_input, example["target_text"])
        return iterate

    train_examples = [example for example in examples if example["split"] == "train"]
    val_examples = [example for example in examples if example["split"] == "val"]

    def save_adapter(trained):
        processor.save_pretrained(args.out_dir)
        trained.save_pretrained(args.out_dir)

    train_feedback_model(model, encoded(seeded_epoch_shuffle(train_examples, 0)), encoded(lambda: val_examples),
                         3, 2e-4, 8, device, save_best=save_adapter,
                         steps_per_epoch=len(train_examples))

    print(f"saved adapter to {args.out_dir}")

if __name__ == "__main__":
    main()
