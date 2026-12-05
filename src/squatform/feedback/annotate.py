import argparse
import csv
import json
from pathlib import Path


import numpy as np
import torch

from squatform.data import KeypointSet
from squatform.feedback.annotation import (AnnotationRejected, build_annotation_prompt, check_text_groupding,
                                           parse_annotation, render_feedback_text, required_cue_codes)
from squatform.feedback.corrections import describe_corrections
from squatform.feedback.text_metrics import KeywordJudge
from squatform.skeleton import PRESENT
from squatform.train_corrector import apply_corrector

REVIEW_VERDICTS = ("correct", "minor_issue", "wrong")


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path) as handle:
        lines = [line for line in handle if line.strip()]
    records = []
    for position, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if position == len(lines) - 1 and not line.endswith("\n"):
                break
            raise
    return records


def repair_last_line(path):
    content = path.read_bytes()
    fragment_start = content.rfind(b"\n") + 1
    try:
        json.loads(content[fragment_start:])
    except ValueError:
        with open(path, "r+b") as handle:
            handle.truncate(fragment_start)
        return
    with open(path, "ab") as handle:
        handle.write(b"\n")


def annotation_record(keypoint_set, index, correction_phrases, annotation):
    record = {
        "image_path": str(keypoint_set.image_path[index]), "split": str(keypoint_set.split[index]),
        "view": int(keypoint_set.view[index]), "labels": keypoint_set.labels[index].tolist(),
        "correction_phrases": correction_phrases, "summary": annotation.summary,
        "cues": [list(cue) for cue in annotation.cues], "feedback_text": render_feedback_text(annotation),
    }
    return record


def annotate_set(keypoint_set, corrector, generator, out_path, rejections_path, device, max_attempts=2, limit=None, seed=0, only_images=None, fix_config=None):
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rejections_path.parent.mkdir(parents=True, exist_ok=True)
    repair_last_line(out_path)
    repair_last_line(rejections_path)
    already_done = {record["image_path"] for record in read_jsonl(out_path)}
    errors = (keypoint_set.labels == PRESENT).astype(np.int8)
    corrected = apply_corrector(corrector, keypoint_set.keypoints, errors, device)
    visit_order = range(len(keypoint_set)) if limit is None else np.random.default_rng(seed).permutation(len(keypoint_set))
    text_judge = KeywordJudge()
    accepted = rejected = 0
    with open(out_path, "a") as accepted_file, open(rejections_path, "a") as rejected_file:
        for index in visit_order:
            image_path = str(keypoint_set.image_path[index])
            if image_path in already_done or (only_images is not None and image_path in only_images):
                continue
            if limit is not None and accepted + rejected >= limit:
                break
            labels = keypoint_set.labels[index]
            phrases = describe_corrections(keypoint_set.keypoints[index], corrected[index], errors[index])
            prompt = build_annotation_prompt(int(keypoint_set.view[index]), labels, phrases)
            required_codes = required_cue_codes(labels)
            retry_request = (f"Reply with JSON only, with exactly one cue for each of: {', '.join(required_codes)}."
                             if required_codes else "Reply with JSON only.")
            torch.manual_seed(seed + int(index))
            last_reason = ""
            for _ in range(max_attempts):
                attempt_promt = f"{prompt}\nYour previous replay was rejected: {last_reason}. {retry_request}" if last_reason else prompt
                raw_output = generator.generate(attempt_promt, image_path)
                try:
                    annotation = parse_annotation(raw_output, labels)
                    check_text_groupding(render_feedback_text(annotation), labels, text_judge)
                except AnnotationRejected as rejection:
                    last_reason = str(rejection)
                    continue
                accepted_file.write(json.dumps(annotation_record(keypoint_set, index, phrases, annotation)) + "\n")
                accepted_file.flush()
                accepted += 1
                break
            else:
                rejected_file.write(json.dumps({"image_path": image_path, "reason": last_reason, "raw_output": raw_output}) + "\n")
                rejected_file.flush()
                rejected += 1
    return accepted, rejected


def revalidate_rejections(keypoint_set, corrector, out_path, rejections_path, device, fix_config=None):
    repair_last_line(out_path)
    already_done = {record["image_path"] for record in read_jsonl(out_path)}
    last_reply = {record["image_path"]: record["raw_output"] for record in read_jsonl(rejections_path)
                  if record["image_path"] not in already_done}
    index_by_path = {str(image_path): index for index, image_path in enumerate(keypoint_set.image_path)}
    unknown = sorted(set(last_reply) - set(index_by_path))
    if unknown:
        raise ValueError(f"{len(unknown)} images in {rejections_path} are not in the keypoint set, e.g. {unknown[0]}")
    errors = (keypoint_set.labels == PRESENT).astype(np.int8)
    corrected = apply_corrector(corrector, keypoint_set.keypoints, errors, device)
    text_judge = KeywordJudge()
    added = 0
    with open(out_path, "a") as accepted_file:
        for image_path, raw_output in last_reply.items():
            index = index_by_path[image_path]
            labels = keypoint_set.labels[index]
            try:
                annotation = parse_annotation(raw_output, labels)
                check_text_groupding(render_feedback_text(annotation), labels, text_judge)
            except AnnotationRejected:
                continue
            phrases = describe_corrections(keypoint_set.keypoints[index], corrected[index], errors[index])
            accepted_file.write(json.dumps(annotation_record(keypoint_set, index, phrases, annotation)) + "\n")
            accepted_file.flush()
            added += 1
    return added


def read_image_list(list_path, keypoint_set):
    listed = {line.strip() for line in list_path.read_text().splitlines() if line.strip()}
    unknown = sorted(listed - {str(image_path) for image_path in keypoint_set.image_path})
    if unknown:
        raise ValueError(f"{len(unknown)} listed images are not in the keypoint set, e.g. {unknown[0]}")
    return listed


def export_review_sample(annotation_path, out_csv, sample_size=150, seed=0):
    records = read_jsonl(annotation_path)
    order = np.random.default_rng(seed).permutation(len(records))[:sample_size]
    with open(out_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_path", "labels", "feedback_text", "verdict"])
        for position in order:
            record = records[position]
            writer.writerow([record["image_path"], " ".join(map(str, record["labels"])), record["feedback_text"], ""])
    return len(order)


def review_summary(reviewed_csv):
    with open(reviewed_csv, newline="") as handle:
        verdicts = [row["verdict"].strip() for row in csv.DictReader(handle) if row["verdict"].strip()]
    unknown = sorted(set(verdicts) - set(REVIEW_VERDICTS))
    return {verdict: verdicts.count(verdict) / max(len(verdicts), 1) for verdict in REVIEW_VERDICTS} | {"reviewed": float(len(verdicts))}


def main():
    from squatform.feedback.generation import TransformersGenerator
    from squatform.train_corrector import load_corrector
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--corrector", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rejections", type=Path)
    parser.add_argument("--review-sample", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--revalidate", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rejections = args.rejections or args.out.with_suffix(".rejected.jsonl")
    device = torch.device(args.device)
    keypoint_set = KeypointSet.load(args.data)
    corrector, _ = load_corrector(args.corrector, device=device)
    if args.revalidate:
        added = revalidate_rejections(keypoint_set, corrector, args.out, rejections, device)
        print(f"revalidated stored replies in {rejections}: {added} now pass and were added to {args.out}")
        return
    only_images = read_image_list(args.images, keypoint_set) if args.images is not None else None
    generator = TransformersGenerator(args.model_id, device=args.device, temperature=args.temperature, top_p=args.top_p)
    accepted, rejected = annotate_set(keypoint_set, corrector, generator, args.out, rejections, device, limit = args.limit, seed=args.seed, only_images=only_images)
    print(f"accepted {accepted} rejected {rejected} (rejections in {rejections})")
    if args.review_sample:
        print(f"wrote {export_review_sample(args.out, args.review_sample)} rows to {args.review_sample}")


if __name__ == "__main__":
    main()
