import re

import numpy as np

from squatform.feedback.vocabulary import COACHING_PRIORITY, DISPLAY_NAMES, SHORT_CODES

KEYWORDS = {
    0: ("lower", "deeper", "parallel", "hips level", "sit down", "deepen", "full depth", "more depth", "great depth"),
    1: ("knee out", "cave", "caved", "caving", "collapse", "collapsing", "track over"),
    2: ("chest", "lean", "torso", "upright", "fold"),
    3: ("heel", "whole foot", "toes", "flat foot"),
    4: ("even", "shift", "both feet", "one side", "centered", "balanced"),
}


KEYWORDS_PATTERNS = {
    error_index: [re.compile(rf"\b{re.escape(keyword)}(?:s|es|ing|ed)?\b", re.IGNORECASE) for keyword in keywords]
    for error_index, keywords in KEYWORDS.items(),
}
KEYWORDS_PATTERNS[1] += [
    re.compile(r"\bknees?\b(?:\W+\w+){0,3}?\W+(?:out|outward|apart|in|inward|line|track|aligned)\b", re.IGNORECASE),
    re.compile(r"\bknees?\b(?:\W+\w+){0,3}?\W+over\s+(?:your\s+|the\s+)?(?:toes|feet)\b", re.IGNORECASE),
    re.compile(r"\btrack\s+(?:your\s+)?knees?\b", re.IGNORECASE),
]

BULLET_MARKER = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")


class KeywordJudge:
    def classify(self, sentence):
        earliest_error, earliest_position = None, len(sentence) + 1
        for error_index in COACHING_PRIORITY:
            for pattern in KEYWORDS_PATTERNS[error_index]:
                match = pattern.search(sentence)
                if match and match.start() < earliest_position:
                    earliest_error, earliest_position = error_index, match.start()
        return earliest_error


class GeneratorJudge:
    def __init__(self, generator):
        self.generator = generator

    def classify(self, sentence):
        options = ", ".join(f"{code} = {name}" for code, name in zip(SHORT_CODES, DISPLAY_NAMES))
        prompt = (f"Which squat form error does this coaching sentence address? Option: {options}, none = no specific error. "
                  "Praise or confirmation of good form is none.\n"
                  f"Sentence: {sentence}\nAnswer with exactly one of: {', '.join(SHORT_CODES)}, none.")
        answer = self.generator.generate(prompt).strip().upper()
        match = re.search(r"E[1-5]", answer)
        return SHORT_CODES.index(match.group(0)) if match else None


def split_sentences(text):
    sentences = []
    for line in text.splitlines():
        line = BULLET_MARKER.sub("", line).strip()
        sentences.extend(sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", line) if sentence.strip())
    return sentences


def score_feedback(text, labels, judge):
    mentioned_in_order = [index for index in (judge.classify(sentence) for sentence in split_sentences(text)) if index is not None]
    mentioned = set(mentioned_in_order)
    present = set(np.flatnonzero(labels == 1).tolist())
    coverage = len(mentioned & present) / len(present) if present else float("nan")
    absent = set(np.flatnonzero(labels == 0).tolist())
    mentioned_assessable = mentioned - set(np.flatnonzero(labels == -1).tolist())
    hallucination = len(mentioned_assessable & absent) / len(mentioned_assessable) if mentioned_assessable else float("nan")
    priority_correct = float("nan")
    if len(present) >= 2:
        most_important = min(present, key=COACHING_PRIORITY.index)
        priority_correct = float(bool(mentioned_in_order) and mentioned_in_order[0] == most_important)
    return {"coverage": coverage, "hallucination": hallucination, "priority_correct": priority_correct}


def aggregate_scores(scores):
    summary = {}
    for name in ("coverage", "hallucination", "priority_correct"):
        values = np.array([score[name] for score in scores], dtype=float)
        defined = ~np.isnan(values)
        summary[name] = float(values[defined].mean()) if defined.any() else float("nan")
    return summary


def rouge_l(candidate, reference):
    candidate_tokens, reference_tokens = candidate.lower().split(), reference.lower().split()
    if not candidate_tokens or not reference_tokens:
        return 0.0
    previous = [0] * (len(reference_tokens) + 1)
    for candidate_token in candidate_tokens:
        current = [0]
        for position, reference_token in enumerate(reference_tokens, start=1):
            current.append(previous[position-1] + 1 if candidate_token == reference_token else max(previous[position], current[-1]))
        previous = current
    common = previous[-1]
    if common == 0:
        return 0.0
    precision, recall = common / len(candidate_tokens), common / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def judge_agreement(judge, labeled_sentences):
    if not labeled_sentences:
        return float("nan")
    return float(np.mean([judge.classify(sentence) == expected for sentence, expected in labeled_sentences]))