import json
import re
from dataclasses import dataclass

from squatform.feedback.structured_input import VIEW_WORDS
from squatform.feedback.text_metrics import split_sentences
from squatform.feedback.vocabulary import COACHING_PRIORITY, DISPLAY_NAMES, SHORT_CODES, priority_rank
from squatform.skeleton import VIEWS

STYLE_GUIDE = (
    "Write in second person. Give one short instruction per error, most important first. "
    "Do not mention error that are not listed. Make no medical claims. "
    "Write a one-sentence summary, then on short sentence per listed error."
)

CUE_ERROR_FIELD = re.compile(r"\s*(" + "|".join(SHORT_CODES) + r")\b[\s:.\-]*(.*?)\s*$", re.IGNORECASE)

CUE_TOPICS = {
    "E1": "squatting deeper with the hips lower; not about the knees or feet",
    "E2": "pushing the knees out over the toes",
    "E3": "keeping the chest up and the torso more up right",
    "E4": "keeping the heels down on the floor",
    "E5": "keeping the weight centered on both feet, not shifted to one side",
}


class AnnotationRejected(ValueError):
    pass


def cue_code(error_field):
    match = CUE_ERROR_FIELD.match(error_field) if isinstance(error_field, str) else None
    if match is None:
        return None
    code, trailing_name = match.group(1).upper(), match.group(2)
    if trailing_name and trailing_name.lower() != DISPLAY_NAMES[SHORT_CODES.index(code)].lower():
        return None
    return code


@dataclass
class Annotation:
    summary: str
    cues: tuple


def required_cue_codes(labels):
    return [SHORT_CODES[error_index] for error_index in COACHING_PRIORITY if labels[error_index] == 1]


def build_annotation_prompt(view, labels, correction_phrases, fixes=None):
    present = [error_index for error_index in COACHING_PRIORITY if labels[error_index] == 1]
    not_assessable = [DISPLAY_NAMES[error_index] for error_index in COACHING_PRIORITY if labels[error_index] == -1]
    present_text = ", ".join(f"{SHORT_CODES[index]} {DISPLAY_NAMES[index]}" for index in present) or "none"
    lines = [
        "You are a strength coach writing feedback on a photo of a squat at the bottom position.",
        f"Camera view: {VIEW_WORDS[VIEWS[view]]}.",
        f"Form errors present ground truth, most important first): {present_text}.",
    ]
    if present:
        lines += [
            "These errors are confirmed by motion capture; the photo may not make them obvious.",
            f"Required cue codes: {', '.join(required_cue_codes(labels))}. Write exactly one cue for each, "
            "What each cue must be about (each cue only about its own error):",
            *(f"- {code} {DISPLAY_NAMES[SHORT_CODES.index(code)]}: {CUE_TOPICS[code]}"
              for code in required_cue_codes(labels)),
            "The summary names what to fix; never say the depth or form is proper, good or correct.",
        ]
    movement_lines = [f"How the joints should move: {'; '.join(correction_phrases) or 'no change needed'}."]
    return "\n".join(lines + [
        f"Not assessable from this photo: {', '.join(not_assessable) or 'none'}.",
        *movement_lines,
        STYLE_GUIDE,
        'Reply with JSON only: {"summary": "<one sentence>", "cues": [{"error": "<code>", "text": "<instruction>"}]}.',
        "If no errors are present, give a short confirmation as the summary and an empty cues list.",
    ])


def parse_annotation(text, labels):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise AnnotationRejected("no JSON object in output")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise AnnotationRejected(f"invalid JSON in output: {error}") from error
    summary = payload.get("summary")
    cues = payload.get("cues")
    if not isinstance(summary, str) or not summary.strip() or not isinstance(cues, list):
        raise AnnotationRejected(f"missing summary or cues")
    cue_pairs = []
    for cue in cues:
        code = cue_code(cue.get("error")) if isinstance(cue, dict) else None
        cue_pairs.append((code, cue["text"].strip()))
    cue_pairs.sort(key=lambda pair: priority_rank(SHORT_CODES.index(pair[0])))
    return Annotation(summary=summary.strip(), cues=tuple(cue_pairs))


FORM_PRAISE = re.compile(
    r"\b(squat|from|depth|technique|movement|posture)\s+(is|was|looks)\s+(performed\s+with\s+(proper|good|correct)\b"
    r"|well[- ]executed|close to perfect|(good|correct|proper|great|excellent|perfect)\b)|\bno (errors|issues|problems)\b",
    re.IGNORECASE,
)


def check_text_groupding(feedback_text, labels, judge):
    sentences = split_sentences(feedback_text)
    mentioned = {error_index for error_index in (judge.classify(sentence) for sentence in sentences)
                 if error_index is not None}
    absent_mentioned = [SHORT_CODES[error_index] for error_index in COACHING_PRIORITY
                        if error_index in mentioned and labels[error_index] == 0]
    present_missed = [SHORT_CODES[error_index] for error_index in COACHING_PRIORITY
                      if labels[error_index] == 1 and error_index not in mentioned]
    problems = []
    if absent_mentioned:
        problems.append(f"text mentiones errors not present: {', '.join(absent_mentioned)}")
    if present_missed:
        problems.append(f"text does not mention present errors: {', '.join(present_missed)}")
    if (labels == 1).any() and any(FORM_PRAISE.search(sentence) for sentence in sentences):
        problems.append("text praises the form although errors are present")
    if problems:
        raise AnnotationRejected("; ".join(problems))


def render_feedback_text(annotation):
    return " ".join([annotation.summary] + [instrcution for _, instrcution in annotation.cues])
