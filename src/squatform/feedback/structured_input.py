from squatform.feedback.vocabulary import COACHING_PRIORITY, DISPLAY_NAMES
from squatform.skeleton import VIEWS

VIEW_WORDS = {"front":"front", "45": "45 degrees", "side": "side"}


def build_structured_input(view, probabilities, thresholds, assessable, correction_phrases, fixes=None):
    detected = [
        f"{DISPLAY_NAMES[error_index]} ({probabilities[error_index]:.2f})"
        for error_index in COACHING_PRIORITY
        if assessable[error_index] and probabilities[error_index] >= thresholds[error_index]
    ]
    not_assessable = [DISPLAY_NAMES[error_index] for error_index in COACHING_PRIORITY if not assessable[error_index]]
    if fixes is not None:
        last_line = f"Fixes: {'; '.join(fixes) if fixes else 'none'}."
    else:
        last_line = f"Corrections: {'; '.join(correction_phrases) if correction_phrases else 'none'}."
    lines = [
        f"Exercise: squat. View: {VIEW_WORDS[VIEWS[view]]}.",
        f"Detected errors (probability): {', '.join(detected) if detected else 'none'}.",
        f"Not assessable: {', '.join(not_assessable) if not_assessable else 'none'}.",
        last_line,
    ]
    return "\n".join(lines)
