from squatform.skeleton import ERROR_CODES

SHORT_CODES = tuple(code.split("_")[0] for code in ERROR_CODES)
DISPLAY_NAMES = ("shallow depth", "knee cave", "forward lean", "heel lift", "lateral shift")
COACHING_PRIORITY = (1, 3, 2, 4, 0)


def priority_rank(error_index):
    return COACHING_PRIORITY.index(error_index)
