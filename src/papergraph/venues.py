"""Find where a paper was published, in the free text authors write on arXiv:

    "Accepted at NeurIPS 2023, 21 pages"  ->  ("NeurIPS", 2023)

A wrong venue is worse than a missing one, so anything doubtful is skipped.
"""

import re

PATTERNS = {
    "Nature Machine Intelligence": r"Nature Machine Intelligence",
    # not "Nature Communications", nor the conference "Problem Solving from Nature"
    "Nature": r"(?:^|(?<=\bin )|(?<=\bto )|(?<=\bby )|(?<=\bat ))Nature(?!\s+[A-Z])",
    "NeurIPS": r"NeurIPS|NIPS|Neural Information Processing Systems",
    "ICML": r"ICML|International Conference on Machine Learning",
    "ICLR": r"ICLR|International Conference on Learning Representations",
    "CVPR": r"CVPR|Conference on Computer Vision and Pattern Recognition",
    "ICCV": r"ICCV|International Conference on Computer Vision",
    "ECCV": r"ECCV|European Conference on Computer Vision",
    "ACL": r"ACL",
    "EMNLP": r"EMNLP",
    "NAACL": r"NAACL",
    "AAAI": r"AAAI",
    "IJCAI": r"IJCAI",
    "KDD": r"KDD|SIGKDD",
    "SIGIR": r"SIGIR",
    "TMLR": r"TMLR|Transactions on Machine Learning Research",
    "JMLR": r"JMLR|Journal of Machine Learning Research",
}
# The year after the name: "CVPR 2020", "ICML-2019", "(NeurIPS) 2020" or "CVPR'19"
# (\u2019 is the curly apostrophe).
YEAR = r"(?:[\s\-(),]*(19\d\d|20[0-2]\d)\b|['\u2019](\d\d)\b)?"

# A conference needs a year ("we compare to ICLR baselines" isn't a publication).
JOURNALS = {"Nature", "Nature Machine Intelligence", "TMLR", "JMLR"}

NOT_ACCEPTED = re.compile(
    r"submitted|under review|in submission|rejected|workshop|challenge|symposium|tutorial"
    r"|\s@\s?|tiny paper",  # "SDProc @ ACL 2024" is a workshop
    re.IGNORECASE,
)


def find_venue(text: str | None) -> tuple[str, int | None] | None:
    """The first venue named in the text, with its year."""
    text = " ".join((text or "").split())
    if NOT_ACCEPTED.search(text):
        return None
    found = []
    for venue, names in PATTERNS.items():
        for match in re.finditer(rf"\b(?:{names})\b{YEAR}", text):
            year = None
            if match[1]:
                year = int(match[1])
            elif match[2]:  # '98 -> 1998, '19 -> 2019
                year = int(match[2]) + (1900 if int(match[2]) > 80 else 2000)
            if year or venue in JOURNALS:
                found.append((match.start(), venue, year))
    if not found:
        return None
    _, venue, year = min(found, key=lambda f: f[0])
    if venue in {"ACL", "EMNLP", "NAACL"} and "findings" in text.lower():
        venue += " Findings"
    return venue, year
