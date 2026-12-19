"""Score the LLM query parser on hand-labeled queries. Run with `make eval-parser`.

A query counts as correct only if every field matches (ignoring case). None of these
queries appear in the prompt's examples.
"""

import time
from datetime import date

from papergraph.query import ParsedQuery, parse

LAST_YEAR = date.today().year - 1

CASES: dict[str, ParsedQuery] = {
    # topic only
    "speculative decoding": ParsedQuery(topic="speculative decoding"),
    "reducing hallucination in retrieval-augmented generation": ParsedQuery(
        topic="reducing hallucination in retrieval-augmented generation"
    ),
    "attention is all you need": ParsedQuery(topic="attention is all you need"),
    "Adam optimizer convergence": ParsedQuery(topic="Adam optimizer convergence"),
    "Graph Attention Networks": ParsedQuery(topic="Graph Attention Networks"),
    "object detection on COCO 2017": ParsedQuery(topic="object detection on COCO 2017"),
    "Gaussian splatting": ParsedQuery(topic="Gaussian splatting"),
    # author
    "Yann LeCun": ParsedQuery(topic="", author="Yann LeCun"),
    "yann lecun": ParsedQuery(topic="", author="Yann LeCun"),
    "papers by Kaiming He": ParsedQuery(topic="", author="Kaiming He"),
    "masked autoencoders by kaiming he": ParsedQuery(
        topic="masked autoencoders", author="Kaiming He"
    ),
    "Kaiming He masked autoencoders": ParsedQuery(topic="masked autoencoders", author="Kaiming He"),
    "Geoffrey Hinton's work on capsule networks": ParsedQuery(
        topic="capsule networks", author="Geoffrey Hinton"
    ),
    "what did Ilya Sutskever publish on scaling": ParsedQuery(
        topic="scaling", author="Ilya Sutskever"
    ),
    # venue
    "ICLR papers on diffusion": ParsedQuery(topic="diffusion", venues=["ICLR"]),
    "diffusion nips": ParsedQuery(topic="diffusion", venues=["NeurIPS"]),
    "contrastive learning at CVPR or ICCV": ParsedQuery(
        topic="contrastive learning", venues=["CVPR", "ICCV"]
    ),
    "summarization EMNLP Findings": ParsedQuery(topic="summarization", venues=["EMNLP Findings"]),
    "diffusion at iclr 2024": ParsedQuery(
        topic="diffusion", venues=["ICLR"], year_from=2024, year_to=2024
    ),
    "diffusion NeurIPS'23": ParsedQuery(
        topic="diffusion", venues=["NeurIPS"], year_from=2023, year_to=2023
    ),
    "ICLR 2024": ParsedQuery(topic="", venues=["ICLR"], year_from=2024, year_to=2024),
    # years
    "diffusion models since 2022": ParsedQuery(topic="diffusion models", year_from=2022),
    "diffusion models after 2022": ParsedQuery(topic="diffusion models", year_from=2023),
    "LoRA fine-tuning before 2022": ParsedQuery(topic="LoRA fine-tuning", year_to=2021),
    "diffusion models until 2020": ParsedQuery(topic="diffusion models", year_to=2020),
    "papers on RLHF from 2023": ParsedQuery(topic="RLHF", year_from=2023, year_to=2023),
    "diffusion models 2019-2021": ParsedQuery(
        topic="diffusion models", year_from=2019, year_to=2021
    ),
    "recent diffusion models": ParsedQuery(topic="diffusion models", year_from=LAST_YEAR),
    # everything at once
    "world models by Yann LeCun since 2024": ParsedQuery(
        topic="world models", author="Yann LeCun", year_from=2024
    ),
    "NeurIPS papers about graph neural networks published between 2020 and 2022": ParsedQuery(
        topic="graph neural networks", venues=["NeurIPS"], year_from=2020, year_to=2022
    ),
}


def same(got: object, want: object) -> bool:
    """Equal, ignoring case, the order of venues, and empty vs missing."""
    if isinstance(got, list) and isinstance(want, list):
        return sorted(got) == sorted(want)
    return str(got or "").lower() == str(want or "").lower()


def main() -> None:
    parse("warm up")  # load the model before measuring time
    correct = 0
    start = time.perf_counter()
    for text, want in CASES.items():
        got = parse(text)
        wrong = [f for f in ParsedQuery.model_fields if not same(getattr(got, f), getattr(want, f))]
        correct += not wrong
        for field in wrong:
            print(f"{text}\n  {field}: {getattr(got, field)!r} instead of {getattr(want, field)!r}")
    seconds = (time.perf_counter() - start) / len(CASES)
    print(f"{correct}/{len(CASES)} correct, {seconds:.1f} s per query")


if __name__ == "__main__":
    main()
