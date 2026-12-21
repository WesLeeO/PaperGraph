"""Query understanding: a local LLM rewrites what the user typed into `ParsedQuery`.

    "world models by Yann LeCun since 2024"
      -> {"topic": "world models", "author": "Yann LeCun", "year_from": 2024, ...}

The topic goes to retrieval; the other fields become SQL filters.

The schema is used twice. `with_structured_output` constrains decoding: the reply
always has the right shape, and venues can only come from the list. But Ollama never
shows that schema to the model, so it also goes into the prompt, where the field
descriptions act as instructions.
"""

import json
import os
from datetime import date
from functools import lru_cache
from typing import Literal

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")  # the server can choose a smaller one

Venue = Literal[
    "NeurIPS", "ICML", "ICLR", "CVPR", "ICCV", "ECCV", "ACL", "ACL Findings", "EMNLP",
    "EMNLP Findings", "NAACL", "NAACL Findings", "AAAI", "IJCAI", "KDD", "SIGIR", "TMLR",
    "JMLR", "Nature", "Nature Machine Intelligence",
]  # fmt: skip


class ParsedQuery(BaseModel):
    topic: str = Field(
        description="What the papers are about, in the query's own words, without the author, "
        "venue and year parts. Empty if the query has no topic."
    )
    author: str | None = Field(
        default=None,
        description="A person's name written in the query, if it asks for their papers.",
    )
    venues: list[Venue] = Field(default=[], description="Venues written in the query.")
    year_from: int | None = Field(
        default=None, description="First year wanted, if the query gives one."
    )
    year_to: int | None = Field(
        default=None, description="Last year wanted, if the query gives one."
    )


PROMPT = """\
Rewrite a search query for machine-learning papers as JSON. Today is {today}.
Fill a field only if the query asks for it. Method, dataset and paper names are part
of the topic, even when they look like a person's name or contain a year.

Schema:
{schema}

Examples:
graph transformers -> {{"topic": "graph transformers", "author": null, "venues": [], "year_from": null, "year_to": null}}
Ian Goodfellow's papers on GANs at NIPS 2014 -> {{"topic": "GANs", "author": "Ian Goodfellow", "venues": ["NeurIPS"], "year_from": 2014, "year_to": 2014}}
ICML or AAAI 2022 -> {{"topic": "", "author": null, "venues": ["ICML", "AAAI"], "year_from": 2022, "year_to": 2022}}
word embeddings before 2016 -> {{"topic": "word embeddings", "author": null, "venues": [], "year_from": null, "year_to": 2015}}
robot grasping after 2018 -> {{"topic": "robot grasping", "author": null, "venues": [], "year_from": 2019, "year_to": null}}
recent work on tokenization -> {{"topic": "tokenization", "author": null, "venues": [], "year_from": {last_year}, "year_to": null}}
"""  # noqa: E501
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

llm = ChatOllama(
    model=MODEL,
    temperature=0,
    reasoning=False,
    keep_alive="30m",  # loading the model takes seconds: keep it between searches
    base_url=OLLAMA_URL,
).with_structured_output(ParsedQuery, method="json_schema")


@lru_cache(maxsize=1000)  # the same text always parses the same way (temperature 0)
def parse(text: str) -> ParsedQuery:
    """Raises httpx.ConnectError if Ollama isn't running."""
    today, schema = date.today(), ParsedQuery.model_json_schema()
    system = PROMPT.format(today=today, last_year=today.year - 1, schema=json.dumps(schema))
    parsed = ParsedQuery.model_validate(llm.invoke([("system", system), ("user", text)]))
    # The schema guarantees the shape, not the truth: drop a name the user didn't type.
    if parsed.author and parsed.author.lower() not in text.lower():
        parsed.author = None
    return parsed
