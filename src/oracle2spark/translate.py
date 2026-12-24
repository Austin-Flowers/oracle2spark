"""The translators under test. Each one is a function from Oracle queries to Spark queries."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import sqlglot

from .databases import Database

SYSTEM = (
    "You translate Oracle SQL into Spark SQL. The result must return the same rows as Oracle does. "
    "Answer with one Spark SQL query and nothing else."
)

# What a careful engineer would put in the prompt. Every line is a real difference; none is copied from a benchmark answer.
RULES = """Rules that matter:
- Oracle treats '' as NULL. || skips NULLs; Spark's || and concat return NULL, so wrap the parts in coalesce(x, '').
- GREATEST and LEAST are NULL if any argument is NULL; Spark ignores NULLs.
- ORDER BY puts NULLs last ascending and first descending in Oracle; Spark does the opposite. Write NULLS LAST or NULLS FIRST, in window functions too.
- An Oracle DATE has a time of day and is TIMESTAMP_NTZ here. date - date is a number of days with a fraction: timestampdiff(SECOND, a, b) / 86400.
- TRUNC(d) is date_trunc('DAY', d). ADD_MONTHS moves the last day of a month to the last day of the target month.
- TO_CHAR on dates needs date_format with Spark patterns (yyyy-MM-dd HH:mm:ss). MON and DY are upper case.
- (+) is an outer join. ROWNUM and FETCH FIRST become LIMIT. DUAL does not exist.
- CONNECT BY becomes WITH RECURSIVE."""


def prompt(oracle: str, db: Database, rules: bool = False) -> list[dict[str, str]]:
    system = f"{SYSTEM}\n\n{RULES}" if rules else SYSTEM
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Tables:\n{db.describe()}\n\nOracle SQL:\n{oracle}"},
    ]


def clean(answer: str) -> str:
    """The query out of a model's answer, with or without a code fence around it."""
    fenced = re.search(r"```(?:\w+)?\s*\n(.*?)```", answer, re.S)
    return (fenced.group(1) if fenced else answer).strip().rstrip(";").strip()


def unchanged(queries: list[str], db: Database) -> list[str]:
    return list(queries)


def with_sqlglot(queries: list[str], db: Database) -> list[str]:
    out = []
    for q in queries:
        try:
            out.append(sqlglot.transpile(q, read="oracle", write="spark")[0])
        except sqlglot.errors.SqlglotError as ex:
            out.append(f"sqlglot could not parse this: {str(ex).splitlines()[0]}")
    return out


@dataclass
class Model:
    """A causal language model from the Hugging Face hub, with an optional LoRA adapter on top. Greedy decoding."""

    base: str
    adapter: str | None = None
    rules: bool = False
    four_bit: bool = False
    batch: int = 16
    max_new_tokens: int = 640
    _loaded: tuple = field(default=(), repr=False)

    def load(self) -> tuple:
        if not self._loaded:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            tok = AutoTokenizer.from_pretrained(self.base, padding_side="left")
            quant = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
                if self.four_bit
                else None
            )
            where = {"": 0 if torch.cuda.is_available() else "cpu"}
            model = AutoModelForCausalLM.from_pretrained(
                self.base, dtype=torch.bfloat16, device_map=where, quantization_config=quant
            )
            if self.adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, self.adapter)
                if not self.four_bit:
                    model = model.merge_and_unload()
            self._loaded = (tok, model.eval())
        return self._loaded

    def __call__(self, queries: list[str], db: Database) -> list[str]:
        import torch

        tok, model = self.load()
        texts = [
            tok.apply_chat_template(
                prompt(q, db, self.rules), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for q in queries
        ]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = [""] * len(texts)
        for i in range(0, len(order), self.batch):
            idx = order[i : i + self.batch]
            enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(
                model.device
            )
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tok.pad_token_id,
                )
            for j, answer in zip(
                idx, tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True), strict=True
            ):
                out[j] = clean(answer)
        return out


Translator = Callable[[list[str], Database], list[str]]
