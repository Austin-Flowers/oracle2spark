# oracle2spark

**Does the translated query return the same rows?** A benchmark for moving Oracle SQL to Spark SQL that runs
both queries and compares the answers, and a 1.5-billion-parameter model fine-tuned to do better at it than models six times its size.

[![ci](https://github.com/Austin-Flowers/oracle2spark/actions/workflows/ci.yml/badge.svg)](https://github.com/Austin-Flowers/oracle2spark/actions/workflows/ci.yml)

![Right, silently wrong and refused translations for each translator](docs/results.png)

The orange part is the expensive one. A query Spark refuses gets fixed the same day. A query that runs and
returns slightly different rows ends up in a report. This looks harmless, runs in both databases, and gives different answers:

```sql
SELECT customer_id, full_name || ' (' || nickname || ')' FROM customers   -- no nickname?
-- Oracle: Dev Okafor ()        Spark: NULL
```

## Results

105 hand-written tasks, each around one real difference between the two databases. Right means the same rows as Oracle on
two separate datasets.

<!-- results -->
| Translator | Right, of 105 | Silently wrong | Refused by Spark | Trained constructs, of 87 | Held-out constructs, of 18 |
|---|--:|--:|--:|--:|--:|
| Oracle query, unchanged | 33 | 23 | 49 | 31 | 2 |
| sqlglot 30.4 | 50 | 29 | 26 | 45 | 5 |
| Qwen2.5-Coder 1.5B | 26 | 46 | 33 | 25 | 1 |
| Qwen2.5-Coder 1.5B + rules | 18 | 36 | 51 | 17 | 1 |
| Qwen2.5-Coder 7B | 41 | 41 | 23 | 36 | 5 |
| Qwen2.5-Coder 7B + rules | 47 | 44 | 14 | 42 | 5 |
| Qwen3.5 9B | 44 | 35 | 26 | 39 | 5 |
| Qwen3.5 9B + rules | 51 | 25 | 29 | 46 | 5 |
| **Qwen2.5-Coder 1.5B, fine-tuned** | **77** | **18** | **10** | **72** | **5** |
<!-- /results -->

What I read from it:

- **Fine-tuning beat size.** The small model went from 26 right to 77 after 23 minutes of training on one consumer graphics card.
- **It learned what it was shown, not Oracle.** 18 tasks use constructs I kept out of the training pairs. There it gets
  5 right, no better than sqlglot or an untuned 7B model. For a real migration that means: write pairs for the constructs your code uses.
- **A thousand pairs get most of the way.** 69 right after 2.4 minutes of training, 77 with ten times the pairs.
- **A list of rules in the prompt helps larger models a little and confuses the small one.**
- **Nobody is good enough to run unchecked.** Even the best translator is silently wrong on one task in six.

![Right answers by number of training pairs](docs/learning-curve.png)

## How it works

```mermaid
flowchart LR
    T[templates write a query<br>in both dialects] --> C{same rows in<br>Oracle and Spark,<br>on two datasets?}
    C -->|no| X[thrown away]
    C -->|yes| P[10,034 training pairs<br>four databases]
    P --> F[LoRA fine-tuning]
    F --> E[translate the 105 tasks<br>on a fifth kind of database]
    B[(Oracle's recorded answers)] --> G{grade by running<br>in Spark}
    E --> G
    G --> R[right, silently wrong, refused]
```

**Tasks** ([`tasks.yaml`](src/oracle2spark/benchmark/tasks.yaml)). Each has the Oracle query, the trap it
contains and one correct Spark query. They cover null handling, dates, formats, numbers, old-style joins, `ROWNUM`, `CONNECT BY`, aggregates, window
functions and set operations. Oracle 26ai Free's answers are stored in the repository, so grading needs Spark but no Oracle.

**Data** ([`databases.py`](src/oracle2spark/databases.py)). Small tables full of what makes dialects disagree: nulls, dates with a
time part, month ends, ties, halves that round. A query has to be right on two seeds, so a lucky match is unlikely.

**Comparison** ([`compare.py`](src/oracle2spark/compare.py)). Strict about values, order (when the query asks for one) and `''`
against null. Relaxed about number types and about rounding after six decimals, which is where Spark's decimal division stops.

**Training pairs** ([`pairs.py`](src/oracle2spark/pairs.py)). Templates write both halves, then both engines run them. 10,034 of 11,000
survived, so a mistake in a template costs a pair and does not teach a wrong lesson. The benchmark's tables never appear in them.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Java 17 or later.

```bash
uv sync
uv run o2s evaluate sqlglot                      # a minute, no GPU, no Oracle
uv run pytest                                    # every reference answer against Oracle's, and the grader itself
```

With a GPU:

```bash
uv sync --extra gpu
gh release download v0.1.0 --pattern adapter.tar.gz && mkdir -p models && tar xzf adapter.tar.gz -C models
uv run o2s translate "SELECT * FROM (SELECT * FROM meters ORDER BY removed_on DESC) WHERE ROWNUM <= 5"
```

From scratch, with Oracle in a container:

```bash
podman run -d -p 127.0.0.1:15221:1521 -e ORACLE_PASSWORD=bench docker.io/gvenzl/oracle-free:23-slim-faststart
uv sync --all-extras
uv run o2s answers       # ask Oracle again and check all references
uv run o2s pairs         # write and check the training pairs, about ten minutes
uv run o2s train         # 23 minutes on an RTX 5070 Ti, 4.5 GB of its memory
uv run o2s evaluate small-tuned && uv run o2s report
```

## Decisions

**Run it, don't read it.** Comparing SQL text punishes correct rewrites and rewards near misses. Comparing rows is what a migration team does in acceptance testing.

**The unseen list came first.** The 18 held-out constructs were fixed before the first training run, and the model was trained once with settings
chosen beforehand. Nothing was tuned on the benchmark.

**LoRA on a small model.** The adapter is 74 MB, trains in minutes and leaves the base model alone. Translating is a narrow, repetitive job, which is where small models can win.

**Results in the repository.** Every translation of every translator, with the reason it failed, is in [`results/`](results).

**Checked templates, not a larger model's output.** Pairs written by a stronger model would bring its mistakes and its licence along. Templates have limited variety, and the held-out result shows the price.

## Limits

- The tasks are mine: one topic each, mostly short, on one small schema. Real procedures are longer. A few points of difference between two translators mean little with 105 tasks and one run each.
- I wrote the tasks and the templates, so the training pairs share my idea of what matters. The held-out column is the honest estimate for anything else.
- The 7B and 9B models ran in 4 bits to fit into 16 GB, without a thinking phase. At full size they may do better. Hosted models were not tested.
- Queries only. PL/SQL packages are the subject of [oracle-migration-lab](https://github.com/Austin-Flowers/oracle-migration-lab).
- Matching on two datasets is strong evidence, not proof.

## Related work

[PARROT](https://arxiv.org/abs/2509.23338) benchmarks language models on translation between many systems. [ExeSQL](https://arxiv.org/abs/2505.17231) trains
models for SQL dialects on feedback from running their queries. [CrackSQL](https://arxiv.org/abs/2504.00882) combines rules with a language model. [sqlglot](https://github.com/tobymao/sqlglot) is the baseline here and a very good parser: most of
its misses are semantic differences it does not claim to handle.

Models: [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) and [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B), Apache 2.0. Code: MIT.
