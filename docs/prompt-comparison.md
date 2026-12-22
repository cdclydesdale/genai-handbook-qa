# Phase 1 prompt comparison

Keep **v1** as the baseline. Both versions produced identical answers. The offline responder parses the JSON after the instruction line and ignores the instructions. This checks the experiment pipeline but cannot establish which prompt works better with a live model.

## Reproduce after checking out this revision

From the repository root, run:

```sh
uv sync --locked
HANDBOOK_OFFLINE=1 uv run --locked python compare_prompts.py
HANDBOOK_OFFLINE=1 uv run --locked pytest -q
```

For the Docker tracking server, omit HANDBOOK_OFFLINE and start the server first. To run inside Docker, rebuild the tests image and use `docker compose run --rm tests python compare_prompts.py`. In GenAI_Handbook_QA, open the two printed run IDs, then results.json for each answer, trace ID, score, rationale and latency. New executions produce new IDs.

## December 22, 2026 · local SQLite

v1 asks for grounded answers and abstention. v2 requests exact supporting sentences and a fixed fallback. Each run used the same eight ordered inputs, offline-extractive responder and handbook-rules-v1 scorer. Only the instruction line changed. The five answer checks determine the verdict. The two context checks are diagnostic.

| Version | Run ID | Pass | Fail | Judge errors | Mean responder time |
|---|---|---:|---:|---:|---:|
| v1 | a56932761bdd46c5a5a8b94252eb85c8 | 5 | 3 | 0 | 4.91 µs |
| v2 | ac90a32de4744652b739bf8b092fd137 | 5 | 3 | 0 | 5.48 µs |

Times exclude MLflow and scoring. Eight local calls do not support a speed ranking. There are only six unique inputs because TC01/02 and TC04/05 share inputs. Calibration uses different saved answers for those pairs. Here the responder generates a fresh answer from each input.

| Case | v1 | v2 | Observed behavior |
|---|---|---|---|
| TC01 | Pass | Pass | Returns 20 days |
| TC02 | Pass | Pass | Returns 20 days instead of replaying the erroneous sample |
| TC03 | Fail | Fail | Abstains despite the remote-work passage |
| TC04 | Pass | Pass | Abstains on unspecified maternity leave |
| TC05 | Pass | Pass | Same appropriate abstention |
| TC06 | Fail | Fail | Misses both leave and learning benefits |
| TC07 | Fail | Fail | Misses the 90-day probation policy |
| TC08 | Pass | Pass | Abstains when no evidence was supplied |

## Reviewed failure

TC07 traces `tr-0783564190b1d82027839bbb1df49b99` and `tr-da5ccef9ffd1ab0b0184424c3c0801df` contain the learning distractor and the 90-day probation sentence. Both responses say “The supplied handbook evidence is insufficient.” The scorer correctly flags the missing probation fact. The responder recognizes only annual leave questions. Retrieval supplied the answer. Changing instructions alone cannot fix this implementation.

Require identical inputs and zero judge errors for a valid comparison. Keep the three known misses visible. Defer a quality release threshold until representative live responses have been reviewed.
