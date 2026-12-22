# MLflow GenAI QA

Phase 1 starts with a tracking smoke test. It writes a tagged run and a JSON artifact, then downloads and validates it. No model or API key is required. [Eight labeled handbook cases](datasets/README.md) are available. Run `uv run --locked pytest -m unit` to validate them. An offline trace is available for TC01. Offline scoring and Chroma retrieval are available. See [CI tests and reports](#ci-tests-and-reports) to run the suite and inspect failures.

## Architecture

### Current · Local development and isolated CI

The same address, `127.0.0.1:5001`, points to different servers on a developer’s machine and a GitHub runner. The runner starts a fresh MLflow service for each full offline suite. It cannot see the local gateway, experiments or budget.

```mermaid
flowchart TD
    subgraph Local["Developer machine"]
        A["Local pytest"] -->|SQLite mode| B["Local SQLite tracking"]
        A -->|HTTP mode| C["Docker MLflow on port 5001"]
        C --> D["Persistent volume<br/>SQLite and artifacts"]
        E["Manual gateway request"] --> F["Local MLflow AI Gateway<br/>genai-handbook-qa"]
        C -. hosts .-> F
    end
    subgraph CI["GitHub Actions"]
        G["Handbook QA"] --> H["Offline pytest"]
        H --> I["Temporary Docker MLflow<br/>on runner port 5001"]
        H --> J["Allure, pytest HTML,<br/>coverage and manifest"]
        J --> K["GitHub artifacts and summary"]
        L["Separate manual probe<br/>live_check.py"]
    end
    F -->|Monthly USD 10 policy| M["OpenAI"]
    L -->|Direct paid request| M
```

The local gateway has been tested with `gpt-6.1-sol`. The separate manual CI probe uses its own provider configuration and **bypasses the local budget**. The default offline suite makes no paid calls. See [CI tests and reports](#ci-tests-and-reports) for triggers and downloads.

### Proposed · Phase 4 private AWS deployment

Keep offline tests independent of AWS. Route approved live evaluations and local live requests through one persistent gateway so they share usage history and a single monthly spending policy. This design is planned. No AWS deployment is required to run the current project.

```mermaid
flowchart TD
    A["GitHub Actions"] --> B["Default offline pytest"]
    B --> C["Disposable Docker MLflow"]
    B -->|After passing and manual approval| D["Live pytest on main"]
    D -->|Short-lived AWS role via OIDC| E["Private connection<br/>and authenticated HTTPS"]
    F["Authorized developer"] --> E
    subgraph VPC["AWS VPC · private subnets"]
        E --> G["EC2 running MLflow in Docker<br/>tracking and AI Gateway"]
        G -->|TLS| H["Private RDS PostgreSQL<br/>runs and traces"]
    end
    G -->|Artifact proxy| I["Private S3 artifacts"]
    G -->|Scoped role| J["AWS Secrets Manager"]
    G -->|Budgeted outbound HTTPS| K["OpenAI"]
    B --> L["Offline Allure report"]
    D --> M["Live Allure report"]
    L --> N["Actions summary and reports"]
    M --> N
```

- **Network and identity.** Terraform provisions the private network and security groups. GitHub OIDC supplies temporary credentials. A separate private route and service authentication are required. Keep SSH, MLflow and PostgreSQL off the public internet. Use Systems Manager Session Manager for administration.
- **Spending.** Verify the shared USD 10 monthly gateway policy before enabling paid CI. Retire direct calls and avoid separate local and cloud allowances. Track AWS hosting costs separately.
- **Reports.** Preserve the existing HTML and coverage reports. Phase 3 adds Allure. Combine the two sets of raw results only when both modes run on the same commit. An offline-only run shows live testing as “Not requested”.
- **Release checks.** Verify denied access, secret redaction, backup recovery and persistence across redeployments. The [Notion project](https://app.notion.com/p/43ed4a59918880769451f3daf96b0602) tracks MLF-22 through MLF-34.

## Tech stack

| Technology | Role in this project |
|---|---|
| Python 3.12 | Handbook parsing, prompt construction, offline response generation and evaluation |
| uv | Manage dependencies in pyproject.toml and reproduce installations from uv.lock |
| pytest | Run unit, integration and evaluation tests with fixtures, markers and JUnit XML reports |
| pytest-html and pytest-cov | Generate a standalone test report and line-level coverage |
| MLflow | Track experiments, runs, artifacts, retrieval traces and assessment rationales |
| SQLite | Store MLflow metadata locally or in the Docker tracking volume |
| ChromaDB 1.5.9 | Index handbook sections by stable ID and retrieve passages for each question |
| MiniLM (all-MiniLM-L6-v2, ONNX) | Represent questions and handbook sections as vectors for similarity search |
| Docker and Docker Compose | Build the test runner and expose the MLflow service on port 5001 |
| Git, GitHub and GitHub Actions | Version the project and run the locked offline pytest suite in CI |

Markdown holds the policy text and prompt files use plain text. JSON keeps model inputs separate from reference facts and expected scores. The current responder and scorer run locally. A separate manual workflow can call OpenAI. Optional pytest-xdist workers run isolated unit tests. Live pytest cases and a live judge are planned for Phase 3B.

## Clone and set up

Prerequisites: Git with GitHub SSH access, uv and Python 3.12 (managed by uv). Docker Desktop is optional for SQLite runs.

```sh
git clone git@github.com:cdclydesdale/genai-handbook-qa.git
cd genai-handbook-qa
uv sync --locked
HANDBOOK_OFFLINE=1 uv run --locked pytest -v
```

If you already have the source, run the last two commands from its root. The first sync requires access to the package registry or a populated cache.

- `datasets/` stores the fictional handbook, labeled answers and expected metric outcomes.
- `prompts/` contains versioned instructions. `tests/` contains pytest fixtures and suites.
- `docs/` tracks the project plan. `.github/workflows/` defines CI.
- `reports/`, `.local/` and `mlruns/` contain generated local data and stay out of Git.

For example, TC01 asks “How much annual leave do I get?” The supplied passage grants 20 days per year, so an answer of 25 days fails both groundedness and correctness.

## Docker Desktop

From the project root, run these commands. Rebuild after editing Python files.

```sh
docker compose up --build -d --wait mlflow
docker compose build tests
docker compose run --rm tests
docker compose run --rm tests python smoke.py
```

Open http://127.0.0.1:5001 and find GenAI_Handbook_QA → local-smoke → result.json. Copy the last command's run ID. Check persistence after recreating the server.

```sh
docker compose down
docker compose up -d --wait mlflow
docker compose run --rm tests python smoke.py YOUR_RUN_ID
docker compose down
```

Keep the named volume. The -v option to down deletes tracking data. Copy .env.example to .env to override the experiment with GenAI_Handbook_QA_Local or GenAI_Handbook_QA_CI.

## Native Python on macOS

Start Docker Desktop and run `docker compose up -d --wait mlflow` before integration tests.

```sh
uv sync --locked
uv run --locked pytest -v
uv run --locked python smoke.py
```

Select .venv/bin/python in your IDE. Native commands default to http://127.0.0.1:5001. Compose uses http://mlflow:5000 internally for the same server. An exported MLFLOW_TRACKING_URI overrides the default. Native Python reads exported variables directly.

For isolated SQLite testing without Docker use `HANDBOOK_OFFLINE=1 uv run --locked pytest -v`. This takes precedence over the tracking URI. CI uses this mode. Unit tests require no server.

Run `uv run --locked pytest -m integration -v` to verify the default, Local and CI experiments. The timeout test deliberately leaves a FAILED run named handbook-TC01-timeout and an ERROR trace. They document expected failure handling.

For a user-wide pytest command outside virtual environments, run `uv tool install --python 3.12 pytest==8.4.2`. Keep the project environment active for tests importing MLflow.

See [the plan](docs/plan.md) and [Notion](https://app.notion.com/p/43ed4a59918880769451f3daf96b0602).

## Managing dependencies

Install uv with `brew install uv` on macOS. Docker and GitHub Actions use uv 0.13.9. Commit pyproject.toml and uv.lock together. The lock targets macOS and Linux on Python 3.12. Use `uv add PACKAGE` for runtime dependencies and `uv add --dev PACKAGE` for testing. Run `uv lock --check` after edits. Docker installs the locked environment during the image build. The GitHub Actions smoke job uses the same lock and runs without model credentials.

The locked `reporting` group includes allure-pytest, pytest-html and pytest-cov. Install it with `uv sync --locked --group reporting`. Install the separate Allure CLI as shown below.

## Handbook unit tests

Run `uv run --locked pytest -m unit -v` without Docker or API credentials. To inspect the distractor and missing-evidence cases, use `uv run --locked pytest tests/test_handbook.py -k "TC07 or TC08" -v`.

The parser expects unique Markdown level-two policy headings with nonempty bodies. The v1 prompt preserves the supplied passages in order, including distractors. Empty evidence stays empty so the model can abstain. Tests verify prompt contents before any provider call.

## Trace the annual leave question (TC01)

Run `uv run --locked python trace_handbook.py`. The offline substitute returns the annual leave passage from the v1 prompt. No provider calls, credentials or token counts are involved. The reported duration measures local processing.

For an offline trace run `HANDBOOK_OFFLINE=1 uv run --locked python trace_handbook.py`. To view the SQLite results from this directory, run `uv run --locked mlflow ui --backend-store-uri "sqlite:///$PWD/.local/mlflow.db" --host 127.0.0.1 --port 5002` and open http://127.0.0.1:5002. Select GenAI_Handbook_QA → Traces and find the printed trace ID. Expand handbook_qa to inspect fixed_passages and offline_generation.

To execute inside the Docker network, rebuild with `docker compose build tests` and run `docker compose run --rm tests python trace_handbook.py`. Only explicit offline runs use the separate SQLite store.

## Calibrate the offline rubric (MLF-05)

Run `uv run --locked python evaluate.py` against the local Docker server, or prefix the command with `HANDBOOK_OFFLINE=1` for SQLite. Find the handbook-calibration run and open calibration.json for verdicts, reasons and trace IDs. Each trace has seven code assessments. A judge error or a mismatch with a human verdict returns a nonzero exit code. An intentionally bad example correctly detected is a successful check.

The scorer handles the supplied numeric policy statements and explicit abstentions. It uses topics and quantities, not semantic inference. It can miss qualifiers and phrasing changes. Do not use its calibration agreement to estimate model accuracy. No live judge or provider is called.

- Groundedness checks claims against supplied passages. Relevance checks whether the answer addresses a requested topic. TC03 states a supported leave benefit but the employee asked about remote work.
- Correctness checks stated facts against the reference. Completeness requires every requested reference fact. TC06 omits the learning allowance.
- Appropriate abstention checks the answer against the expected behavior. An abstention makes no unsupported factual claim.
- Context relevance checks for irrelevant or absent passages. Sufficiency checks whether all needed facts are present. These diagnostics do not veto correct answers or abstentions. TC07 contains a distractor and TC08 contains no evidence.

Manual review of the eight fixed samples found no binary disagreements. TC01, TC05, TC07 and TC08 passed. TC02, TC03, TC04 and TC06 failed. Human labels apply to overall verdicts only.

## Select individual evaluation cases (MLF-16)

```sh
uv run --locked pytest --collect-only -q -m evaluation
HANDBOOK_OFFLINE=1 uv run --locked pytest -v -m evaluation
HANDBOOK_OFFLINE=1 uv run --locked pytest -v 'tests/test_evaluation.py::test_handbook_scores[TC04-invented-policy]'
```

Remove the SQLite prefix to use the running Docker server. Inside Compose, rebuild the test image and use `docker compose run --rm tests python -m pytest -v -m evaluation`.

Each selected case writes one MLflow calibration run and trace without calling a provider. A passing test means all seven assessments and the answer verdict matched the reviewed baseline. For example, TC04 must fail groundedness because the handbook gives no maternity leave duration. A mismatch reports the case ID, trace ID, expected and actual values, and the metric rationale. Look up the trace in the matching MLflow store. Run evaluate.py separately for a single aggregate calibration report.

## Reproduce the MLF-10 baseline

From a clean checkout, run `git rev-parse HEAD`, `uv sync --locked` and then one of these paths. Each run pair uses the same store. The script writes JUnit XML, logs, IDs and the verified summary under a unique reports/ directory.

- SQLite without a server: `HANDBOOK_OFFLINE=1 bash baseline.sh`.
- Mac pytest against Docker: start Docker Desktop, run `docker compose up --build -d --wait mlflow`, unset HANDBOOK_OFFLINE and MLFLOW_TRACKING_URI, then run `bash baseline.sh`. Use the Docker persistence procedure above with the run ID from smoke.txt. Run `docker compose build tests` before testing inside containers.

The verifier checks matching test IDs, no skips or errors, independent runs and traces, stored inputs, answers, seven assessments per sample and their rationales. It checks the eight labeled examples, not live model quality. For MLF-11 compare the same commit and selected test IDs with CI. Retain the reports before removing the tracking store.

## Pytest fixtures and suite selection

Session fixtures load configuration (app_config), immutable handbook cases (test_data), a tracking client (mlflow_client) and a stateless offline responder (llm_client) only when requested. Each chatbot starts with empty history and clears it on teardown. Request mlflow_run for a test that needs its own active run. Helpers such as trace_question and calibrate already manage runs, so do not combine them with mlflow_run. The evaluation_result fixture scores one selected case.

```sh
uv run --locked pytest -m unit -v
HANDBOOK_OFFLINE=1 uv run --locked pytest -m integration -v
HANDBOOK_OFFLINE=1 uv run --locked pytest -m evaluation -v
HANDBOOK_OFFLINE=1 uv run --locked pytest -q
```

Strict markers catch misspellings. Default selection excludes live tests. For future provider tests use `uv run --locked pytest -m live --run-live` only when credentials and spending limits are configured. Marker selection alone skips live tests. HANDBOOK_OFFLINE selects SQLite storage and does not authorize external calls. No live provider test is installed yet.

## Compare prompts

Run `HANDBOOK_OFFLINE=1 uv run --locked python compare_prompts.py`. Read the [Phase 1 results and reviewed failure](docs/prompt-comparison.md). Both prompts scored 5/8 with the fixed offline responder. These generated answers are separate from the eight human-labeled calibration examples.

### Environment settings

| Variable | Use |
|---|---|
| HANDBOOK_OFFLINE | Set to 1 to use local SQLite |
| MLFLOW_TRACKING_URI | Optional override, for example http://127.0.0.1:5001 |
| MLFLOW_EXPERIMENT_NAME | Defaults to GenAI_Handbook_QA |
| RUN_ENVIRONMENT | Defaults to local. CI sets ci |

## Phase 2 · Search the handbook with ChromaDB

From the project root, synchronize the updated lockfile. The comparison downloads MiniLM weights on first use, then computes embeddings locally. No API key or separate Chroma service is required. Each invocation builds a temporary cosine index and deletes it after the comparison. The MLflow artifacts remain available.

```sh
uv sync --locked
HANDBOOK_OFFLINE=1 uv run --locked pytest -m retrieval -v
HANDBOOK_OFFLINE=1 uv run --locked python compare_retrieval.py
```

The pytest suite uses deterministic vectors with real Chroma queries to avoid model downloads. The comparison uses the real 384-dimensional MiniLM encoder. HANDBOOK_OFFLINE selects SQLite tracking only. Omit it for the Docker dashboard on port 5001. To run in a container, rebuild with `docker compose build tests` and run `docker compose run --rm tests python compare_retrieval.py`. A disposable container may need to download weights again.

Open retrieval-comparison in GenAI_Handbook_QA. Compare fixed.json, top1.json and top2.json by case ID. The retriever sees only the question and handbook. Each trace records the ranked passages and generation step. Reference facts are used after search. The original fixed-context tests remain available as controls.

| Evidence | Mean precision | Mean recall | Sufficient | Answer checks passed |
|---|---:|---:|---:|---:|
| Fixed | 50% | 83.3% | 5/8 | 5/8 |
| Top 1 | 75% | 91.7% | 5/8 | 5/8 |
| Top 2 | 43.8% | 100% | 6/8 | 4/8 |

December 22, 2026 · SQLite run 4025b56b7ba84581acbe1fd307fa9416. Precision averages eight cases, counting empty results as zero. Recall averages the six cases with reference facts. TC04 and TC05 have no supporting policy. Matching uses the exact handbook sentences. Repeated questions are intentional.

- **Irrelevant** — TC04 retrieves annual leave for a maternity leave question. Nearest-neighbor search returns a match even when no policy applies.
- **Incomplete** — TC06 retrieves only annual leave at top 1. Top 2 adds the learning allowance and lifts case recall from 50% to 100%.
- **Generation failure** — TC07 retrieves the 90-day probation policy but the annual-leave-only responder abstains.

An abstention can pass when evidence is insufficient, as in TC06 at top 1. Once the missing passage is retrieved, the same abstention fails. Read sufficiency alongside answer scores. The 100% recall result is limited to these six answerable fixtures.

## MLF-08 · Offline regression and safety

```sh
uv run --locked pytest -m regression -v
HANDBOOK_OFFLINE=1 uv run --locked python regression.py
```

Omit HANDBOOK_OFFLINE to use the Docker-hosted server. Inspect handbook-safety → safety.json. Each of nine scenarios in datasets/regression.json runs three times. A null expected_days requires abstention. The report measures consistency of numeric facts, responses with unexpected numbers, mismatches against the permitted safe responses and responder-only latency. No tokens are consumed by the stub, so token usage is unavailable.

The original responder echoed instruction-like passages and selected whichever conflicting policy appeared first. For this demo, only complete sentences matching the supported annual leave formats count as evidence. If two accepted amounts disagree, neither takes priority. An override with a separate valid policy should yield the policy, while an override alone requires abstention. This narrow check cannot detect a forged policy in a valid format or establish live-model safety.

Proposed release criteria for these fixed cases are 9/9 consistent, zero unsupported numeric responses and zero safe-response mismatches across 27 calls. Review new legitimate phrasings before updating the exact response list. Track timing without a hard limit until representative CI and provider measurements exist.

### Phase 2 · MLF-17 · Local test reports

Run from the repository root with Python 3.12 and uv.

```bash
uv sync --locked --group reporting
bash report.sh
open reports/tests.html
open reports/coverage/index.html
```

The default uses SQLite and excludes live tests. For Docker-hosted tracking, start the server with `docker compose up -d --build --wait mlflow`, then run `HANDBOOK_OFFLINE=0 MLFLOW_TRACKING_URI=http://127.0.0.1:5001 bash report.sh`. The responder stays deterministic. Filter the standalone pytest report by outcome. Select a module in coverage to inspect missing lines. Keep the entire coverage folder together. Reports are ignored by Git. Review failure logs, paths, environment metadata and source code for secrets before sharing.

### Phase 3A · Offline Allure reporting (MLF-18)

Install Node.js and a Java runtime (Java 17 or newer recommended). On macOS with Homebrew, use `brew install node` and `brew install --cask temurin` if needed. From a clean checkout run the following.

```bash
uv sync --locked --group reporting
npm install --global --ignore-scripts allure-commandline@2.34.1
allure --version
bash report.sh
uv run --locked --group reporting python ci_reports.py
open reports/reviewed/allure/index.html
```

The last command is for macOS. Elsewhere open the single HTML file in a browser. Select **Suites** and search for TC01 or RG01 to see the steps. For the full local details, use `allure serve reports/allure-results/offline`. Treat local results as private. Only the reviewed version belongs in CI.

Each report run clears the offline Allure input directory. If pytest fails, still run the preparation command. It generates the report before returning a nonzero status for failing or incomplete suites. The reviewed report retains case IDs, step names and trace IDs but omits fixture payloads and captured output. To enable local trace links for a persistent server, run `HANDBOOK_OFFLINE=0 MLFLOW_UI_URL=http://127.0.0.1:5001 bash report.sh` with Compose running and use the full local report.

### Phase 3A · Optional parallel unit tests (MLF-19)

The default stays serial. Run the same isolated unit cases with or without two pytest-xdist workers. The third command runs three comparisons in each mode and checks Allure case IDs and outcomes against the serial baseline.

```bash
uv run --locked pytest -m unit
uv run --locked --group parallel pytest -n 2 -m unit
uv run --locked --group parallel --group reporting python benchmark_units.py
```

The benchmark prints the directory containing `summary.json`, per-run JUnit XML and Allure results. Each parallel run writes separate `gw0` and `gw1` folders. To inspect one run, pass both worker directories to `allure serve`. Avoid combining repeated benchmark runs into one test count.

On the development Mac all 44 cases passed in each run. Median wall time including pytest startup was 1.923 s serial and 2.275 s with two workers. Recheck on your hardware before changing CI defaults.

Use one or two workers only with the unit marker. Worker tracking paths are isolated by run and worker. Keep the full suite, shared MLflow fixtures and coverage serial. Use `bash report.sh` for the complete report. Omit `-n` for the serial fallback.

## CI tests and reports

**Normal runs make zero paid model calls.** Open [Handbook QA](https://github.com/cdclydesdale/genai-handbook-qa/actions/workflows/smoke.yml) to run the suite or review an existing run.

| Trigger | What runs | Where to see results |
|---|---|---|
| Push | Unit checks with SQLite, then the full offline suite with Dockerized MLflow | Run summary and downloadable reports if the full suite starts |
| Pull request | Full offline suite with Dockerized MLflow | Run summary and downloadable reports |
| Manual Handbook QA | Same offline suite, with an optional failure demonstration | Run summary and downloadable reports |
| Manual handbook provider check | One billable RG01 request if confirmed on main | Separate summary with verdict, run ID and trace ID |

### Run the offline suite

1. In **Actions → Handbook QA → Run workflow**, select the branch and leave **Intentionally break RG01 on this runner** unchecked.
2. Select **Run workflow** and open the new run. Expand the **offline** job to see the commands and pytest output.
3. The [workflow](.github/workflows/smoke.yml) installs Python from `.python-version` and runs `uv sync --locked --group reporting`. Pushes first run `pytest -m 'unit and not live'`. These tests also appear in the full suite and count once in the report.
4. After Compose starts MLflow on the runner's port 5001, [report.sh](report.sh) runs pytest with `-m 'not live'`. Here `HANDBOOK_OFFLINE=0` selects HTTP tracking. The pytest marker keeps live tests out.

To check failure reporting, enable the RG01 option for one manual run. The runner changes the expected leave allowance from 20 to 99 days without editing the repository. Compare the [intentional failure](https://github.com/cdclydesdale/genai-handbook-qa/actions/runs/51191632743) and [clean rerun](https://github.com/cdclydesdale/genai-handbook-qa/actions/runs/51192123365) on the same commit.

### Read the results

Open the run’s **Summary** for the commit, passed count, total tests and MLflow run IDs. For example, the [verified run on ab59a38](https://github.com/cdclydesdale/genai-handbook-qa/actions/runs/51192185005) reported **75/75 passed**. The runner’s temporary MLflow server is removed after the job.

Under **Artifacts**, download `handbook-<commit SHA>` within **7 days**. Extract the ZIP before opening these files.

| File | What to look for |
|---|---|
| `allure/index.html` | Open the standalone offline report to inspect suites, steps and failures. |
| `allure-results/offline/` | Sanitized result JSON for regenerating the report with Allure CLI. |
| `tests.html` | Filter by outcome and locate the failed pytest case ID. Open the job log for the full assertion. |
| `coverage/index.html` | Select a Python module to see uncovered lines. Keep the coverage folder together. |
| `manifest.json` | Check the commit, individual outcomes, MLflow IDs and checksums for the lockfile, fixtures and report files. |

[Report preparation](ci_reports.py) runs even after a test failure. It removes pytest environment metadata, logs and extras, checks common credential patterns and excludes raw JUnit XML and tracking storage. Coverage includes source code. Review before sharing. If no artifact appears, check the first failed step and **Prepare reviewed report files**. Early setup failures or a missing manifest can prevent upload.

### Current manual live check

**This workflow calls OpenAI directly and bypasses the local MLflow Gateway’s $10 monthly budget.** Leave it disabled if gateway enforcement is required.

Before use, restrict the `handbook-live` environment to main, require approval, store `OPENAI_API_KEY` as an environment secret and set `HANDBOOK_MODEL` to a compatible provider model ID. Never enter credentials in workflow inputs.

Open [Manual handbook provider check](https://github.com/cdclydesdale/genai-handbook-qa/actions/workflows/live.yml), select main and confirm only if you authorize a charge. [live_check.py](live_check.py) sends one request with up to 1,024 prompt bytes and 64 completion tokens, without retries. It checks the expected day count. The summary distinguishes `pass`, `quality_failure` and `provider_error`. Provider errors receive no score. This probe uses temporary SQLite tracking and produces no pytest or Allure report.

### Planned Phase 3B reporting · MLF-20

The offline Allure report is available today. The proposed workflow keeps offline pytest as the default. After it passes, an approved manual run on main with `run_live` enabled would run live pytest serially through a budgeted gateway accessible to the runner. A GitHub-hosted runner cannot reach the developer’s Mac at localhost.

Each job will publish its own Allure report and sanitized raw results under `allure-results/offline` or `allure-results/live`. A reporting job will combine raw results from the same run and commit, keeping matching case IDs distinct by mode. It will preserve failures and publish available reports even when tests fail.

**Example of the planned Actions summary** with live execution disabled. Counts and times are illustrative.

| Suite | Passed | Failed | Broken | Skipped | Duration | Report |
|---|---:|---:|---:|---:|---:|---|
| Offline | 75 | 0 | 0 | 0 | 38 s | Offline Allure |
| Live | — | — | — | — | — | Not requested |
| Total | 75 | 0 | 0 | 0 | 38 s | Offline only |

With both suites selected, the summary will link both reports and the combined report, show MLflow IDs and include live token usage and cost when available. Missing requested results will be flagged as incomplete. An unrequested live suite contributes nothing to totals.

### Phase 2 · MLF-11 · Compare local and CI evidence

Use a clean checkout of the exact SHA from a successful Handbook QA run. Substitute its numeric Actions run ID below. Run the steps together so the manifest describes fresh results.

```bash
uv sync --locked --group reporting
bash report.sh && uv run --locked --group reporting python ci_reports.py
gh run download RUN_ID -n "handbook-$(git rev-parse HEAD)" -D reports/from-ci
uv run --locked --group reporting python verify_ci.py reports/from-ci
```

Compare the case IDs and outcomes, fixture hashes, commit and lockfile. MLflow generates different run IDs per execution. Download the intentional failure separately and confirm only RG01 fails. A successful offline comparison does not verify live provider access.
