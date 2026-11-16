# Paper-to-code agents: findings, function map, and the task for the next coding agent

Written 2026-11-16 by the literature/review session (Sonnet 5.5, read-only so far). Audience: a coding agent that will build a
per-function test notebook. Everything here is either checked in code (marked **[code]**), taken from project documents
(**[doc]**), my own inference (**[inference]**) or not checked (**[unverified]**). Nothing in this document was run end to end for the code
stages of any agent: only analysis and planning stages were run (section 3).

---

## 1. Purpose

The owner wants to know, for the large function **"generate code from a scientific paper"**, what each of three agents of the Agent Cockpit does at
every sub-function, what is good and bad in each, how many LLM calls each step costs, and what to take from each agent and what to ignore.
The method the owner wants: call the **real function** of each agent, one cell at a time, on the same paper, and look at input, output and the
prompts. The agents: **InternAgent**, **RD-Agent** (general-model implementation), **Paper2Code (PaperCoder)**.

Out of scope for this comparison: InternAgent's idea tree / MCTS discovery loop (owner: not relevant to this function). Out of scope entirely: any
Wunder competition data, any submission.

Design principles the owner and I agreed on (in this conversation):
1. **LLM connectivity is a separate, model-agnostic layer.** One gateway, one log of every prompt/response and call count. The three agents must not be
   changed.
2. **InternAgent's coding harness is a separate black box** (section 4.3): prompt + working folder in; edited files + stdout out. It is replaceable.
3. **Test each function separately, with the real function**, not the demo scripts (section 6).
4. **Call the agents' own entry points and functions only (owner's rule, restated).** Everything built in the Cockpit layer is **not** the object of the test and is not
   evidence about an agent: `paper_analysis_merged.py`, `lit_pipeline.py`, `merged_helpers/`, `internagent_paper.py` (`prepare`), `internagent_oauth.py`, `internagent_claude.py`,
   `paper2code-demo/`, the `rd-agent-demo/` launchers and the Cockpit UI. They may be used only as plumbing (for example a model provider), and anything they add is labelled **OUR LAYER**.

---

## 2. Where the code lives (paths relative to `/Users/romanroman/Documents/ChatGPT/Agent science/`)

| Item | Path |
|---|---|
| Cockpit (UI, adapters) | `agent-cockpit/` |
| Merge orchestrator (analysis stages of all three) | `agent-cockpit/backend/adapters/paper_analysis_merged.py`, helpers `merged_helpers/{rd_extract.py,p2c_run.py}` |
| Literature pipeline built on it | `agent-cockpit/backend/adapters/lit_pipeline.py` |
| InternAgent adapter (paper `prepare`) | `agent-cockpit/backend/adapters/internagent_paper.py`, provider `internagent_claude.py` (`claude -p`), `internagent_oauth.py` |
| InternAgent source | `InternAgent/` (revision fa8c3eed…, see `agent-cockpit/docs/internagent/COMPATIBILITY.md`) |
| RD-Agent source | `RD-Agent/` ; demo and docker runner: `rd-agent-demo/` |
| Paper2Code source | `Paper2Code/` ; **canned demo (do not use as evidence): `paper2code-demo/run_demo.py`** |
| LLM gateway (OpenAI-compatible, Claude mode) | `wunder-challenge/shared/llm_gateway/server.py` (see section 5.1) |
| Virtual environments | `internagent-venv/`, `rd-agent-venv/` (has PyMuPDF), `wunder-venv/` |
| Student guide (partly wrong, see section 7) | `agent-cockpit/STUDENT_GUIDE.md` |

---

## 2a. What OUR Cockpit layer does for each agent (not native; read before trusting any Cockpit output)
The Cockpit (`agent-cockpit/backend/`, `rd-agent-demo/`, `paper2code-demo/`) wraps the three agents. Several things that look like agent functionality are produced by this layer.
Native functionality is described in section 4; where a function below has no native counterpart it is marked **ADDED BY US**.

### InternAgent (the largest layer)
| What the Cockpit does | File | Native counterpart |
|---|---|---|
| **Paper understanding**: PDF → page texts → LLM JSON spec (methods, data, checks, caveats), every item with a quote and page number validated against the text; repair loop for failed quotes; writes `paper_spec.json`, `source_pages.json` | `adapters/internagent_paper.py` (`extract_pages`, `validate_evidence`, `expand_short_quotes`, `repair_evidence`, `prepare`) | **none** (InternAgent never reads the target paper) — ADDED BY US |
| **Task bundle creation**: writes `task_info.json` and `target_study/checklist.json` (and, for a paper task, status `awaiting_data_and_criteria`: data and criteria still have to be supplied); a synthetic regression smoke task with a known answer | `backend/internagent.py` (`prepare_task`, `prepare_paper`), `runners/internagent_paper_worker.py` | **none** (benchmark authors write them) — ADDED BY US; the bundle was accepted by upstream `normalize_sci_task` in a test |
| **Bounded planning** on a verified task, running InternAgent's own agents `generation, reflection, evolution, ranking, method_development, refinement, scholar`; refuses unverified tasks, checks PDF sha256 | `adapters/internagent_planning.py` | partly native (agents), orchestration and the "never claims execution" guard are ours |
| **Paper-derived coding** through the native `perform_experiments`, with our OAuth coding and **Docker** execution at the runner boundary (max 3 iterations, 4 coder calls, 600 s, no network, read-only root, 1 GB); results checked against synthetic ground truth | `runners/internagent_worker.py`, `internagent_runner.py`, `COMPATIBILITY.md` | native loop, our boundaries; native full discovery launcher **not run** |
| **Report judging** with the pinned ResearchClawBench text rubric through our provider (scorer file hash pinned) | `adapters/internagent_judge.py` | wraps native `sci_tasks/evaluation/score.py`; labelled "never a reproduction verdict" |
| **Model providers**: `chatgpt_oauth` and `claude_cli` registered through `ModelFactory`; embeddings: local MiniLM | `adapters/internagent_oauth.py`, `internagent_claude.py` | plumbing |
| Lifecycle, cancellation, progress, metrics, conversation/artifact API, UI panel | `backend/internagent.py`, `runners/internagent_*.py` | none |

### RD-Agent
| What the Cockpit does | Where | Native counterpart |
|---|---|---|
| ChatGPT OAuth backend and sign-in, local embeddings | `rd-agent-demo/chatgpt_backend.py`, `chatgpt_signin.py` | plumbing |
| **Custom CPU Docker runner** (no network) and launchers | `rd-agent-demo/docker/`, `patches/rd-agent-custom-model-env.patch`, `launch_rdagent_ui.py` | native runner is Docker/local; custom image ours |
| **Local patches applied to the vendored `RD-Agent/` checkout.** `git -C RD-Agent diff --stat`: `rdagent/components/coder/model_coder/conf.py` (+3), `model_coder/model.py` (+3), `rdagent/log/ui/app.py` (±61 lines), `web/package-lock.json` | `rd-agent-demo/patches/*.patch` (custom model env, log UI tags, web lock) | **the checkout is not pristine upstream**. The two `model_coder` changes sit on the code path under test; diff them against upstream before calling it "native" |
| Trace parsing for the UI | `backend/rdagent_trace.py`, `runners/rdagent_*.py` | none |

### Paper2Code
| What the Cockpit does | Where | Native counterpart |
|---|---|---|
| **A re-implementation, not the authors' scripts.** `backend/runners/paper2code_real_runner.py` calls itself "authentic … from the authors' repository" but its stage code contains **its own rewritten prompts** (for example the stage-1 plan prompt is a shortened rewrite of the prompt in `codes/1_planning.py`: the authors' "Instructions" block and the "ask to mention unclear points" requirement are missing) and its own driver for stages 1–4 with a subprocess sandbox | `backend/runners/paper2code_real_runner.py` | `Paper2Code/codes/*.py` (checkout is unmodified, `git status` clean except `__pycache__`) |
| **A canned demo**: `paper2code-demo/run_demo.py` writes pre-written plan and code, with hard-coded synthetic data | `paper2code-demo/` | none |
| An OpenAI-client replacement that sends requests through ChatGPT SSO | `paper2code-demo/paper2code_sso_adapter.py` (`patch_openai_for_paper2code`) | plumbing, but it changes the client behind `OpenAI(...)` |

**Consequence for any earlier Cockpit result** (UI runs, "dual" runs in `agent-cockpit/storage/runs`, the student guide): they are results of our layer, not of the native agents. For Paper2Code and InternAgent paper understanding they say nothing about native behaviour.

---

## 3. What I did so far, and what it showed
**Everything in this section is OUR Cockpit layer, not native functionality of the three agents.** It is background, not a test of the agents.

### 3.1 Built a merged analysis tool (paper analysis only)
`paper_analysis_merged.py` is a thin orchestrator. It calls each agent's own function in the agent's own virtualenv and changes none of their code:
- **InternAgent** `backend.adapters.internagent_paper.prepare` (internagent-venv) → verified methods, data, checks with quotes and page numbers.
- **RD-Agent** `rdagent…task_loader.extract_model_from_doc` (rd-agent-venv) → model formulation, variables, hyperparameters.
- **Paper2Code** `codes/1_planning.py`, planning stage only (rd-agent-venv) → plan, file list, task order, config. Opt-in (`--with-p2c`) because it was
  about 60 % of the tokens and the slowest step in the first four runs.
- The merge adds a second PDF text extractor (PyMuPDF) for the quote check and one JSON + Markdown output.
- LLM route: everything through the owner's own Claude subscription (Sonnet): InternAgent via `COCKPIT_MODEL_PROVIDER=claude_cli`; RD-Agent and Paper2Code
  via the local gateway (`WUNDER_GATEWAY_PORT=19971 WUNDER_GATEWAY_BACKEND=claude`, `MERGED_GATEWAY_URL`).

Test on one paper (Gould & Bonart, queue imbalance): about 136 s wall time in parallel. InternAgent 102 s (its strict quote check failed on math, but a draft was
produced), RD-Agent 24 s (one model with formula and hyperparameters), Paper2Code planning 134 s (four plan stages). 36 of 37 quotes found in the PDF text; one
(lost math symbols) stays `[quote not verified]`. Numbers matched the manual reading (e.g. slope x1 for large tick 2.03–2.73, Table 2). **[measured in this project]**

### 3.2 Compared the merged output with my manual notes
A specialist reading of both versions concluded: the manual review is better for deciding what to test (ranked recipes, effects with table numbers, what changed
since the classics, contradictions); the merged tool is better for checking one claim or implementing one method exactly (page-verified quotes, details
such as "the feature is sampled strictly before the price move"). The tool does not compare across papers. **[measured]**

### 3.3 Built a literature pipeline on top of it
`lit_pipeline.py`: each paper is read once (tool above), then one synthesis call writes a draft review, implementer's cards are inserted verbatim, and an
automatic check compares every significant number of the draft with the PDF text. Typical figures: 7 papers 252 s, 89 of 91 numbers found; 11 papers 363 s,
194 of 197 numbers found. It is a literature tool, **not** a paper-to-code tool.

### 3.4 Today: code-level inspection of all three agents for the paper-to-code function
Read-only. Findings are in sections 4 and 5. The inspection also **corrected several claims I and the project documents had made** (section 7).

---

## 4. Function-by-function description of each agent (paper → code only)

### 4.1 Paper2Code (PaperCoder) — `Paper2Code/`
Upstream paper: Seo, Baek, Lee, Hwang, ICLR 2026, arXiv 2504.17192. Driver: `scripts/run.sh` (PDF/JSON), `run_latex.sh`, `run_llm.sh` (vLLM, default model
DeepSeek-Coder-V2-Lite), `run_latex_llm.sh`. LLM access: `OpenAI` client with `OPENAI_API_KEY`; default `o3-mini`; README estimates $0.50–0.70 for the
Transformer example. **[code, doc]**

| Step | File | Input → output | Notes |
|---|---|---|---|
| Convert PDF → text | **not built in.** Only a README recommendation: external s2orc-doc2json + GROBID (Java service) | PDF → structured JSON | The code reads **no PDF**. The scripts accept `--paper_format JSON` (a JSON file, pasted whole into the prompt) or `LaTeX` (any text file read as a string). **No schema is read** (see 4.1a), so any JSON or plain text works |
| Clean JSON | `codes/0_pdf_process.py` | raw JSON → `*_cleaned.json` | Only cleans an existing JSON. It does **not** read a PDF **[code]** |
| Planning | `codes/1_planning.py` (`1_planning_llm.py` for vLLM) | paper (whole text in the first prompt) → **exactly 4 LLM calls in one growing conversation**: (1) overall plan, (2) architecture design as `[CONTENT]{…}[/CONTENT]` with "Implementation approach", "File list", "Data structures and interfaces" (mermaid class diagram), "Program call flow" (sequence diagram), "Anything UNCLEAR", (3) logic design: "Required packages", "Logic Analysis", "Task list", "Full API spec", "Shared Knowledge", (4) `config.yaml` ("DO NOT FABRICATE details") | saved to `planning_response.json` and `planning_trajectories.json`; the whole paper is re-sent with every later call of the conversation |
| Extract config | `codes/1.1_extract_config.py` | planning trajectories → `planning_config.yaml` | copied to `<repo>/config.yaml` |
| Resolve resources (optional) | `codes/1.2_rag_config.py` | config with model/dataset names → config with concrete Hugging Face ids | uses `HfApi` and an LLM; unusual and useful when the paper uses public models/datasets |
| Analysis | `codes/2_analyzing.py` (`_llm`) | paper + plan + design + task list + config → a "Logic Analysis" of one file | **one independent call per file** in "Task list" (except `config.yaml`); each call re-sends the paper and the whole planning context; saved as `*_simple_analysis_response.json` |
| Coding | `codes/3_coding.py` (`_llm`) | plan + analyses → source files in dependency order (typically 7) | sequential, each file sees the previous ones |
| Run script | `codes/3.1_coding_sh.py` | → `reproduce.sh` | |
| Debugging | `codes/4_debugging.py` | **error log file given by the caller** + repo + planning artifacts → LLM SEARCH/REPLACE edits, `.bak` backups | **Does not execute the code itself.** The caller must run the repo and write the error text (`--error_file_name`) |
| Evaluation | `codes/eval.py` | repo (+ optional gold repo) → LLM-judge score 1–5, averaged over `--generated_n` (8) samples, reference-based or reference-free | judge model o3-mini-high; **model opinion, not an execution test** |
| Benchmarks | `data/`, HF dataset `iaminju/paper2code`, PaperBench | | |

Data handling: the upstream code contains no instruction to create synthetic data (searched `Paper2Code/codes/*.py` for synthetic/dummy/mock/random: nothing).
Whether the LLM invents synthetic data when real data are missing depends on the generated code **[unverified: no real run output exists in the project]**.

### 4.1a Paper2Code internals, verified by reading the code (`1_planning.py`, `2_analyzing.py`, `3_coding.py`, `4_debugging.py`, `utils.py`)
- **Paper intake is schema-free.** `1_planning.py`, `2_analyzing.py` and `3_coding.py` do `paper_content = json.load(f)` (JSON) or `f.read()` (LaTeX) and paste `{paper_content}` into the prompt
  as it is. No key of the JSON is read anywhere in these three stages. `0_pdf_process.py` only deletes keys such as `cite_spans`, `ref_spans`, `eq_spans`, `authors`, `bib_entries`, `year`, `venue`
  when they exist, and is optional. **Consequence: our own PDF text (PyMuPDF) can be given as the "paper" without any GROBID and without mimicking a schema.** The only change is the word "JSON"/"LaTeX"
  in the prompt. Quality of equations and tables then depends on our extraction. (This corrects my earlier statement that a JSON schema had to be imitated.)
- **LLM client:** `OpenAI(api_key=os.environ["OPENAI_API_KEY"])`, no `base_url` argument in the code. Redirecting to a gateway would normally go through the OpenAI SDK environment variable
  `OPENAI_BASE_URL` **[inference from SDK behaviour, to verify]**. The string `o3-mini` in the model name switches on `reasoning_effort="high"`; other names are called plainly.
- **Call graph for a repository with N files in "Task list"** (one `config.yaml` plus N−1 code files; the guide speaks of about 7 files):
  planning 4 calls (one conversation) + analysis ≈ N−1 calls + coding ≈ N−1 calls + `3.1` (`reproduce.sh`) 1 call + optional `1.2_rag_config` + debugging 1 call per invocation + evaluation `--generated_n` (8) calls.
  So about 4 + 2(N−1) + 1 ≈ 17–19 LLM calls for N ≈ 7 before debugging and evaluation **[computed from the code, not measured]**. **Every analysis and coding call re-sends the full paper**, so cost grows with
  (number of calls × paper length).
- **Coding prompt** (`3_coding.py`): context = paper + overview of the plan (`context_lst[0]`) + design (`[1]`) + task list (`[2]`) + `config.yaml` + **all previously written files** + that file's logic analysis. Rules in the prompt: write only this file,
  complete code, "DO NOT FABRICATE any configuration values", "YOU MUST FOLLOW Data structures and interfaces", no TODO. Files are written strictly in task-list order.
- **Stage coupling is by text format, not by schema.** `utils.extract_planning` pulls the three planning answers out of `planning_trajectories.json`; `content_to_json` strips `[CONTENT]` markers and comments and has
  three fallbacks (`content_to_json2/3/4`). `2_analyzing.py` and `4_debugging.py` then require the keys `Task list` and `Logic Analysis` (accepted in three casings) and **stop with an error** if they are missing.
  A model that does not follow the `[CONTENT]{json}[/CONTENT]` format exactly can break the pipeline at stage 2. This matters when Paper2Code is run through Claude via a gateway **[inference; test it]**.
- **Debugging** (`4_debugging.py`) is one LLM call per invocation: input = the text of an error file given by the caller + all Python files of the repo (listed by the task list) + `config.yaml` + `reproduce.sh`;
  **the paper is not sent**. Output = SEARCH/REPLACE blocks that are applied to the files, with `.bak` backups. It never runs the code.
- **Evaluation** (`eval.py`) needs its own OpenAI-compatible judge (`o3-mini-high` in the paper).

### 4.2 RD-Agent (general model implementation) — `RD-Agent/`
Entry: `rdagent general_model <pdf-or-url>` → `rdagent/app/general_model/general_model.py::extract_models_and_implement`:
1. `GeneralModelScenario()` (scenario prompts, background, extraction goal) — `scenarios/general_model/`.
2. `extract_first_page_screenshot_from_pdf` (logged).
3. `ModelExperimentLoaderFromPDFfiles().load(pdf)` — `components/coder/model_coder/task_loader.py`: LLM extraction **per model**: description, formulas,
   architecture, variables, hyperparameters, training hyperparameters, model type; duplicates across documents merged (longest formula kept). **[code, doc]**
4. `QlibModelCoSTEER(scenario).develop(exp)` — the Co-STEER evolving loop (`components/coder/CoSTEER/`):
   - `ModelCoder` (`model_coder/evolving_strategy.py`) writes a PyTorch `model.py` (forward pass).
   - Execution in a runner (Docker or local subprocess; our custom CPU image `rd-agent-demo-cpu:local`, no network).
   - Evaluation (`model_coder/evaluators.py::ModelCoSTEEREvaluator`): runs the model on **fixed synthetic input** (batch 8, 30 features, 40 timesteps, input
     value 0.4, parameter init 0.6), then: shape feedback (expected `(8, model_output_channel)`), **value feedback only if a ground-truth implementation exists**
     (otherwise the ground-truth array is `None`), code feedback (LLM), final feedback and decision. Five feedback fields: execution, shape, value, code, final.
   - Knowledge base of successful and failed tasks (`CoSTEER/knowledge_management.py`), used to skip tasks that failed too often.
   - `CoSTEERSettings.max_loop = 10` in `CoSTEER/config.py`; the student guide says `MAX_EVO_LOOP` default 3 **[unverified which is active]**.
5. Output: **one `model.py`** (not a pipeline: no data loading, training loop, loss or evaluation).
Evidence of real runs in the project: `rd-agent-demo/results/faded-bamboo/README.md` (one round, evaluator decision true, output shape `(8, 1)`; independent
Docker test on synthetic data; the README itself says "not full paper replication"); first run `ripe-cilantro` hit a broken Conda in native evaluation.

### 4.3 InternAgent — `InternAgent/` (paper reproduction path, "sci_tasks")
`docs/sci_tasks.md`: given a paper, its data and criteria, the agent writes analysis code from scratch, runs it, debugs iteratively, writes a report and is
scored against the paper's findings. Typical 30–90 minutes. **This is scientific-analysis reproduction, not "build an ML repository from a paper".**
- Native entry: `scripts/run_sci.sh` → `launch_discovery.py --task <dir> --exp_backend claudecode`.
- Task folder: `task_info.json` (goal and data description), `data/`, `target_study/{paper.pdf, checklist.json (weighted criteria), images/}`, `related_work/`.
- Code writing is delegated to a **harness**: `internagent/experiments_utils_claude.py::ClaudeRunner.run(prompt, cwd)` executes
  `claude --permission-mode acceptEdits --model <model> <prompt>` with `cwd=<experiment folder>` and returns stdout. iFlow has a parallel implementation
  (`experiments_utils_iflow.py`). **[code]**
  - Contract (black box): **in** = prompt text, working folder, model name; **out** = files changed in that folder + stdout text (used as a log).
    The harness is replaceable by any CLI that honours "(prompt, folder) → edits files".
  - InternAgent itself then executes the experiment (`run_experiment`, own subprocess with timeout), reads return code and traceback and builds the next prompt.
  - The same harness writes the final report (`_generate_report_with_claude`).
- Scoring: `internagent/sci_eval.py` against `checklist.json`.
- Model layer (separate from harness): `internagent/mas/models/base_model.py` (`generate`, `generate_json`, `generate_with_messages`, `embed`, `from_config`);
  `ModelFactory.register_model` lets us add a provider (done: `chatgpt_oauth`, `claude_cli`). Changing the provider does **not** change the harness
  (`COMPATIBILITY.md`).
- **NOT native (OUR LAYER, not InternAgent functionality):** the Cockpit adapter provides paper `prepare` (page text, JSON summary of methods, data, checks, caveats; **each item with a quote and page
  number verified against the text**; strict, fails on math-heavy passages); task preparation; and a smoke run of the native experiment loop in Docker (max 3
  iterations, 4 coder calls, 600 s total, 60 s per container, no network, read-only root, 1 GB, one CPU, results checked against synthetic ground truth).
- Status: **"Native full reproduction: NOT RUN"** (audit of 2026-10-23). The Cockpit server cannot run the InternAgent stage with Claude because its environment filter does not
  pass `USER` and `LOGNAME`. **[doc]**
- The discovery loop uses an idea tree (MCTS); excluded from this comparison.

---

### 4.3a InternAgent native path, verified in `launch_discovery.py`, `internagent/stage.py`, `internagent/prompts.py`, `internagent/experiments_utils_claude.py`, `internagent/sci_eval.py`
- **InternAgent does not read the target paper.** No code parses `paper.pdf`. `normalize_sci_task(task_dir, …)` reads only `task_info.json` (`task` text and a `data` list with names/descriptions) and
  `target_study/checklist.json` (weighted criteria: `type`, `weight`, `content`) and writes a synthetic `prompt.json` ("Reproduce the findings from a scientific paper in the {domain} domain…").
  `data/`, `related_work/` and `target_study/` (which holds `paper.pdf`, `checklist.json`, images) are **symlinked into every experiment workspace** (`stage.setup_sci_experiment_folder`) and are visible to the coding harness;
  the coder prompt only mentions `related_work/` and `data/` **[inference: the harness can open `target_study/paper.pdf` and the checklist; whether that is intended is not stated]**.
  PDF reading exists only in its literature-search tools for related work (`mas/tools/literature_search.py`, `mas/tools/utils.py` with pdfplumber), not for the target paper.
- **Who writes `task_info.json` and `checklist.json`?** In the benchmark (ResearchClawBench, submodule `sci_tasks/`) the benchmark authors. **There is no native function that creates them from a PDF.**
  For our paper someone (a human or an LLM step that we write) must author them. Such a step is NON-NATIVE and must be labelled so. The submodule's `sci_tasks/tasks/` folder is **absent locally** (only `evaluation/` and `workspaces/` are present), so no shipped task is available to run natively **[to check]**.
- **What the coder implements.** `CODER_PROMPT_SCI_TASK` = "Reproduce the findings … by implementing the following approach": `{idea_description}` + `{method}` (an idea produced by the agent's own idea stage — out of scope here) + research task + data manifest +
  the checklist (count and 200-character previews) + workspace layout (`code/experiment.py`, `outputs/`, `report/report.md` required, `report/images/`) + "up to {max_runs} runs; each run executes `bash launcher.sh`; do NOT modify `launcher.sh`".
- **Loop.** The harness edits files → InternAgent runs `launcher.sh` → scores the run → `NEXT_EXPERIMENT_PROMPT_SCI` (results, "weakest checklist items", "respond ALL_COMPLETED if done") → next run. Final report also by the harness.
- **Scoring.** `sci_eval.score_run(workspace, checklist_path, model="gpt-5.1")` is a thin adapter over the ResearchClawBench scorer (`internagent/rcb_evaluation`): an LLM judge scores the written `report/report.md` and figures against each checklist item.
  So the native "verification" is **an LLM reading a report**, not an execution comparison with the paper's numbers.
- **Native entry points to call directly:** `scripts/run_sci.sh` / `python launch_discovery.py --config config/default_config.yaml --task <dir> --exp_backend claudecode`; functions `launch_discovery.normalize_sci_task`,
  `internagent.experiments_utils_claude.perform_experiments`, `ClaudeRunner.run`, `internagent.sci_eval.score_run`. LLM provider: `internagent/mas/models/` (`ModelFactory`).

## 5. Comparison matrix for the whole function

(✔ implemented in code · ~ partial · — absent)

| # | Function | Paper2Code | RD-Agent | InternAgent |
|---|---|---|---|---|
| 1 | Paper intake | ~ no PDF parser of its own; accepts any JSON or any text file as the paper (pasted whole into the prompt); optional key-cleaning script | ✔ PDF/URL, first-page screenshot | — no paper parsing: PDF only symlinked into the workspace (`target_study/`, `related_work/`) for the harness |
| 2 | Paper understanding (claims, methods, data, caveats) | ~ inside plan | ~ models only | — native input is a human-written `task_info.json` + `checklist.json`; page-verified quotes exist only in OUR Cockpit `prepare` |
| 3 | Spec extraction (formulas, variables, hyperparameters) | ~ in plan/analysis | ✔ structured per model | — (criteria in `checklist.json` instead) |
| 4 | Repository plan (files, classes, order) | ✔ | — | — |
| 5 | Per-file analysis (logic, interfaces, tensors) | ✔ | — | — |
| 6 | Config and external resources | ✔ `config.yaml`; `1.2` resolves HF ids | ~ hyperparameters only | — |
| 7 | Data handling | ~ contract only in upstream | ~ synthetic test input | ✔ real data files from the task |
| 8 | Code generation | ✔ multi-file repo + `reproduce.sh` | ~ single `model.py` | ✔ `code/experiment.py` via harness, implementing an idea from its own idea stage |
| 9 | Execution | — (caller runs) | ✔ Docker/local runner | ✔ own subprocess; Docker in our adapter |
| 10 | Verification | — (LLM judge only, at the end) | ✔ shape, value (needs gt code), execution, code, final | ✔ criteria scoring, `sci_eval` |
| 11 | Debug/repair loop | ✔ SEARCH/REPLACE from an error file | ✔ Co-STEER rounds | ✔ iterate on traceback |
| 12 | Memory of failures | — | ✔ knowledge base | ~ task memory |
| 13 | Final-quality evaluation | ✔ `eval.py` (model opinion) | ~ gt-based only in benchmark | ✔ ResearchClawBench LLM judge of the report against `checklist.json` (`sci_eval.py`) |
| 14 | Written report | — | — | ✔ |
| 15 | Cost / model | ✔ documented (o3-mini ≈ $0.5–0.7; vLLM option) | not measured | not measured |
| 16 | Benchmarks | ✔ Paper2Code, PaperBench | ✔ `benchmark/` | ✔ sci tasks by domain |

### 5.1 LLM and harness layers (the agreed split)
- **LLM layer:** RD-Agent and Paper2Code speak an OpenAI-compatible protocol, so one gateway can serve both (`wunder-challenge/shared/llm_gateway/server.py`,
  Claude mode maps neutral model names to Sonnet). InternAgent uses its own provider interface (`BaseModel`/`ModelFactory`).
- **Harness layer:** only InternAgent has one. RD-Agent and Paper2Code get code from plain model replies and write/run files themselves.
- **Caveat [inference]:** the connection is separable, the behaviour is not. Paper2Code and RD-Agent prompts were written for OpenAI models; output formats and function-calling
  conventions differ between models. Running them on Sonnet measures the **pipelines under a foreign model**, not their native mode. Record this in every conclusion.

### 5.2 Plus and minus (my assessment; hypotheses until the notebook confirms them) [inference]
- **Paper2Code** — plus: the only real repository planner (plan, per-file analysis, dependency order, config, optional HF id resolution), a repair format that is easy to
  apply, an evaluator and benchmarks, documented cost. Minus: no PDF parser of its own (the README points to GROBID), no execution, no verification beyond an LLM judge, no quotes/pages, the whole paper is re-sent in every call (≈17–19 calls for a 7-file repo), strict text-format coupling between stages.
- **RD-Agent** — plus: best structured spec extraction, a real execute-and-evaluate loop with five feedback axes, failure memory. Minus: produces one model file only,
  tests on a constant synthetic tensor, value check usually unavailable (no gt code), Qlib-oriented, no quotes/pages.
- **InternAgent** — plus: real data handling, a loop of up to N runs scored against a weighted rubric, a required written report, an agentic coding harness. Page-verified quotes are NOT a native plus: they belong to our Cockpit `prepare`. Minus: scientific-analysis
  scope rather than ML repositories, native reproduction never run by us, strict quote check fails on math, harness runs with `acceptEdits` and needs sandboxing.
- **What to take:** Paper2Code stages 4–6 and 8 + repair format; RD-Agent stages 3, 10–12; InternAgent stages 7, 13, 14 and the harness boundary (stage 2 is not native: it needs a `task_info.json` and a `checklist.json` written by someone).
  **What to ignore:** Paper2Code's judge score as proof of fidelity; RD-Agent's Qlib scenarios and constant-input test as final verification; any InternAgent native-run claim until
  someone runs it.
- **Missing in all three:** comparison with the **number reported in the paper** on real data; a causality/look-ahead audit; a formula-fidelity check (units, lags, signs);
  a second reader of the diff.

---

## 6. Corrections to earlier statements (read before trusting other documents)

1. **`paper2code-demo/run_demo.py` is a canned script.** Its stages 1–3 write pre-written text and code (`get_skin_in_the_game_artifacts`, fixed templates); the client object is passed
   but unused in the stage functions I read. Its synthetic data generator hard-codes the answer (true OG coefficient −0.15, seed 42). **Nothing produced by this script is evidence
   about Paper2Code.** [code]
2. **`STUDENT_GUIDE.md` §5 claims both RD-Agent and Paper2Code gave γ₁ = −0.1481, t = −80.93 and "replicated the paper".** I found that number in no result file; it is circular given point 1; and
   `rd-agent-demo/README.md` itself says successful execution does not reproduce published results. Treat as unverified. [code/doc]
3. **Paper2Code `4_debugging.py` does not execute code** and `0_pdf_process.py` does not convert PDFs (section 4.1). The guide's description is wrong on both. [code]
4. In this conversation I first said "Paper2Code data: contract only" and "both agents replicated the finding"; both statements are retracted as above.
5. The Cockpit's "authentic" Paper2Code runner is a rewrite with shortened prompts, and the vendored RD-Agent has local modifications (section 2a). Neither is native.
6. I listed InternAgent's page-verified quotes and "paper understanding" as InternAgent strengths: they are ours (section 2a).
7. I said Paper2Code "needs JSON from GROBID" and that a substitute would have to imitate its schema. **Wrong on the second point:** the code reads no schema (section 4.1a). GROBID is only a README recommendation for producing the JSON.

---

## 7. Task for the coding agent

### 7.1 Goal
Build a **Jupyter notebook** (plus small runner scripts) in which each cell calls **one real function** of one agent on the same paper, and shows: input, the exact prompts sent to the LLM, the
output, and counters (LLM calls, tokens in/out, seconds). From it we will judge, per function: quality, faithfulness to the paper, number of calls, cost, failure modes; and decide what to take and what to ignore.

### 7.1a The notebook is a debugger for each agent's whole pipeline (owner's requirement)
The aim is **not** a score table. The owner wants to walk, function by function, through the **entire paper-to-code pipeline of each agent** and see **what information moves where** — practically a debug mode.
Therefore for **every function in the agent's call graph** (inventory in section 8) the notebook must show, in this order:

1. **Where it is**: file, function, signature, and which function called it.
2. **Input**: the actual object(s) received (type, size, a preview in the cell and the full object saved to a file). For files: path, size, hash.
3. **LLM traffic, if any**: model, parameters (for example `reasoning_effort`, `json_mode`), every message with its role, **the complete prompt text**, and the raw response. Retries and fallbacks shown as separate attempts
   (examples that exist in the code: RD-Agent `extract_model_from_doc` retries up to 10 times when the JSON block does not parse; `implement_one_task` shortens the knowledge in the prompt until it fits the token limit;
   Paper2Code `content_to_json` has three fallback parsers).
4. **Parsed output**: what the function returned and what **the next function actually consumes** (after parsing, cleaning, key lookups). If the next stage reads a key (`Task list`, `Logic Analysis`, `code`) show that key's value.
5. **State changes**: files written or edited (listing and diff before and after), workspace, knowledge base, checkpoints, counters, environment variables read.
6. **Cost**: LLM calls (separate counts for model and harness), tokens in/out, seconds.
7. **Data-flow ledger**: one row per artifact: producer → artifact (name, path, size) → consumers. At the end the notebook prints the whole flow per agent as a table (and, if easy, a diagram), so that a reader sees which information reaches the coder and which does not
   (for example: Paper2Code's debugging step never receives the paper; InternAgent's coder prompt receives only 200-character previews of the checklist items).
8. **Control**: each step is a separate cell; every cell can be **re-run from its cached input** and with an edited input or prompt ("what if"), without re-running earlier steps. Between cells the notebook may stop and wait.

How to get this without editing the agents (suggestions, the coding agent may choose better): wrap the LLM client at the lowest layer (gateway log, or a thin wrapper around the client object); wrap or trace the listed functions at the call boundary in the runner process
(decorators applied at import time, or `sys.setprofile` restricted to the agent's source paths) to log arguments and return values; snapshot the working folder before and after every step; for InternAgent additionally wrap `ClaudeRunner.run`.
For the scripts of Paper2Code the "functions" are the stage scripts plus their helpers in `utils.py`; run them as the authors do (command line) and read their saved artifacts, and also import the helpers to show the parsing steps in isolation.

**Coverage rule:** every inventory item in section 8 either has a cell or an explicit line "not run because …".

### 7.2 Inputs
- Paper under test (owner's choice): `/Users/romanroman/projects/LOB1/papers/Limit Order Book Event Stream Prediction with Diffusion Model.pdf` **[existence not verified by me]**. It is a generative
  event-stream model: a hard case for all three agents (RD-Agent's constant-tensor test does not fit generators; InternAgent needs data and a checklist).
- Recommended control paper with a known number (decide with the owner): Gould & Bonart, queue imbalance, arXiv 1512.03492 (e.g. out-of-sample AUC MSFT 0.762, Table 4). Real data are not available in the project; a control
  would test extraction and code fidelity only, not the number.
- Open decisions to ask the owner before spending tokens: (a) one paper or two; (b) token/subscription budget per full pass; (c) paper intake for Paper2Code: its code takes any JSON or any text file as the paper (section 4.1a), so no GROBID and no schema imitation is needed. Preferred order: the arXiv LaTeX source if the paper has one (native), else our PyMuPDF text passed as the paper (flag the deviation: equation/table quality). GROBID is optional and needs Java (a global install: ask the owner). Budget: the owner said **no limit**.

### 7.3 Architecture of the notebook
- One notebook, **three runner scripts**, one per virtualenv (`internagent-venv`, `rd-agent-venv`, a third for notebook glue). A cell calls a runner via `subprocess`, the runner returns JSON. Do not mix environments in one kernel.
- **LLM tap (no changes to agent code):**
  - RD-Agent and Paper2Code: route through the local gateway; log every request and response there (prompt, response, model, tokens, time). Count calls from the log.
  - InternAgent model layer: log in the provider (`internagent_claude.py` / `claude -p`).
  - InternAgent harness: wrap the boundary `ClaudeRunner.run`: log `prompt`, `cwd`, a file listing/diff before and after, stdout, return code. For Paper2Code/RD-Agent a harness is not used; do not add one in the baseline.
- **Cache every stage's inputs/outputs to disk**, keyed by (function, paper hash, model, prompt hash). Re-running a cell must not spend tokens. Stop before every expensive stage and print the estimate.
- **Run cheap stages at least twice** to see nondeterminism (extraction, planning).

### 7.3a Native entry points to call (all paths relative to the repository root)
| Agent | Direct entry points |
|---|---|
| Paper2Code | the scripts exactly as `Paper2Code/scripts/run.sh` calls them: `codes/0_pdf_process.py` (optional), `1_planning.py`, `1.1_extract_config.py`, `1.2_rag_config.py` (optional), `2_analyzing.py`, `3_coding.py`, `3.1_coding_sh.py`, `4_debugging.py`, `eval.py`; arguments `--paper_name --gpt_version --paper_format JSON|LaTeX --pdf_json_path/--pdf_latex_path --output_dir [--output_repo_dir]`; environment `OPENAI_API_KEY` (and, to reach a gateway, the OpenAI SDK variable `OPENAI_BASE_URL` — to verify) |
| RD-Agent | `rdagent general_model <pdf>` (CLI) and its Python functions `rdagent.app.general_model.general_model.extract_models_and_implement`, `rdagent.components.coder.model_coder.task_loader.ModelExperimentLoaderFromPDFfiles().load`, `rdagent.scenarios.qlib.developer.model_coder.QlibModelCoSTEER(scenario).develop`, evaluator `ModelCoSTEEREvaluator` |
| InternAgent | `scripts/run_sci.sh` / `launch_discovery.py --task <dir> --exp_backend claudecode`; `launch_discovery.normalize_sci_task`; `internagent.experiments_utils_claude.perform_experiments`, `ClaudeRunner.run`; `internagent.sci_eval.score_run`; model layer `internagent/mas/models/` |
Model access for the three is plumbing, not a test subject: the OpenAI-compatible gateway for Paper2Code and RD-Agent, a registered provider for InternAgent (both already exist and may be reused).

### 7.4 Cells (minimum set; one section per function in section 5)
1. Intake: PDF → text/JSON per agent (InternAgent page text; RD-Agent loader; Paper2Code JSON/LaTeX path).
2. Understanding: **there is no native InternAgent function for this step.** Show the native `normalize_sci_task` on a `task_info.json` + `checklist.json` that the notebook author writes from the paper (label them NON-NATIVE INPUT) and the exact `CODER_PROMPT_SCI_TASK` text it produces. Do **not** call Cockpit's `prepare`.
3. Spec extraction: RD-Agent `extract_model_from_doc` (call the loader's function, not the whole `general_model`).
4. Planning: Paper2Code `1_planning.py` → show the four artifacts; `1.1_extract_config`; optional `1.2_rag_config`.
5. Per-file analysis: Paper2Code `2_analyzing.py` on **one** file first.
6. Code generation: Paper2Code `3_coding.py` on one file; RD-Agent `ModelCoder` through the Co-STEER loop with `max_loop` fixed and printed; InternAgent native `experiments_utils_claude.perform_experiments` / `ClaudeRunner.run` on that task folder (prompt shown first; harness replaceable at `ClaudeRunner.run`).
7. Execution/verification: run generated code **only in Docker without network** (RD-Agent's `rd-agent-demo-cpu:local` runner or equivalent), with no Wunder data. Show RD-Agent's five feedback fields. For Paper2Code run the repo yourself and capture the error text.
8. Repair: feed a real error file to `4_debugging.py`; show the SEARCH/REPLACE edits and the `.bak` files.
9. Evaluation: `eval.py` reference-free on the generated repo (note: needs an OpenAI-compatible judge; use the gateway and record the model); InternAgent `sci_eval` only if a checklist exists.
10. Summary table: per function — calls, tokens, seconds, output size, faithfulness check result (spot check by a human against the PDF), failure notes.

### 7.5 Acceptance checks ("done right")
- Each cell shows the **exact prompt** and the **raw response**; counts from the gateway log equal counts shown in the cell.
- **Coverage:** every row of section 8 has a cell or an explicit "not run because …"; the final data-flow ledger lists every artifact with producer and consumers (section 7.1a, item 7).
- **Debug mode works:** any cell can be re-run from its cached input, and with an edited input or prompt, without re-running earlier cells (show one example per agent).
- No agent source file changed (verify with `git status`/diff on `InternAgent/`, `RD-Agent/`, `Paper2Code/`).
- A fixed faithfulness sample: 10 facts (formulas, hyperparameters, data requirements) per agent, checked against the PDF, reported as k/10.
- Reproduction check for the control paper: report which numbers/formulas were extracted correctly; do **not** claim replication from synthetic data.
- Report for every conclusion which model produced it (Sonnet via gateway) and the caveat in 5.1.
- Anything not run is marked "not run". Never fill a table cell from documentation: documentation-derived cells are marked `[doc]`.

### 7.6 Constraints (mandatory)
Copy this block verbatim into every helper or sub-agent brief.

> **Strict Safety & Permission Rules (MANDATORY).** The agent is FORBIDDEN from automatically executing: file deletion (`rm`, `rm -rf`, `unlink`, `rmdir`, `shred`, `os.remove()`,
> `shutil.rmtree()`); permissions/ownership (`chmod`, `chown`, `chgrp`, `chflags`, `os.chmod()`); privilege escalation (`sudo`, `su`, `doas`, `pkexec`); destructive git
> (`git reset --hard`, `git clean`, `git restore .`, `git push --force`, `git branch -D`); disk operations (`dd`, `mkfs`, `diskutil`); process/power (`kill -9`, `killall`,
> `shutdown`, `reboot`); remote execution (`curl | bash`, `wget | sh`, `eval`); global system packages (`brew install`, `pip install` outside the project venv). Before running ANY of
> these the agent must ask the user, stating the exact command line, the target paths and the reason, and wait for an explicit "Yes / Proceed". A blocked attempt counts as a miss, so do
> not include such commands even as no-ops.

Additional rules for this task:
- **Do not submit anything** to any competition or external service. No Wunder data, no starter-pack files, no `*.parquet`.
- Use only the owner's Claude subscription through the existing gateway/provider. No other vendor or outside model without the owner's explicit permission in the owner's own window.
- Do not edit the agents. Wrapping or monkey-patching at the call boundary is allowed in runner code only.
- **Call native entry points only** (section 1, principle 4; list in 7.3a). No Cockpit module is a test subject. Every cell states in its header which native function or script it calls, with its path.
- Generated code runs only in Docker with `--network none`, read-only root, limited memory.
- Do **not** use `paper2code-demo/run_demo.py` or `backend/runners/paper2code_real_runner.py` as a test of Paper2Code; call the authors' scripts in `Paper2Code/codes/`.
- Before testing RD-Agent, run `git -C RD-Agent diff` and list the local modifications on the code path under test (section 2a); record whether the test ran with or without them (a clean upstream checkout in a separate folder is preferable).
- Generic search queries only; do not put project, competition or account names into any query.
- If you must delete or overwrite something, stop and ask (the rules above).

### 7.7 Deliverable
`agent-cockpit/docs/paper-to-code-agents/NOTEBOOK_REPORT.md` plus the notebook, runner scripts, gateway logs and cache. The report: (1) per-function table with counts and a verdict, (2) the prompts of the
three most consequential functions quoted, (3) failures and surprises, (4) what to take / ignore with evidence from the notebook, (5) list of claims in this document that the notebook confirmed or refuted.

---

## 8. Call-graph inventory per agent ("every function" in section 7.1a means these)
Built by reading the native code; the coding agent must re-verify and complete it by tracing (new items found while tracing are added to the report). LLM = the step makes at least one model call.

### 8.1 Paper2Code (authors' scripts, in the order of `scripts/run.sh`)
| # | Step | File | LLM | Inputs → outputs |
|---|---|---|---|---|
| 0 | PDF → JSON | external (s2orc-doc2json + GROBID) | no | optional; or LaTeX source; or our text (flagged) |
| 1 | Clean JSON | `0_pdf_process.py` (`remove_spans`) | no | JSON → cleaned JSON |
| 2 | Plan (4 calls, one conversation) | `1_planning.py` | yes ×4 | paper → `planning_response.json`, `planning_trajectories.json`, `accumulated_cost.json` |
| 3 | Extract config | `1.1_extract_config.py` | no | trajectories → `planning_config.yaml` |
| 4 | Resolve resources (optional) | `1.2_rag_config.py` | yes | config → config with Hugging Face ids |
| 5 | Per-file analysis | `2_analyzing.py` | yes ×(files−1) | paper + planning + config → `*_simple_analysis_response.json`, `*_trajectories.json` |
| 6 | Coding | `3_coding.py` | yes ×(files−1) | paper + planning + config + earlier files + analysis → repo files, `coding_artifacts/` |
| 7 | Run script | `3.1_coding_sh.py` | yes ×1 | → `reproduce.sh` |
| 8 | Debugging (caller supplies the error text) | `4_debugging.py` (`parse_and_apply_changes`) | yes ×1 per run | repo + error file → SEARCH/REPLACE edits, `.bak` |
| 9 | Evaluation | `eval.py` | yes ×`generated_n` | repo (+ gold repo) → score 1–5 |
| h | Helpers to show in isolation | `utils.py`: `extract_planning`, `content_to_json` (+`2`,`3`,`4`), `extract_code_from_content` (+`2`), `format_json_data`, `cal_cost`, `print_log_cost`, `read_python_files`, `extract_json_from_string` | no | parsing between stages |

### 8.2 RD-Agent (`rdagent general_model <pdf>`)
| # | Step | Function | LLM | Inputs → outputs |
|---|---|---|---|---|
| 1 | CLI / entry | `rdagent.app.cli` → `general_model.extract_models_and_implement` | no | path → orchestrates below |
| 2 | Scenario | `GeneralModelScenario()` (`scenarios/general_model/scenario.py`, `prompts.yaml`) | no | scenario description text used in coder prompts |
| 3 | First-page image | `extract_first_page_screenshot_from_pdf` | no | PDF → image (logged only) |
| 4 | Read PDF | `load_and_process_pdfs_by_langchain` (`document_reader.py`) | no | PDF → `{file: text}` |
| 5 | Extract models | `extract_model_from_docs` → `extract_model_from_doc` | yes, ≥1 per document, retries up to 10 | text → `{model: {description, formulation, variables, …}}` |
| 6 | Merge | `merge_file_to_model_dict_to_model_dict` | no | per-file dicts → one dict (duplicates merged) |
| 7 | Build experiment | `ModelExperimentLoaderFromDict.load` → `QlibModelExperiment`, `ModelTask` | no | dict → tasks |
| 8 | Evolve | `QlibModelCoSTEER(scenario).develop(exp)` → `EvolvingItem.from_experiment` → `RAGEvoAgent.multistep_evolve(max_loop)` | — | loop of the rows below |
| 8a | Knowledge query | `CoSTEERRAGStrategy` / `CoSTEERQueriedKnowledge` (`knowledge_management.py`) | embeddings (local) | similar successful tasks, former failed traces |
| 8b | Code one task | `ModelMultiProcessEvolvingStrategy.implement_one_task` + `assign_code_list_to_evo` | yes ×1 per task per round (JSON mode `{code}`; prompt shortened until it fits the token limit) | task + knowledge + current `model.py` → new `model.py` in the workspace |
| 8c | Execute | `ModelFBWorkspace.execute` (runner: Docker or local) with a fixed synthetic input; and the ground-truth workspace if present | no | `model.py` → output array, execution log |
| 8d | Shape check | `shape_evaluator` | no | array → text + decision |
| 8e | Value check | `value_evaluator` (only if ground truth exists) | no | arrays → text + decision |
| 8f | Code critique | `ModelCodeEvaluator.evaluate` | yes ×1 | code + task + execution + value feedback → text |
| 8g | Final verdict | `ModelFinalEvaluator.evaluate` | yes ×1 | all feedback → final feedback and decision |
| 8h | Knowledge update, fallback | `generate_knowledge`, `should_use_new_evo`, `_exp_postprocess_by_feedback` (raises `CoderError` when failed) | no | best acceptable round kept |
So at least **3 LLM calls per task per round** (coder, code critique, final) plus extraction; up to `max_loop` rounds (10 in `CoSTEER/config.py`; unverified which value is active).

### 8.3 InternAgent (native `launch_discovery.py … --exp_backend claudecode` for a sci_task)
| # | Step | Function | LLM / harness | Inputs → outputs |
|---|---|---|---|---|
| 1 | Entry, arguments, config | `launch_discovery.main`, `parse_arguments`, `config/default_config.yaml` | no | task folder → settings |
| 2 | Task type | `detect_task_type` | no | folder → `sci` |
| 3 | Task → prompt | `normalize_sci_task` | no | `task_info.json` + `target_study/checklist.json` → `prompt.json` |
| 4 | Idea stage (**decision: trace it as a black box, or inject one fixed idea to isolate the coding steps**) | `stage.IdeaGenerator`, `mas/workflow/orchestration_agent.py`, agents (`generation`, `reflection`, `evolution`, `ranking`, `method_development`, `refinement`, `scholar`, `survey`), `mas/tools/literature_search.py` | yes (many) | prompt → ideas with `description` and `method` |
| 5 | Workspace | `ExperimentRunner.run_experiments` → `_run_single_experiment` → `setup_sci_experiment_folder` | no | idea → folder with symlinks (`data`, `related_work`, `target_study`), empty `code/`, `outputs/`, `report/`, `launcher.sh`, baseline `run_0/final_info.json` |
| 6 | Coder prompt | `experiments_utils_claude._build_sci_initial_prompt` with `prompts.CODER_PROMPT_SCI_TASK` | no | idea + task + data manifest + checklist previews → prompt |
| 7 | Harness call | `run_claude_experiment` → `perform_experiments` → `ClaudeRunner.run(prompt, cwd)` | **harness** (`claude` CLI, `acceptEdits`) | prompt + folder → edited files + stdout |
| 8 | Run | `run_experiment` (`bash launcher.sh`, timeout, `info_traceback`) | no | folder → return code, stdout/stderr, `final_info.json` |
| 9 | Score | `_handle_sci_run_scoring` → `sci_eval.score_run` → ResearchClawBench `_read_report`, `_find_generated_images`, `_score_single_item` per checklist item | yes (one judge call per item) | `report/report.md` + images + checklist → scores |
| 10 | Next prompt | `prompts.NEXT_EXPERIMENT_PROMPT_SCI` (results, weakest items, "ALL_COMPLETED") | harness | loop back to 7 up to `max_runs` |
| 11 | Report | `_generate_report_with_claude`; `stage.ReportWriter.generate_reports` / `generate_markdown_report` | harness / no | → `report/report.md`, idea-level reports |
| 12 | Experience (optional) | `launch_discovery._generate_experiences_for_round`, `mas/agents/experience_agent.py`, `exp_analyze_agent.py` | yes | not needed for the first pass; list as "not run" |

---

## 9. Unverified or open
- Whether the real Paper2Code pipeline invents synthetic data when data are missing (no real run output in the project).
- Which `max_loop` applies to RD-Agent in our runner (settings say 10, guide says 3).
- Whether InternAgent's native sci-task reproduction works in our setup (audit says not run).
- Token cost of RD-Agent and InternAgent for the paper-to-code path (not measured).
- That the diffusion paper file exists at the path given.
- How `paper2code-demo` bridged the GROBID JSON input (the demo bypasses it).
- Whether Claude (via the gateway) follows Paper2Code's `[CONTENT]{json}[/CONTENT]` formats well enough for stages 2–4 not to stop on a missing key; whether `OPENAI_BASE_URL` redirects its client to the gateway as expected.
