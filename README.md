# VCC: Video Corpus Compiler

Code for *Learning to Compile Video Corpora for Agentic Analysis*.

VCC learns how to organize a multimodal video corpus for an agent that answers analytical
questions about it. It starts from a coding agent working on the raw corpus files. A proposer reads
the agent's answers and traces on training questions and writes a revised version of the agent.
Each revision can change the corpus representation, the tools over it, and the strategies the agent
follows. A revision is kept when it improves accuracy or lowers the cost of a question. The result,
the **compiled corpus**, is then reused on new questions, on a larger corpus, or on another sport.

The benchmark, **VCI** (Video Corpus Intelligence), has analytical questions over basketball, soccer
and hockey seasons: game video, game reports and statistics.

## What is here

```text
evosearch/              the package: corpus access, representations, tools, the agent, the loop
evosearch/representations/
  raw_files/            Coding agent: a shell over the raw corpus files
  flat_es/              Retrieval agent: search over one index of documents and clips
  graph_es/             + Graph: events and players as a graph (oracle/ and default/ variants)
  hierarchy_es/         + Hierarchy: seasons, months, games and periods, down to time segments
experiments/templates/  compile.yaml and port.yaml, the two experiment templates
experiments/common/     the proposer's instructions (SKILL.md, PORTING.md, ...)
configs/                corpora, GPU layout, scopes
benchmarks/sets/        question sets: questions.json per set
scripts/                node, build and import helpers
slurm/                  the SLURM jobs the scripts submit
tests/
```

Names in the paper and in the code:

| Paper | Code |
|---|---|
| ground-truth descriptions | `video_mode: oracle` |
| generated descriptions | `video_mode: default` |
| Coding agent | `representation: raw_files` |
| Retrieval agent | `representation: flat_es` |
| + Graph | `representation: graph_es` |
| + Hierarchy | `representation: hierarchy_es` |
| compiled corpus | a run's selected candidate (`candidates/iter_NNN/`) |
| training questions | the `main` sets (`splits.train`) |

## Requirements

- Linux and a SLURM cluster. Everything that uses a GPU runs inside one allocation on one node.
  The shipped `configs/gpus.yaml` asks for 8 GPUs: the agent model on four with tensor parallelism,
  a tool model on one, and the embedder on two.
- Python 3.11, vLLM (tested with 0.23.0) and the Elasticsearch client (tested with 8.19.3).
- An Elasticsearch server that the GPU node can reach (tested with 9.2.3). The Coding agent does
  not use it; every other representation does.
- The [Claude Code](https://claude.com/claude-code) CLI, `claude`, on `PATH`. It is the proposer.
- For GPT agents, an OpenAI API key in `secrets.env` (`OPENAI_API_KEY=...`). This file is
  git-ignored.

## Install

```bash
git clone https://github.com/seongsuha/VCC.git && cd VCC
conda create -n vcc python=3.11
conda activate vcc

# NVIDIA driver 580 or newer (CUDA 13; nvidia-smi shows "CUDA Version: 13.x")
pip install -e ".[test]"

# NVIDIA driver older than 580 (CUDA 12), as in the paper's runs
pip install -e ".[test]" \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --extra-index-url https://wheels.vllm.ai/0.23.0/cu129

pytest
```

- Use a git clone rather than a downloaded archive: a run builds its workspace from a commit.
- `pyproject.toml` pins the versions the paper's runs used: PyTorch 2.11.0 and vLLM 0.23.0. The two
  install lines differ only in which CUDA build of them is fetched. Check that it sees the GPUs
  with `python -c "import torch; print(torch.cuda.is_available())"` on a GPU node.

## Data

The corpus and the question sets are on Hugging Face: <!-- TODO: dataset links -->.

- **Corpus.** Put it under `data/inference_corpus/`, laid out as
  `<video_mode>/<sport>/<seasons>/`. Each corpus has a sibling folder `<seasons>.descriptions/`
  with what each agent is told about it, written by `scripts/write_corpus_descriptions.py` and
  `scripts/write_*_description.py`. `configs/corpora.yaml` lists every corpus by video mode,
  sport and seasons.
- **Questions.** The questions are already in `benchmarks/sets/<set>/questions.json`. Put the
  answers at `benchmarks/answers/<set>.json`.

Each sport has a seen corpus (four seasons for basketball and hockey, three for soccer) and an
unseen corpus with one more season. Per sport there are four question sets:

| Set | Questions | Used for |
|---|---|---|
| `<sport>_main_<seen seasons>_300` | 300 | training (compilation) |
| `<sport>_validation_<seen seasons>_100` | 100 | choosing the compiled version |
| `<sport>_test_<seen seasons>_200` | 200 | seen-corpus test |
| `<sport>_deploy_<unseen seasons>_100` | 100 | unseen-corpus and unseen-sport test |

## Configure

- `services.env`: `VCC_ES_URL`, the Elasticsearch address.
- `configs/gpus.yaml`: the node's GPU layout, the models it serves and the SLURM allocation.
  List hosts nothing should run on, such as a login node, under `cluster.never_use`.
- The SLURM partition is `gpu` in `slurm/node.slurm`, `slurm/evaluate.slurm` and
  `external_solver.allocation.partition` in `configs/gpus.yaml`. Change it to your cluster's.
- `CONDA_PROFILE` and `CONDA_ENV`: the SLURM jobs activate the environment with these.

```bash
export CONDA_PROFILE=~/miniconda3/etc/profile.d/conda.sh CONDA_ENV=vcc
evo doctor
```

## Running

### 1. Hold the GPU node

```bash
scripts/start_node.sh --time 2:00:00      # holds the node, which starts with no service running
scripts/node_mode.sh status               # down | eval | model
```

The run coordinator switches the node between its modes as a run needs them.

### 2. Build the starting representation

A build prepares one corpus for one representation: it reads the corpus files, cuts them into
searchable records, embeds them on the node's GPUs and indexes them into Elasticsearch. The Coding
agent's build only does the first part and needs no Elasticsearch. A build runs as a step inside the
held node:

```bash
scripts/build_on_node.sh raw_files --sport basketball --video-mode oracle \
    --game-set 18-19_to_21-22 --shards 8
```

The last line it prints is the build's reference, `<build_id>/<build_exec_id>`. An experiment
names that reference. Building again makes a new execution and leaves the old one in place.

### 3. Compile a corpus

Copy the template and fill in the build reference:

```bash
mkdir experiments/basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc
cp experiments/templates/compile.yaml \
   experiments/basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc/experiment.yaml
evo doctor --experiment basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc
evo run --experiment basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc
```

The folder's name is the experiment's name, and its runs are named after it. Experiments are named
`<sport>-<setting>-<descriptions>-<model>-<agent>`. The template's comments
list the agent classes, the question sets per sport and the fields for a GPT agent. Setting
`loop.iterations: 0` evaluates an agent as it is, without compilation.

A run lives in `runs/<run id>/` and resumes with `--resume <run id>`. A run takes hours, so start it
detached, for example with `nohup`.

### 4. Choose and test the compiled version

During the run, versions are kept or discarded on the training questions. Once it ends, `evo select`
scores every kept version on the validation set, chooses the most accurate as the compiled corpus
(on a tie, the one with fewer tokens per question, then fewer turns), and scores it on the test set:

```bash
evo select --run <run id>
evo test --run <run id> --candidate iter_000 --name test_start     # the starting agent, for comparison
```

### 5. Port to an unseen corpus or an unseen sport

Build the starting representation on the target corpus (step 2), then copy the port template:

```bash
mkdir experiments/basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc
cp experiments/templates/port.yaml \
   experiments/basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc/deploy.yaml
evo deploy run \
   --spec experiments/basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc/deploy.yaml
evo deploy evaluate --deployment basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc
```

The folder's name is the deployment's name. `deploy evaluate` scores the ported version on the
held-out sets `deploy.yaml` names, each under `runs/deploy/<name>/evaluations/<set>/`.

For an unseen sport, `source_system.run` is a run of the other sport.

### Reading results

```bash
evo results <run id>
evo summary <run id>
```

## Tests

```bash
python -m pytest tests/
```

The tests need neither the data nor the services.

## Citation

```bibtex
@misc{ha2026vcc,
  title  = {Learning to Compile Video Corpora for Agentic Analysis},
  author = {Ha, Seongsu and Li, Baiqi and Bertasius, Gedas},
  year   = {2026}
}
```
