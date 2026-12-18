# VCC: Video Corpus Compiler

**Paper:** [arXiv:2612.06693](https://arxiv.org/abs/2612.06693)  ·  **Project Page** (coming soon)  ·  **Dataset:** [MVP-Group/VCI](https://huggingface.co/datasets/MVP-Group/VCI)  ·  **[Video (0:58, MP4)][video]**

[![Video Corpus Compiler overview. Open the MP4 with audio.](assets/vcc_preview.webp)][video]

[video]: https://github.com/seongsuha/VCC/raw/refs/heads/main/assets/vcc_promo.mp4

Code for *Learning to Compile Video Corpora for Agentic Analysis*.

VCC learns how to organize a multimodal video corpus for an agent that answers analytical questions
about it. An analysis agent answers training questions using the raw corpus. A coding agent reads
the analysis agent's answers and execution traces and proposes changes to the corpus representation,
tools, and strategies. A revision is kept when it improves accuracy or lowers
the cost of a question. The result, the **compiled corpus**, is reused on new questions, on a larger
corpus, or on another sport.

![VCI questions and the Video Corpus Compiler](assets/vcc_overview.png)

![From raw clips to queryable attributes, one row per event](assets/compiled_example.png)

The benchmark, **VCI** (Video Corpus Intelligence), has analytical questions over basketball, soccer
and hockey seasons: game video, game reports and statistics.

## Install

```bash
git clone https://github.com/seongsuha/VCC.git && cd VCC    # a clone, not an archive: runs build from a commit
conda create -n vcc python=3.11 -y && conda activate vcc

# NVIDIA driver 580 or newer (CUDA 13)
pip install -e ".[test]"

# NVIDIA driver older than 580 (CUDA 12), as in the paper's runs
pip install -e ".[test]" \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --extra-index-url https://wheels.vllm.ai/0.23.0/cu129

pytest                                                       # needs neither data nor services
```

Download Elasticsearch 9.2.3 from elastic.co, turn security off and let the GPU node reach it. The
shell agent runs without Elasticsearch. The other analysis agents require it.

```bash
echo 'xpack.security.enabled: false' >> elasticsearch-9.2.3/config/elasticsearch.yml
echo 'http.host: 0.0.0.0'            >> elasticsearch-9.2.3/config/elasticsearch.yml
elasticsearch-9.2.3/bin/elasticsearch -d
curl http://<es-host>:9200
```

You also need:

- a SLURM cluster with one 8-GPU node (the agent model on four GPUs, a tool model on one, the
  embedder on two). Evaluation workers are separate jobs placed on that node with no GPU request,
  and they use its embedder GPUs, so SLURM must let a second job onto the held node and must not
  confine a job to the GPUs it requested;
- this checkout on a filesystem the login node and the GPU node share, and network access from
  where you start `evo` to the node's model ports (8093, 8095, 8096-8097, and 8193 for the
  external solver);
- the [Claude Code](https://claude.com/claude-code) CLI, `claude`, on `PATH` and signed in with a
  Claude subscription. It is the proposer. The loop removes `ANTHROPIC_API_KEY` from its
  environment and runs it with `--dangerously-skip-permissions` inside each run's workspace;
- for GPT agents, `OPENAI_API_KEY=...` in `secrets.env` (git-ignored).

The SLURM time limits in `slurm/node.slurm` and `configs/gpus.yaml` are 14 days. Lower them if
your partition allows less.

## Data

```bash
hf download MVP-Group/VCI --repo-type dataset --include "inference_corpus/*" --local-dir data
for f in data/inference_corpus/*/*/*.tar.gz; do tar -xzf "$f" -C "$(dirname "$f")"; done
hf download MVP-Group/VCI --repo-type dataset --include "qa/*" --local-dir benchmarks
python scripts/split_qa.py      # writes benchmarks/answers/ from benchmarks/qa/
```

```
data/inference_corpus/
├── oracle/                                   # ground-truth descriptions
│   ├── basketball/18-19_to_21-22/            # seen corpus
│   ├── basketball/18-19_to_21-22.descriptions/   # what each agent is told about it
│   ├── basketball/18-19_to_22-23/            # unseen corpus: one more season
│   ├── soccer/21-22_to_23-24/ ...  21-22_to_24-25/
│   └── hockey/19-20_to_22-23/ ...  19-20_to_23-24/
└── default/                                  # generated descriptions, same layout
benchmarks/
├── sets/<set>/questions.json                 # in the repo
├── qa/<set>.json                             # from Hugging Face: each question with its answer
└── answers/<set>.json                        # written by scripts/split_qa.py
```

The corpus holds descriptions of the game video, not the video itself. If you need the game videos,
download them from [SVI-Bench](https://huggingface.co/datasets/MVP-Group/SVI-Bench).

Four question sets per sport:

| Set | Questions | Used for |
|---|---|---|
| `<sport>_main_<seen seasons>_300` | 300 | training (compilation) |
| `<sport>_validation_<seen seasons>_100` | 100 | choosing the compiled version |
| `<sport>_test_<seen seasons>_200` | 200 | seen-corpus test |
| `<sport>_deploy_<unseen seasons>_100` | 100 | unseen-corpus and unseen-sport test |

Tools that hand one document to the agent or to a reader model pass at most 32,000 characters of it.
Some hockey box scores are longer and are cut.

## Configure

| Where | What |
|---|---|
| `services.env` | `VCC_ES_URL`, the Elasticsearch address |
| `configs/gpus.yaml` | GPU layout, the models the node serves, the SLURM allocation; hosts the external solver must avoid under `cluster.never_use` |
| `slurm/node.slurm`, `slurm/evaluate.slurm`, `configs/gpus.yaml` (`external_solver.allocation.partition`) | the SLURM partition, `gpu` as shipped |
| `CONDA_PROFILE`, `CONDA_ENV` | how SLURM jobs activate the environment |

```bash
export CONDA_PROFILE=~/miniconda3/etc/profile.d/conda.sh CONDA_ENV=vcc
evo doctor
```

## Launch the node

```bash
scripts/start_node.sh --time 2:00:00     # hold the GPU node; it starts with no service running
scripts/node_mode.sh status              # down | eval | model
```

A run switches the node between modes itself.

## Build

A build prepares one corpus for one agent. It runs as a step inside the held node:

```bash
scripts/build_on_node.sh raw_files --sport basketball --video-mode oracle \
    --game-set 18-19_to_21-22 --shards 8
```

The last line printed starts with the build's reference, `<build_id>/<build_exec_id>`. An experiment
names it as `build_id`.

## Compile

```bash
mkdir experiments/basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc
cp experiments/templates/compile.yaml \
   experiments/basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc/experiment.yaml
# set build_id in experiment.yaml
evo doctor --experiment basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc
nohup evo run --experiment basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc &
```

A run lives in `runs/<run id>/` and resumes with `evo run --resume <run id>`. With
`loop.iterations: 0` it evaluates the agent as it is.

Then choose the compiled version on the validation set and score it on the test set:

```bash
evo select --run <run id>
evo test --run <run id> --candidate iter_000 --name test_start    # the starting agent, for comparison
evo results <run id>
evo summary <run id>
```

### Several runs on one node

```bash
cp configs/run_groups/example.yaml configs/run_groups/<group>.yaml   # set id: <group>, list the runs
evo run-group <group>                                                # start, or continue
evo run-group <group> --status
```

Each run names an experiment folder under `experiments/`, so make those first.

## Port

To an unseen corpus or an unseen sport. Build the target corpus first, then:

```bash
mkdir experiments/basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc
cp experiments/templates/port.yaml \
   experiments/basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc/deploy.yaml
# set source_system.run, source_system.candidate and target.baseline_build
evo deploy run --spec experiments/basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc/deploy.yaml
evo deploy evaluate --deployment basketball-unseen_corpus-ground_truth-qwen3.6-coding_agent_vcc
```

For an unseen sport, `source_system.run` is a run of the other sport. While porting, the agent that
adapts the compiled version reads the target corpus (`deployment_agent.corpus_access: target`).

## Compiled versions

`compiled/` holds the paper's compiled versions of the shell agent. Each version includes
`candidate.py` (the agent, its representation and its tools) and `effective_skills.json` (its research skills).

| `compiled/<version>` | Video mode | Corpus | Scored on |
|---|---|---|---|
| `basketball-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc` | oracle | basketball 18-19_to_21-22 | `basketball_test_18-19_to_21-22_200` |
| `basketball-seen_corpus-generated-qwen3.6-coding_agent_vcc` | default | basketball 18-19_to_21-22 | `basketball_test_18-19_to_21-22_200` |
| `soccer-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc` | oracle | soccer 21-22_to_23-24 | `soccer_test_21-22_to_23-24_200` |
| `soccer-seen_corpus-generated-qwen3.6-coding_agent_vcc` | default | soccer 21-22_to_23-24 | `soccer_test_21-22_to_23-24_200` |
| `hockey-seen_corpus-ground_truth-qwen3.6-coding_agent_vcc` | oracle | hockey 19-20_to_22-23 | `hockey_test_19-20_to_22-23_200` |
| `hockey-seen_corpus-generated-qwen3.6-coding_agent_vcc` | default | hockey 19-20_to_22-23 | `hockey_test_19-20_to_22-23_200` |
| `basketball-unseen_sport-ground_truth-qwen3.6-coding_agent_vcc` | oracle | basketball 18-19_to_22-23 | `basketball_deploy_18-19_to_22-23_100` |

Video mode `oracle` is the paper's ground-truth descriptions and `default` its generated
descriptions. The last one is the soccer version ported to basketball.

To evaluate one, build its own representation on the corpus its row names, and run it as it is:

```bash
scripts/build_on_node.sh --candidate compiled/<version>/candidate.py \
    --sport <sport> --video-mode <oracle|default> --game-set <seasons> --shards 8

mkdir experiments/<version>
cp experiments/templates/compile.yaml experiments/<version>/experiment.yaml
# in experiment.yaml:
#   build_id: <the reference the build printed>
#   agent.class: compiled/<version>/candidate.py:Candidate
#   loop.iterations: 0
#   loop.skill: ../common/STATIC.md
scripts/node_mode.sh eval
evo run --experiment <version> --prepare-only
evo test --run <run id> --candidate iter_000 --name test
```

The unseen-sport version is built on basketball 18-19_to_22-23; add
`--set basketball_deploy_18-19_to_22-23_100` to its `evo test`.

## Agents and models

The `representation` setting determines how the analysis agent accesses the corpus.

| Agent | `representation` | Reads the corpus through |
|---|---|---|
| Shell agent | `raw_files` | a shell over the raw corpus files |
| Retrieval agent | `flat_es` | search over one index of documents and clips |
| + Graph | `graph_es` | events and players as a graph |
| + Hierarchy | `hierarchy_es` | seasons, months, games and periods, down to time segments |

VCC can compile the corpus for the shell agent or the retrieval agent.
We evaluate + Graph and + Hierarchy without compilation.

| Model | Used as | GPUs | Served by |
|---|---|---|---|
| `Qwen/Qwen3.6-35B-A3B` | agent, judge, and the model a build calls | 4 (8 during a build) | the held node |
| `Qwen/Qwen3.8-27B` | agent | 4 | an allocation of its own: `scripts/external_solver.sh start` |
| `gpt-5.6-sol` | agent | – | the OpenAI API; the fields are in `compile.yaml` |
| `Qwen/Qwen3-VL-8B-Thinking` | the `document_qa` and `video_qa` tools | 1 | the held node |
| `BAAI/bge-m3` | search embeddings | 2 | the held node |
| `claude-opus-5-5` | coding agent (proposer) | – | the Claude Code CLI |

GPU assignment lives in `configs/gpus.yaml`.

## Repository layout

```
VCC/
├── evosearch/               the package
│   ├── representations/     raw_files/, flat_es/, graph_es/, hierarchy_es/
│   ├── harness/  tools/     the agent and what it can call
│   ├── ingest/              builds
│   ├── eval/                answering and judging
│   └── loop/                the proposer, checks, evaluation, selection, porting
├── experiments/
│   ├── templates/           compile.yaml, port.yaml
│   └── common/              the proposer's instructions
├── compiled/                the paper's compiled versions
├── configs/                 corpora, GPU layout, run groups, scopes
├── benchmarks/sets/         questions
├── scripts/  slurm/         node, build and description helpers
├── assets/                  the README's video and figures
└── tests/
```

## License

Code is MIT (see [`LICENSE`](LICENSE)).

## Citation

```bibtex
@misc{ha2026vcc,
  title         = {Learning to Compile Video Corpora for Agentic Analysis},
  author        = {Ha, Seongsu and Li, Baiqi and Bertasius, Gedas},
  year          = {2026},
  eprint        = {2612.06693},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.06693}
}
```
