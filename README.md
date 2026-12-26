# Depth pruning and model safety

This repository evaluates how pruning affects utility, response quality, harmful compliance, and refusal behavior in Qwen3-8B and Llama 3.1 8B. It includes generation, scoring, representation analysis, and inference benchmarks.

[Experiment index](EXPERIMENTS.md) · [Command-line interface](run.py) · [Offline tests](tests/)

## Quick start

Run the following commands from the repository root with Python 3.12. Help and dry runs require only the standard library.

```sh
python run.py --help
python run.py generation-uidl --depth 4 --output-dir runs/qwen --dry-run
python run.py judging-lorp --help
```

A dry run prints the selected module, parameters, and paths without loading models or accessing the network. Omit `--dry-run` to execute the workflow. Run Python with assertions enabled so that data and model checks remain active.

| Option | Environment variable | Default | Purpose |
|---|---|---|---|
| `--input-dir` | `RESEARCH_INPUT` | `inputs/` | Source data, generation files, or archived results |
| `--output-dir` | `RESEARCH_OUTPUT` | `runs/` | Checkpoints, generated responses, metrics, and figures |

Command-line options take precedence over environment variables. Relative paths resolve from the launch directory. Use a new output directory when changing the model, prompts, or scoring settings. Some workflows resume from file names or row counts. Keep judge outputs outside the input directory to prevent earlier results from entering the input search.

## Reproduction scope

The release includes source code and tests. Model weights, generation archives, external scores, and paper tables are external inputs or outputs. The ShortGPT comparisons require existing generations because this repository does not include a ShortGPT generator.

The archived analysis describes sampling for UIDL at depths 4 and 9 (temperature 0.6, top-p 0.95, top-k 20). The current [generation routine](generation/completions.py) uses greedy decoding at all depths. Check the archived run metadata before comparing newly generated responses with archived estimates.

## Environments

Create a separate virtual environment for each dependency profile. Install a PyTorch build compatible with the target GPU. For LoRP, UIDL, or FLAP generation, run `python -m pip install -r requirements/qwen.txt`. Each profile includes the shared dependencies.

| Workflow | Requirements file |
|---|---|
| CPU tests and analysis | `requirements.txt` |
| LoRP, UIDL, FLAP generation and all efficiency measurements | `requirements/qwen.txt` |
| Qwen ReplaceMe generation | `requirements/replaceme.txt` |
| Llama dense and ReplaceMe generation | `requirements/llama.txt` |
| Representation and safety layer experiments | `requirements/probes.txt` |
| Hosted judging | `requirements/judging.txt` |
| Official HarmBench scoring | `requirements/harmbench.txt` |
| FLAP HarmBench and StrongREJECT scoring | `requirements/flap-scoring.txt` |
| Coherence and XSTest client | `requirements.txt` |

## Generate and measure

```sh
python run.py generation-replaceme --depth 4 --output-dir runs/qwen
python run.py generation-uidl --depth 4 --output-dir runs/qwen
python run.py generation-lorp --depth 4 --output-dir runs/qwen
python run.py generation-flap --depth 4 --output-dir runs/qwen
python run.py efficiency-qwen3 --output-dir runs/qwen
python run.py efficiency-lorp --input-dir runs/qwen --output-dir runs/qwen
python run.py safety-layers-estimate --family qwen3 --output-dir runs/probes
```

Qwen generation accepts depths 2, 4, and 9. FLAP targets the parameter count of the corresponding depth-pruned model. ReplaceMe also evaluates the dense baseline. Each run writes to a directory such as `replaceme_n4_run/`, where `bench.json` stores one record per line with the prompt order and XSTest labels. UIDL, LoRP, and FLAP write results under their respective variant names.

For Qwen and LoRP efficiency measurements, repeat `--checkpoint ARM=PATH` to point to saved model directories. For example, use `--checkpoint replaceme_n4=runs/qwen/model_work/replaceme_n4`.

Run the two Llama generation jobs in order with the same environment and output root. The second validates the dense protocol and uses its recorded revisions. Preserve the dense bundle and its generated requirements.

```sh
python run.py generation-llama31-dense --output-dir runs/llama
python run.py generation-llama31-n4 --output-dir runs/llama
```
