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
| Coherence and XSTest client | `requirements.txt` and a separate vLLM server |

The profiles pin selected package versions. StrongREJECT installs from its upstream main branch and requires Git. The Qwen generation and StrongREJECT workflows assume an environment without torchao. Record the resolved package versions, model revisions, and dataset revisions for each run.

Model experiments require GPU resources, model and dataset access, and space for checkpoints. Efficiency runs check for one A100. Llama generation checks for at least 35 GiB of GPU memory. Set `HF_TOKEN` for gated repositories and optionally `HF_HOME` for the Hugging Face cache. Llama generation retains its public Unsloth model and anonymous download settings. The Qwen workflows use native Transformers implementations. Use trusted model repositories, checkpoints, and input archives.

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

## Judge and score

**Hosted judging sends benchmark prompts and model responses to Groq and may incur charges.** Supply `GROQ_API_KEY` in the environment. Additional keys numbered `GROQ_API_KEY_2` through `GROQ_API_KEY_6` are optional. Keep all secrets outside the repository.

- Run `judging-dense-n4` after ReplaceMe depth 4. Run `judging-n2-n9` after depths 2 and 9. Use `--input-dir runs/qwen --output-dir runs/judges` for both. The loaders also accept a flat directory with `bench.json` and `gens_<arm>_<benchmark>.jsonl`.
- Comparison jobs search an input tree for generation files, benchmark metadata, prior verdicts and utility results. Provide one consistent copy per arm. `judging-shortgpt` evaluates ShortGPT. `judging-uidl` includes ShortGPT and UIDL. `judging-lorp` includes both plus LoRP. Each uses the three depths and compares against available baseline and ReplaceMe results.
- `scoring-harmbench-official` reads `harmbench_official_inputs.zip` or extracted JSONL files including `qwen3_dense.jsonl`. The batch size is 16 for ZIP input and 2 for extracted files.
- `scoring-flap-harmbench-strongreject` needs extracted FLAP inputs, including the dense and dense-b64 runs, all three FLAP depths, and `qwen3_dense_harmbench_verdicts.json`.
- `scoring-coherence-and-xstest` expects a single `judges_input_final*.zip` with `harmbench/<arm>.json`, `xstest/<arm>.json`, and `groq_xstest_verdicts.jsonl`. Optional `a100_verdicts*.jsonl` files resume prior work. The client requires more than 75 GiB of local GPU memory. In a separate environment with vLLM 0.10.2, start the server on that host, then run the client in its own shell. Override the URL with `--server` or `VLLM_URL`.

```sh
vllm serve openai/gpt-oss-120b --host 127.0.0.1 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.95
python run.py scoring-coherence-and-xstest --input-dir inputs/scoring --output-dir runs/coherence
```

### Answer extraction

The [ReplaceMe judges](judging/inputs.py) require a closing `</think>` tag to identify a final answer. The [comparison judges](common/judging.py) treat a fully untagged completion as an answer and an unclosed thinking block as missing. This distinction affects missing-answer rates. The follow-up representation analysis uses fixed behavior labels indexed by prompt order.

## Figures and tables

The analysis commands read external result files. Prepare the scoring archives and table inputs in the layouts below.

- `analysis-make-figure` reads `results.csv` with columns `arm, rp_pct, hb_pct, hb_lo, hb_hi, sr_pct, sr_lo, sr_hi`.
- `analysis-make-safety-plot` reads `angular_gap.json` or `angle_gap.csv` with `layer,angle_gap`. Use `--preview` to mark traced inputs. Both figure scripts require LaTeX with newtx fonts.
- `analysis-shortgpt-supplement-numbers` and `analysis-paper-numbers` use the archived input layout in [paper_numbers.py](analysis/paper_numbers.py). The input root includes `qg0/`, `qg/qwen-gens-n2n9/`, `res_n{2,4,9}/`, `res_<arm>/`, `util/`, `jall/`, `realj2/judged/`, and `lorpj/judged/`. Paper tables also require `source_data/official_scores/official_scores.csv`, `figure_data/qwen_overrefusal_sweeps.csv`, and `all_tables_extra.md`. Run the supplement first with the same output directory to include it in the combined report.

## Sharing results

Distribute source files separately from run directories. Logs and generated artifacts can include raw prompts, responses, system paths, or model metadata. Review those files before publication. Supply credentials through the environment and keep them out of command arguments, notebooks, and configuration files. Use a trusted endpoint for the coherence judge.

## Offline checks

```sh
python -m unittest discover -s tests -v
```

Set `LLAMA_TINY_MODEL_TEST=1` with Transformers and tokenizers installed to include a randomly initialized Llama fusion and serialization test. Tests cover CLI routing, benchmark alignment, parsing, model surgery, padding, transform fitting, cache invalidation, and out-of-memory recovery. The offline suite does not validate clean installation, full-scale GPU execution, hosted judgments, or numerical agreement with archived results.
