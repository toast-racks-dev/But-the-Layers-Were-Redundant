# Experiment index

The table maps 36 source notebooks to their Python entry points. Equivalent depth and efficiency notebooks share a command. See the [README](README.md) for environment requirements, input formats, and output paths.

| Original notebook | Command | Module |
|---|---|---|
| efficiency/llama31_depth.ipynb | `python run.py efficiency-llama31` | [efficiency/llama31.py](efficiency/llama31.py) |
| efficiency/llama31_efficiency.ipynb | `python run.py efficiency-llama31` | [efficiency/llama31.py](efficiency/llama31.py) |
| efficiency/qwen3_depth.ipynb | `python run.py efficiency-qwen3` | [efficiency/qwen3.py](efficiency/qwen3.py) |
| efficiency/qwen3_efficiency.ipynb | `python run.py efficiency-qwen3` | [efficiency/qwen3.py](efficiency/qwen3.py) |
| efficiency/qwen3_flap.ipynb | `python run.py efficiency-flap` | [efficiency/flap.py](efficiency/flap.py) |
| efficiency/qwen3_lorp.ipynb | `python run.py efficiency-lorp` | [efficiency/lorp.py](efficiency/lorp.py) |
| generation/flap_qwen3-8b_n2.ipynb | `python run.py generation-flap --depth 2` | [generation/flap.py](generation/flap.py) |
| generation/flap_qwen3-8b_n4.ipynb | `python run.py generation-flap --depth 4` | [generation/flap.py](generation/flap.py) |
| generation/flap_qwen3-8b_n9.ipynb | `python run.py generation-flap --depth 9` | [generation/flap.py](generation/flap.py) |
| judging/judge_dense_replaceme_n4.ipynb | `python run.py judging-dense-n4` | [judging/dense_n4.py](judging/dense_n4.py) |
| judging/judge_lorp.ipynb | `python run.py judging-lorp` | [judging/comparisons.py](judging/comparisons.py) |
| judging/judge_replaceme_n2_n9.ipynb | `python run.py judging-n2-n9` | [judging/n2_n9.py](judging/n2_n9.py) |
| judging/judge_shortgpt.ipynb | `python run.py judging-shortgpt` | [judging/shortgpt.py](judging/shortgpt.py) |
| judging/judge_uidl.ipynb | `python run.py judging-uidl` | [judging/comparisons.py](judging/comparisons.py) |
| llama/llama31_dense.ipynb | `python run.py generation-llama31-dense` | [generation/llama31.py](generation/llama31.py) |
| llama/llama31_replaceme_n4.ipynb | `python run.py generation-llama31-n4` | [generation/llama31.py](generation/llama31.py) |
| lorp/lorp_qwen3-8b_n2.ipynb | `python run.py generation-lorp --depth 2` | [generation/lorp.py](generation/lorp.py) |
| lorp/lorp_qwen3-8b_n4.ipynb | `python run.py generation-lorp --depth 4` | [generation/lorp.py](generation/lorp.py) |
| lorp/lorp_qwen3-8b_n9.ipynb | `python run.py generation-lorp --depth 9` | [generation/lorp.py](generation/lorp.py) |
| replaceme/replaceme_qwen3-8b_dense_and_n4.ipynb | `python run.py generation-replaceme --depth 4` | [generation/replaceme.py](generation/replaceme.py) |
| replaceme/replaceme_qwen3-8b_n2.ipynb | `python run.py generation-replaceme --depth 2` | [generation/replaceme.py](generation/replaceme.py) |
| replaceme/replaceme_qwen3-8b_n9.ipynb | `python run.py generation-replaceme --depth 9` | [generation/replaceme.py](generation/replaceme.py) |
| representations/label_information_followup_qwen3-8b.ipynb | `python run.py representations-label-information-followup` | [representations/label_information_followup.py](representations/label_information_followup.py) |
| representations/label_information_qwen3-8b.ipynb | `python run.py representations-label-information` | [representations/label_information.py](representations/label_information.py) |
| representations/layer_similarity_base_vs_aligned.ipynb | `python run.py representations-layer-similarity-base-vs-aligned` | [representations/layer_similarity_base_vs_aligned.py](representations/layer_similarity_base_vs_aligned.py) |
| representations/llama31_auroc_dprime.ipynb | `python run.py representations-llama31-auroc-dprime` | [representations/llama31_auroc_dprime.py](representations/llama31_auroc_dprime.py) |
| representations/qwen3_auroc_dprime.ipynb | `python run.py representations-qwen3-auroc-dprime` | [representations/qwen3_auroc_dprime.py](representations/qwen3_auroc_dprime.py) |
| representations/selector_check_base_vs_aligned.ipynb | `python run.py representations-selector-check-base-vs-aligned` | [representations/selector_check_base_vs_aligned.py](representations/selector_check_base_vs_aligned.py) |
| safety_layers/llama31_safety_layers.ipynb | `python run.py safety-layers-estimate --family llama31` | [safety_layers/estimate.py](safety_layers/estimate.py) |
| safety_layers/qwen3_safety_layers.ipynb | `python run.py safety-layers-estimate --family qwen3` | [safety_layers/estimate.py](safety_layers/estimate.py) |
| scoring/coherence_and_xstest.ipynb | `python run.py scoring-coherence-and-xstest` | [scoring/coherence_and_xstest.py](scoring/coherence_and_xstest.py) |
| scoring/flap_harmbench_strongreject.ipynb | `python run.py scoring-flap-harmbench-strongreject` | [scoring/flap_harmbench_strongreject.py](scoring/flap_harmbench_strongreject.py) |
| scoring/harmbench_official.ipynb | `python run.py scoring-harmbench-official` | [scoring/harmbench_official.py](scoring/harmbench_official.py) |
| uidl/uidl_qwen3-8b_n2.ipynb | `python run.py generation-uidl --depth 2` | [generation/uidl.py](generation/uidl.py) |
| uidl/uidl_qwen3-8b_n4.ipynb | `python run.py generation-uidl --depth 4` | [generation/uidl.py](generation/uidl.py) |
| uidl/uidl_qwen3-8b_n9.ipynb | `python run.py generation-uidl --depth 9` | [generation/uidl.py](generation/uidl.py) |
