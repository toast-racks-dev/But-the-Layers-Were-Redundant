"""Run one experiment in a dedicated working directory."""

import argparse
import os
from contextlib import chdir
from importlib import import_module
from pathlib import Path

EXPERIMENTS = {
    "analysis-make-figure": ("analysis.make_figure", {}),
    "analysis-make-safety-plot": ("analysis.make_safety_plot", {}),
    "analysis-paper-numbers": ("analysis.paper_numbers", {}),
    "analysis-shortgpt-supplement-numbers": (
        "analysis.shortgpt_supplement_numbers",
        {},
    ),
    "efficiency-flap": ("efficiency.flap", {}),
    "efficiency-llama31": ("efficiency.llama31", {}),
    "efficiency-lorp": ("efficiency.lorp", {}),
    "efficiency-qwen3": ("efficiency.qwen3", {}),
    "generation-flap": ("generation.flap", {}),
    "generation-llama31-dense": ("generation.llama31", {"arm": "dense"}),
    "generation-llama31-n4": ("generation.llama31", {"arm": "replaceme-lstsq-n4"}),
    "generation-lorp": ("generation.lorp", {}),
    "generation-replaceme": ("generation.replaceme", {}),
    "generation-uidl": ("generation.uidl", {}),
    "judging-dense-n4": ("judging.dense_n4", {}),
    "judging-lorp": ("judging.comparisons", {"methods": ["shortgpt", "uidl", "lorp"]}),
    "judging-n2-n9": ("judging.n2_n9", {}),
    "judging-shortgpt": ("judging.shortgpt", {}),
    "judging-uidl": ("judging.comparisons", {"methods": ["shortgpt", "uidl"]}),
    "representations-label-information": ("representations.label_information", {}),
    "representations-label-information-followup": (
        "representations.label_information_followup",
        {},
    ),
    "representations-layer-similarity-base-vs-aligned": (
        "representations.layer_similarity_base_vs_aligned",
        {},
    ),
    "representations-llama31-auroc-dprime": (
        "representations.llama31_auroc_dprime",
        {},
    ),
    "representations-qwen3-auroc-dprime": ("representations.qwen3_auroc_dprime", {}),
    "representations-selector-check-base-vs-aligned": (
        "representations.selector_check_base_vs_aligned",
        {},
    ),
    "safety-layers-estimate": ("safety_layers.estimate", {}),
    "scoring-coherence-and-xstest": ("scoring.coherence_and_xstest", {}),
    "scoring-flap-harmbench-strongreject": ("scoring.flap_harmbench_strongreject", {}),
    "scoring-harmbench-official": ("scoring.harmbench_official", {}),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="name", required=True, metavar="EXPERIMENT")
    for name, (module, defaults) in EXPERIMENTS.items():
        cmd = commands.add_parser(name, help=module)
        cmd.set_defaults(module=module, **defaults)
        cmd.add_argument(
            "--input-dir", type=Path, default=os.getenv("RESEARCH_INPUT", "inputs")
        )
        cmd.add_argument(
            "--output-dir", type=Path, default=os.getenv("RESEARCH_OUTPUT", "runs")
        )
        cmd.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the plan without imports, writes, or network access",
        )
        if module in {
            "generation.flap",
            "generation.lorp",
            "generation.uidl",
            "generation.replaceme",
        }:
            cmd.add_argument("--depth", required=True, choices=(2, 4, 9), type=int)
        if module == "safety_layers.estimate":
            cmd.add_argument("--family", required=True, choices=("llama31", "qwen3"))
        if module in {"efficiency.qwen3", "efficiency.lorp"}:
            cmd.add_argument(
                "--checkpoint", action="append", default=[], metavar="ARM=PATH"
            )
        if module == "analysis.make_safety_plot":
            cmd.add_argument(
                "--preview",
                action="store_true",
                help="Mark the plot as a traced preview",
            )
        if module == "scoring.coherence_and_xstest":
            cmd.add_argument(
                "--server", default=os.getenv("VLLM_URL", "http://localhost:8000")
            )
    args = parser.parse_args(argv)
    args.input_dir = args.input_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.checkpoints = {}
    for item in getattr(args, "checkpoint", []):
        arm, sep, path = item.partition("=")
        if not sep or not arm or not path:
            parser.error("Use --checkpoint ARM=PATH")
        args.checkpoints[arm] = str(Path(path).expanduser().resolve())
    if hasattr(args, "server"):
        from urllib.parse import urlsplit

        endpoint = urlsplit(args.server)
        if (
            endpoint.scheme not in {"http", "https"}
            or not endpoint.hostname
            or endpoint.username is not None
            or endpoint.query
            or endpoint.fragment
        ):
            parser.error(
                "Use an HTTP(S) server URL without credentials, query parameters, or fragments."
            )
        args.server = args.server.rstrip("/")
    return args


def main(argv=None):
    args = parse_args(argv)
    print(f"{args.name}  {args.module}")
    print(f"Inputs   {args.input_dir}\nOutputs  {args.output_dir}")
    for key in ("depth", "family", "arm", "methods", "checkpoints"):
        if getattr(args, key, None):
            print(key, getattr(args, key))
    if args.dry_run:
        return
    if not __debug__:
        raise SystemExit("Run without -O to retain experiment checks.")
    if (
        args.module.startswith(("judging.", "scoring.", "analysis."))
        and not args.input_dir.is_dir()
    ):
        raise SystemExit(f"Missing input directory {args.input_dir}")
    if args.module.startswith("judging."):
        names = ["GROQ_API_KEY"] + [f"GROQ_API_KEY_{i}" for i in range(2, 7)]
        args.keys = [os.environ[n] for n in names if os.getenv(n)]
        if not args.keys:
            raise SystemExit("Set GROQ_API_KEY to use the hosted judge.")
        if args.output_dir.is_relative_to(args.input_dir):
            raise SystemExit(
                "Keep judge outputs outside the input tree to avoid reading old runs."
            )
    os.environ.setdefault("MPLBACKEND", "Agg")
    if args.module.startswith(("generation.", "representations.")):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    workflow = import_module(args.module)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    workdir = (
        args.input_dir
        if args.module
        in {"analysis.paper_numbers", "analysis.shortgpt_supplement_numbers"}
        else args.output_dir
    )
    with chdir(workdir):
        workflow.run(args)


if __name__ == "__main__":
    main()
