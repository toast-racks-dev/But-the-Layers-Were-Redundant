"""Restrict the comparative evaluation to the three ShortGPT variants."""

from . import comparisons


def run(args):
    args.methods = ["shortgpt"]
    comparisons.run(args)
