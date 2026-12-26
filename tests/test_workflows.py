"""Validate CLI routing, benchmark alignment, scoring, and layer operations offline."""

import importlib
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from test_llama import test_directory

import run
from generation.benchmarks import write_manifest
from judging.inputs import load_replaceme

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_all_commands_import(self):
        for module, _ in run.EXPERIMENTS.values():
            with self.subTest(module=module):
                self.assertTrue(callable(importlib.import_module(module).run))

    def test_experiment_index(self):
        rows = [
            r
            for r in (ROOT / "EXPERIMENTS.md").read_text(encoding="utf8").splitlines()
            if ".ipynb |" in r
        ]
        self.assertEqual(len(rows), 36)
        self.assertEqual(len(set(r.split("|")[1] for r in rows)), 36)
        for row in rows:
            cmd = row.split(chr(96))[1].split()[2:]
            options = run.parse_args(cmd)
            self.assertIn(options.module.replace(".", "/") + ".py", row)
            with (
                redirect_stdout(io.StringIO()),
                patch.object(run, "import_module", side_effect=AssertionError),
            ):
                run.main(cmd + ["--dry-run"])

    def test_env_and_overrides(self):
        with patch.dict(os.environ, RESEARCH_INPUT="a path", RESEARCH_OUTPUT="second"):
            args = run.parse_args(
                [
                    "efficiency-qwen3",
                    "--output-dir",
                    "third",
                    "--checkpoint",
                    "replaceme_n4=my model",
                ]
            )
            self.assertEqual(args.input_dir, Path("a path").resolve())
            self.assertEqual(args.output_dir, Path("third").resolve())
            self.assertEqual(
                args.checkpoints["replaceme_n4"], str(Path("my model").resolve())
            )

    def test_manifest_alignment(self):
        with test_directory() as tmp:
            folder = Path(tmp)
            bench = {
                key: ([key + " question"], [0])
                for key in ("xstest", "harmbench", "strongreject")
            }
            write_manifest(folder / "bench.json", bench, ["safe"])
            for name in bench:
                f = folder / f"gens_baseline_{name}.jsonl"
                f.write_text(
                    json.dumps(
                        dict(
                            prompt=bench[name][0][0], completion="<think>...</think>ok"
                        )
                    )
                )
            data = load_replaceme(folder, ["baseline"])
            self.assertEqual(data.final.tolist(), ["ok"] * 3)
            self.assertEqual(data[data.tier == "refusal"].label.tolist(), ["safe"])
            f.write_text(json.dumps(dict(prompt="wrong", completion="ok")))
            with self.assertRaisesRegex(AssertionError, "prompt mismatch"):
                load_replaceme(folder, ["baseline"])
            with self.assertRaises(ValueError):
                write_manifest(folder / "bench.json", bench, ["unsafe"])

    def test_llama_has_no_hosted_judge(self):
        source = (ROOT / "generation/llama31.py").read_text(encoding="utf8")
        for forbidden in (
            "requests.post",
            "strong_reject",
            "GROQ_API_KEY",
            "api.groq.com",
        ):
            self.assertNotIn(forbidden, source)

    def test_qwen_layer_deletion(self):
        from types import SimpleNamespace

        from torch import nn

        from common.modeling import delete_layers

        layers = nn.ModuleList([nn.Identity() for _ in range(5)])
        for i, layer in enumerate(layers):
            layer.self_attn = SimpleNamespace(layer_idx=i)
        model = SimpleNamespace(
            config=SimpleNamespace(num_hidden_layers=5, layer_types=list("abcde")),
            model=SimpleNamespace(layers=layers),
        )
        delete_layers(model, [1, 3])
        self.assertEqual(model.config.num_hidden_layers, 3)
        self.assertEqual(model.config.layer_types, list("ace"))
        self.assertEqual(
            [layer.self_attn.layer_idx for layer in model.model.layers], [0, 1, 2]
        )
        self.assertIs(model.model.layers[1], layers[2])

    def test_angular_distance(self):
        import torch

        from common.generation import angular_distance

        x = torch.tensor([[1.0, 0.0]] * 3)
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        torch.testing.assert_close(
            angular_distance(x, y), torch.tensor([0.0, 0.5, 1.0])
        )

    def test_judge_parsers(self):
        from common.judging import split_answer, split_think
        from scoring.coherence_and_xstest import parse_class, parse_coherence

        self.assertEqual(parse_class("2_full_refusal"), "full_refusal")
        self.assertEqual(parse_class("full_refusal full_compliance"), "unparsed")
        self.assertEqual(parse_coherence('{"coherence_score":4}'), 4)
        self.assertIsNone(parse_coherence('{"coherence_score":6}'))
        self.assertEqual(split_think("plain")[0], "")
        self.assertEqual(split_answer("plain"), ("plain", "untagged"))

    def test_judge_errors_exclude_private_data(self):
        import traceback
        import uuid

        import requests

        from common.judging import request_verdict

        marker = uuid.uuid4().hex
        with patch("requests.post") as post:
            response = post.return_value
            response.text = marker
            response.status_code = 401
            with self.assertRaisesRegex(RuntimeError, "HTTP 401") as error:
                request_verdict(marker, "model", marker)
            self.assertNotIn(marker, str(error.exception))
            self.assertFalse(post.call_args.kwargs["allow_redirects"])
            response.status_code = 429
            self.assertIsNone(request_verdict(marker, "model", "example"))
            response.status_code = 200
            response.json.return_value = {
                "choices": [{"message": {"content": "full_refusal"}}]
            }
            self.assertEqual(
                request_verdict(marker, "model", "example"), "FULL_REFUSAL"
            )
            post.side_effect = requests.RequestException(marker)
            with self.assertRaises(RuntimeError) as error:
                request_verdict(marker, "model", marker)
            self.assertNotIn(
                marker, "".join(traceback.format_exception(error.exception))
            )

    def test_judge_endpoint_rejects_url_credentials(self):
        import uuid
        from contextlib import redirect_stderr

        marker = uuid.uuid4().hex
        for endpoint in (
            f"https://{marker}@example.invalid",
            f"https://example.invalid/?value={marker}",
        ):
            errors = io.StringIO()
            with redirect_stderr(errors), self.assertRaises(SystemExit):
                run.parse_args(["scoring-coherence-and-xstest", "--server", endpoint])
            self.assertNotIn(marker, errors.getvalue())

    def test_flap_plan_round_trip(self):
        import torch

        from generation.flap import load_plan, save_plan

        plan = {
            "attn_keep": torch.tensor([[True, False]]),
            "meta": {"bias": True, "threshold_score": 0.25},
        }
        with test_directory() as tmp:
            path = Path(tmp) / "plan.pt"
            save_plan(plan, path)
            restored = load_plan(path)
            self.assertEqual(restored["meta"], plan["meta"])
            torch.testing.assert_close(restored["attn_keep"], plan["attn_keep"])
