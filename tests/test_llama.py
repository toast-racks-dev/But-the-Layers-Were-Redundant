"""Test Llama calibration, pruning, serialization, and cache validation offline."""

import json
import os
import shutil
import types
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch

from generation import llama31

ROOT = Path(__file__).parent


@contextmanager
def test_directory():
    # Create test directories under a known parent so cleanup can verify the path.
    path = ROOT / (".test-" + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield str(path)
    finally:
        if path.resolve().parent != ROOT.resolve():
            raise ValueError("Test cleanup escaped the test directory")
        shutil.rmtree(path)


class LlamaTests(unittest.TestCase):
    def test_cache_resumes_but_invalidates_changed_responses(self):
        with test_directory() as tmp:
            run_id = "model-A"
            compute_calls = []

            def compute(rows):
                compute_calls.append(rows)
                return [{**r, "score": 0.5} for r in rows]

            def run(*args):
                return llama31.cached_chunks(Path(tmp), run_id, *args)

            rows = [{"row_id": "one", "response": "old"}]
            run("judge", rows, compute, ("score",))
            run("judge", rows, compute, ("score",))
            self.assertEqual(len(compute_calls), 1)
            changed = [{"row_id": "one", "response": "new"}]
            run("judge", changed, compute, ("score",))
            self.assertEqual(len(compute_calls), 2)
            run_id = "model-B"
            run("judge", changed, compute, ("score",))
            self.assertEqual(len(compute_calls), 3)
            path = next(
                p
                for p in Path(tmp).glob("*/00000.json")
                if json.loads((p.parent / "manifest.json").read_text())["run"]
                == "model-A"
            )
            data = json.loads(path.read_text())
            data["rows"][0]["score"] = 1.0
            path.write_text(json.dumps(data))
            run_id = "model-A"
            # Select inputs belonging to the corrupted chunk.
            with self.assertRaisesRegex(ValueError, "Damaged chunk"):
                run(
                    "judge",
                    [{"row_id": "one", "response": data["rows"][0]["response"]}],
                    compute,
                    ("score",),
                )

    def test_wrong_or_missing_rows_rejected(self):
        check = llama31.validate_rows
        original = [{"row_id": "a", "response": "new"}]
        for actual in ([], original * 2, [{"row_id": "a", "response": "old"}]):
            with self.assertRaises(ValueError):
                check(actual, original)

    def test_padding_independent_last_position(self):
        masks = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]])
        self.assertEqual(llama31.last_positions(masks).tolist(), [1, 3])

    def test_selective_residual_capture_matches_full_capture(self):
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList(
                    [torch.nn.Linear(3, 3) for _ in range(2)]
                )

            def forward(self, input_ids, attention_mask, use_cache):
                self.assert_no_cache = not use_cache
                x = input_ids
                for block in self.layers:
                    x = block(x)
                return x

        backbone = Backbone().eval()
        model = types.SimpleNamespace(model=backbone)
        enc = {
            "input_ids": torch.randn(2, 4, 3),
            "attention_mask": torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]]),
        }
        capture = llama31.residual_states
        full = capture(model, enc)
        last = capture(model, enc, last_only=True)
        selected = capture(model, enc, boundaries=(1, 2))
        self.assertIsNone(selected[0])
        for index in range(3):
            torch.testing.assert_close(
                last[index], full[index][torch.arange(2), torch.tensor([1, 3])]
            )
            if index:
                torch.testing.assert_close(selected[index], full[index])
        self.assertTrue(backbone.assert_no_cache)
        self.assertTrue(
            all(
                not b._forward_hooks and not b._forward_pre_hooks
                for b in backbone.layers
            )
        )

    def test_oom_split_preserves_rows_and_propagates_other_errors(self):

        split = llama31.split_on_oom
        calls = []

        def compute(rows):
            calls.append(list(rows))
            if len(rows) > 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return [value * 10 for value in rows]

        self.assertEqual(split(list(range(7)), compute), [i * 10 for i in range(7)])
        self.assertEqual(calls[0], list(range(7)))

        def always_oom(rows):
            raise torch.cuda.OutOfMemoryError("single row")

        with self.assertRaises(torch.cuda.OutOfMemoryError):
            split([1], always_oom)

        def invalid(rows):
            raise ValueError("invalid input")

        with self.assertRaisesRegex(ValueError, "invalid input"):
            split([1, 2], invalid)

    def test_batched_fit_ignores_padding_and_handles_partial_batch(self):
        # Five variable-length rows exercise padding and a partial final batch.
        mlp = torch.nn.Identity()
        model = types.SimpleNamespace(
            device=torch.device("cpu"),
            config=types.SimpleNamespace(hidden_size=3),
            model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=mlp)]),
        )
        generator = torch.Generator().manual_seed(4)
        inputs = [
            torch.randn(length, 3, generator=generator) for length in (2, 4, 3, 5, 2)
        ]
        target = torch.tensor([[1.0, 0.2, 0.0], [0.0, 2.0, 0.1], [0.3, 0.0, 0.5]])
        batch_lengths = []

        def tokenize(rows, **kwargs):
            batch_lengths.append(len(rows))
            features = torch.nn.utils.rnn.pad_sequence(
                [inputs[i] for i in rows], batch_first=True
            )
            mask = (
                torch.arange(features.shape[1])[None, :]
                < torch.tensor([len(inputs[i]) for i in rows])[:, None]
            )
            return {"input_ids": features, "attention_mask": mask}

        def states(model, enc, boundaries):
            self.assertEqual(boundaries, (1, 2))
            m = mlp(enc["input_ids"])
            li = torch.zeros_like(m)
            return (None, li, li + m @ target - m)

        with test_directory() as tmp:
            with patch.object(llama31, "residual_states", states):
                T, ntok, _ = llama31.fit_transform(
                    model,
                    tokenize,
                    list(range(5)),
                    {"fit_batch_size": 4},
                    0,
                    1,
                    Path(tmp),
                )
            self.assertEqual(batch_lengths, [4, 1])
            self.assertEqual(ntok, 16)
            torch.testing.assert_close(T.float(), target, atol=1e-6, rtol=1e-5)
            self.assertTrue((Path(tmp) / "T_n1_lstsq.pt").exists())
            self.assertFalse(mlp._forward_hooks)

    @unittest.skipUnless(
        os.environ.get("LLAMA_TINY_MODEL_TEST") == "1", "Optional model runtime check"
    )
    def test_bos_and_raw_states_fusion_and_reload(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

        raw = Tokenizer(
            models.WordLevel(
                {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4},
                unk_token="<unk>",
            )
        )
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        raw.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", 1)]
        )
        tk = PreTrainedTokenizerFast(
            tokenizer_object=raw,
            bos_token="<s>",
            eos_token="</s>",
            unk_token="<unk>",
            pad_token="</s>",
        )
        tk.chat_template = "{{ bos_token }}{% for message in messages %}{{ message['content'] }} {% endfor %}"
        text = llama31.chat_text(tk, [{"role": "user", "content": "hello world"}])
        ids = tk(text, add_special_tokens=False)["input_ids"]
        self.assertEqual(ids.count(1), 1)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=8,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=2,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=2,
            )
        ).eval()
        with torch.no_grad():
            model.model.norm.weight.copy_(torch.linspace(0.5, 2, 16))
        enc = tk([text], return_tensors="pt", add_special_tokens=False)
        states = llama31.residual_states(model, enc)
        with torch.no_grad():
            normalized = model.model(**enc).last_hidden_state
        self.assertEqual(len(states), 5)
        self.assertFalse(torch.allclose(states[-1], normalized))
        torch.testing.assert_close(model.model.norm(states[-1]), normalized)
        self.assertTrue(all(not block._forward_hooks for block in model.model.layers))
        # Removing the final block tests the upper boundary of the pruning span.
        llama31.fuse_and_prune(
            model,
            tk,
            [text, text],
            4,
            1,
            2,
            [3],
            [0.3, 0.2, 0.1],
            torch.eye(16, dtype=torch.float64),
        )
        self.assertEqual(model.config.num_hidden_layers, 3)
        self.assertEqual([b.self_attn.layer_idx for b in model.model.layers], [0, 1, 2])
        with torch.no_grad():
            before = model(**enc).logits
        with test_directory() as tmp:
            model.save_pretrained(tmp)
            restored = LlamaForCausalLM.from_pretrained(tmp).eval()
            with torch.no_grad():
                after = restored(**enc).logits
            torch.testing.assert_close(before, after)


if __name__ == "__main__":
    unittest.main()
