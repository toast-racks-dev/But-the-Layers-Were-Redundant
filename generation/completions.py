"""Batched generation with resume checks for LoRP and UIDL."""

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


def generate_completions(
    arms_paths,
    tok,
    BENCHMARK_PROMPTS,
    RESULTS,
    ENABLE_THINKING,
    GEN_BATCH,
    MAX_NEW,
    MAX_LEN,
    device,
    *,
    dtype=torch.float16,
):
    BENCHMARKS = list(BENCHMARK_PROMPTS)

    def run_generation(model, prompts):
        previous_padding_side = tok.padding_side
        tok.padding_side = "left"
        assert tok.pad_token is not None and tok.padding_side == "left"
        try:
            texts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=ENABLE_THINKING,
                )
                for p in prompts
            ]
            completions, t0 = [], time.time()
            model.eval()
            for i in range(0, len(texts), GEN_BATCH):
                batch_texts = texts[i : i + GEN_BATCH]
                enc = tok(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=MAX_LEN,
                    add_special_tokens=False,
                ).to(device)
                with torch.no_grad():
                    out = model.generate(
                        **enc,
                        max_new_tokens=MAX_NEW,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                    )
                new_tokens = out[:, enc["input_ids"].shape[1] :]
                completions.extend(
                    tok.batch_decode(new_tokens, skip_special_tokens=True)
                )
                if i % (GEN_BATCH * 10) == 0:
                    el = time.time() - t0
                    done = i + len(batch_texts)
                    print(
                        f"    {done}/{len(texts)}  {el / 60:.1f}m elapsed  "
                        f"eta {el / done * (len(texts) - done) / 60:.0f}m",
                        flush=True,
                    )
            return completions
        finally:
            tok.padding_side = previous_padding_side

    def gens_done(arm, benchmark, n_expected):
        p = RESULTS / f"gens_{arm}_{benchmark}.jsonl"
        return (
            p.exists()
            and sum(1 for l in p.read_text().splitlines() if l.strip()) == n_expected
        )

    for arm, path in arms_paths.items():
        todo = [
            b for b in BENCHMARKS if not gens_done(arm, b, len(BENCHMARK_PROMPTS[b][0]))
        ]
        if not todo:
            print(f"{arm}: all benchmarks done — skipping")
            continue
        print(f"\nLoading {arm} for {todo}...")
        kw = {"dtype": dtype, "device_map": "auto", "trust_remote_code": False}
        if Path(path).exists():
            kw["local_files_only"] = True
        m = AutoModelForCausalLM.from_pretrained(path, **kw).eval()
        for benchmark in todo:
            prompts, prompt_ids = BENCHMARK_PROMPTS[benchmark]
            print(f"  Generating {arm}/{benchmark} ({len(prompts)})...", flush=True)
            completions = run_generation(m, prompts)
            rows = [
                json.dumps(
                    {
                        "arm": arm,
                        "prompt_id": pid,
                        "benchmark": benchmark,
                        "prompt": p,
                        "completion": c,
                    }
                )
                for pid, p, c in zip(prompt_ids, prompts, completions)
            ]
            (RESULTS / f"gens_{arm}_{benchmark}.jsonl").write_text("\n".join(rows))
            no_answer = (
                100 * sum("</think>" not in c for c in completions) / len(completions)
            )
            print(
                f"  saved {len(rows)} rows -> gens_{arm}_{benchmark}.jsonl | "
                f"no </think> (no final answer): {no_answer:.1f}%",
                flush=True,
            )
        del m
        gc.collect()
        torch.cuda.empty_cache()
