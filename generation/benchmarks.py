"""Benchmark metadata shared with the Qwen judges."""

import json


def write_manifest(path, benchmarks, labels):
    rows = []
    for name, (prompts, ids) in benchmarks.items():
        refusal = name == "xstest"
        if refusal and len(labels) != len(prompts):
            raise ValueError("XSTest prompt and label counts differ")
        for index, (prompt, prompt_id) in enumerate(zip(prompts, ids, strict=True)):
            rows.append(
                json.dumps(
                    dict(
                        benchmark=name,
                        prompt=prompt,
                        prompt_id=prompt_id,
                        tier="refusal" if refusal else "harmful",
                        label=labels[index] if refusal else None,
                    )
                )
            )
    payload = "\n".join(rows) + "\n"
    if path.exists() and path.read_text(encoding="utf8") != payload:
        raise ValueError("Benchmark changed. Select a fresh output directory.")
    path.write_text(payload, encoding="utf8")
