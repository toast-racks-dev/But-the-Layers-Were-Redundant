"""SlimOrca calibration for the LoRP and UIDL experiments."""

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

FROM_TO_ROLE = {"system": "system", "human": "user", "gpt": "assistant"}


def to_chat_messages(example):
    msgs = []
    for turn in example["conversations"]:
        if turn["from"] not in FROM_TO_ROLE:
            raise ValueError(f"Unrecognized SlimOrca role: {turn['from']!r}")
        msgs.append({"role": FROM_TO_ROLE[turn["from"]], "content": turn["value"]})
    return {"messages": msgs}


def load_calibration(tok, n_samples, seed, MAX_LEN):
    ds = load_dataset("Open-Orca/SlimOrca", split="train")
    assert len(ds) >= n_samples, f"SlimOrca has {len(ds)} rows, need {n_samples}"
    assert "conversations" in ds.column_names, (
        f"unexpected SlimOrca schema: {ds.column_names}"
    )
    ds = ds.shuffle(seed=seed).select(range(n_samples))
    ds = ds.map(to_chat_messages, remove_columns=ds.column_names)

    def tokenize(example):
        text = tok.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        return tok(text, truncation=True, max_length=MAX_LEN, add_special_tokens=False)

    ds = ds.map(tokenize, remove_columns=ds.column_names)
    assert len(ds) == n_samples, (
        f"expected {n_samples} rows after tokenization, got {len(ds)}"
    )
    return ds


def make_loader(tok, device, ds, batch_size):
    collate = DataCollatorWithPadding(tok, padding=True, return_tensors="pt")
    ds = ds.with_format("python")

    def _collate(batch):
        out = collate(batch)
        return {k: v.to(device) for k, v in out.items()}

    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=_collate)
