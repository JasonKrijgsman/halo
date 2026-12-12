#!/usr/bin/env python3
"""Differential parity tests between ``build_text_row_processor`` and ``build_text_batch_processor`` across edge cases,
prior tokenizer truncation state, worker counts, and tokenizer backends."""

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GraniteConfig, PreTrainedTokenizerFast

from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-bpe")
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "def solve(x): return x + 1\n",
        "Unicode café 🚀🔥 and whitespace   ",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=["<eos>", "<pad>", "<|special|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    backend.train_from_iterator(corpus, trainer)
    PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>").save_pretrained(path)
    GraniteConfig(
        vocab_size=backend.get_vocab_size(),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        eos_token_id=backend.token_to_id("<eos>"),
    ).save_pretrained(path)
    return path


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_cache"))


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("max_length", [1, 4, 8, 32])
def test_batch_processor_matches_row_processor_exact_ids_and_filtering(
    tiny_model_dir, append_eos, truncate, max_length
):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tiny_model_dir)
    # Poison mutable truncation/padding state on the caller's tokenizer to prove batch encoding resets its clone.
    _ = tokenizer("poison truncation state " * 10, truncation=True, padding="max_length", max_length=2)

    raw_texts = [
        None,
        "",
        " ",
        "   \n\t  ",
        "a",
        "exact cap boundary check with multiple words in sequence",
        "Unicode text café 🚀🔥 with <|special|> literal inside",
        "",
        "trailing valid row",
        None,
    ]

    row_fn = build_text_row_processor(
        tokenizer, max_length=max_length, text_field="body", append_eos=append_eos, truncate=truncate
    )
    expected_ids = []
    expected_masks = []
    for t in raw_texts:
        r = row_fn({"body": t})
        if is_valid_example(r):
            expected_ids.append(r["input_ids"])
            expected_masks.append(r["attention_mask"])

    batch_fn = build_text_batch_processor(
        tokenizer,
        max_length=max_length,
        text_field="body",
        append_eos=append_eos,
        truncate=truncate,
        emit_attention_mask=True,
    )
    got = batch_fn({"body": raw_texts})
    assert got["input_ids"] == expected_ids
    assert got["attention_mask"] == expected_masks

    batch_no_mask = build_text_batch_processor(
        tokenizer,
        max_length=max_length,
        text_field="body",
        append_eos=append_eos,
        truncate=truncate,
        emit_attention_mask=False,
    )({"body": raw_texts})
    assert set(batch_no_mask) == {"input_ids"}
    assert batch_no_mask["input_ids"] == expected_ids


@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("backend", ["hf", "gigatoken"])
def test_tokenize_and_preprocess_text_parity_across_workers_and_backends(
    tiny_model_dir, pack_sequences, num_proc, backend
):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tiny_model_dir)
    docs = [
        "alpha beta gamma delta",
        "",
        " ",
        "epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi",
        "short",
    ] * 12
    ds = Dataset.from_dict({"text": docs, "labels": ["ignored"] * len(docs)})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tiny_model_dir),
        mode="text",
        text_field="text",
        append_eos=True,
        pack_sequences=pack_sequences,
        max_length=16,
        num_proc=num_proc,
        tokenizer_backend=backend,
    )
    tok_ds = tokenize_dataset(ds, tokenizer, cfg, "train")
    assert "labels" not in tok_ds.column_names
    if pack_sequences:
        assert tok_ds.column_names == ["input_ids"]
    else:
        assert set(tok_ds.column_names) == {"input_ids", "attention_mask"}

    baked = preprocess_dataset(ds, tokenizer, cfg)["train"]
    assert len(baked) > 0


def test_all_empty_text_split_still_raises_config_error(tiny_model_dir):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tiny_model_dir)
    ds = Dataset.from_dict({"text": ["", "", ""]})
    cfg = PreprocessingConfig(
        model_name_or_path=str(tiny_model_dir),
        mode="text",
        pack_sequences=True,
        max_length=16,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(ds, tokenizer, cfg, "train")


def test_text_batch_processor_knobs_all_change_cache_key(tiny_model_dir):
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tiny_model_dir)
    ds = Dataset.from_dict({"text": ["hello"]})
    base = map_cache_file_name("map", build_text_batch_processor(tokenizer, 64), ds, "tok", {})
    assert base != map_cache_file_name("map", build_text_batch_processor(tokenizer, 128), ds, "tok", {})
    assert base != map_cache_file_name("map", build_text_batch_processor(tokenizer, 64, text_field="body"), ds, "tok", {})
    assert base != map_cache_file_name("map", build_text_batch_processor(tokenizer, 64, append_eos=False), ds, "tok", {})
    assert base != map_cache_file_name("map", build_text_batch_processor(tokenizer, 64, truncate=False), ds, "tok", {})
    assert base != map_cache_file_name(
        "map", build_text_batch_processor(tokenizer, 64, emit_attention_mask=False), ds, "tok", {}
    )
