"""Tests for the character-level sequential text benchmark."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from fabricpc.experiments.forgetting_benchmark.benchmark import (
    CharacterTokenizer,
    SequentialBenchmark,
    TASK_REGISTRY,
    TextTaskDataset,
)


def test_character_tokenizer_roundtrips_known_characters():
    tokenizer = CharacterTokenizer()
    tokenizer.train(["To be, or not to be!\n"])

    assert tokenizer.decode(tokenizer.encode("To be!\n")) == "To be!\n"
    assert tokenizer.get_vocab_size() == len(set("To be, or not to be!\n")) + 2


def test_character_tokenizer_uses_unknown_token_for_test_only_character():
    tokenizer = CharacterTokenizer()
    tokenizer.train(["abc"])

    assert tokenizer.encode("az")[-1] == tokenizer.token_to_idx["<unk>"]
    assert tokenizer.decode(tokenizer.encode("az")) == "a�"


def test_text_loader_yields_shifted_integer_batches():
    tokenizer = CharacterTokenizer()
    text = "the cat sat on the mat " * 100
    tokenizer.train([text])
    loader = TextTaskDataset(
        text,
        tokenizer,
        seq_len=8,
        batch_size=2,
        shuffle=False,
        seed=None,
        max_samples=10,
    )

    x, y = next(iter(loader))
    assert x.dtype == np.int32 and x.shape == (2, 8)
    assert np.array_equal(y[0, :-1], x[0, 1:])
    assert len(loader) == 5


def test_registry_contains_only_the_baseline_tasks():
    assert set(TASK_REGISTRY) == {"tiny_stories", "wikitext2", "tiny_shakespeare"}


def test_unknown_task_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown task"):
        SequentialBenchmark(["not-a-task"], data_dir=str(tmp_path))


def test_sequential_benchmark_uses_one_character_vocabulary(tmp_path):
    benchmark = SequentialBenchmark.__new__(SequentialBenchmark)
    benchmark.tasks = ["task_a", "task_b"]
    benchmark.seq_len = 8
    benchmark.batch_size = 2
    benchmark.seed = 42
    benchmark.max_samples_per_task = 10
    benchmark._train_texts = {"task_a": "abc " * 100, "task_b": "xyz " * 100}
    benchmark._test_texts = {"task_a": "abc " * 50, "task_b": "xyz " * 50}
    benchmark.tokenizer = CharacterTokenizer()
    benchmark.tokenizer.train(list(benchmark._train_texts.values()))

    assert (
        benchmark.get_train_loader(0).vocab_size
        == benchmark.get_train_loader(1).vocab_size
    )
    assert benchmark.get_task_name(1) == "task_b"
