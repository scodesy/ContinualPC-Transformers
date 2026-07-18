"""Character-level text tasks for the sequential forgetting baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional
from urllib.request import urlopen

import numpy as np


def _limit(text: str, max_chars: Optional[int]) -> str:
    return text if max_chars is None else text[:max_chars]


def download_tiny_stories(
    data_dir: Path, max_chars: Optional[int] = None
) -> tuple[str, str]:
    """Load TinyStories through TFDS, using its train and validation splits."""
    try:
        import tensorflow as tf
        import tensorflow_datasets as tfds

        tf.config.set_visible_devices([], "GPU")
        splits = (
            tfds.load("tiny_stories", split="train", data_dir=str(data_dir / "tfds")),
            tfds.load(
                "tiny_stories", split="validation", data_dir=str(data_dir / "tfds")
            ),
        )
    except Exception as error:  # pragma: no cover - requires a local TFDS install.
        raise RuntimeError(
            "TinyStories requires the optional TFDS dependencies: pip install -e '.[tfds]'"
        ) from error

    def join(dataset) -> str:
        parts: list[str] = []
        size = 0
        for example in dataset:
            text = example["text"].numpy().decode("utf-8")
            parts.append(text)
            size += len(text) + 1
            if max_chars is not None and size >= max_chars:
                break
        return _limit("\n".join(parts), max_chars)

    return join(splits[0]), join(splits[1])


WIKITEXT_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1"
)
TINY_SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _download_text(url: str) -> str:
    try:
        return urlopen(url).read().decode("utf-8")
    except Exception as error:  # pragma: no cover - depends on network access.
        raise RuntimeError(f"Could not download {url}: {error}") from error


def download_wikitext2(
    data_dir: Path, max_chars: Optional[int] = None
) -> tuple[str, str]:
    """Download the WikiText-2 raw train and test files."""
    cache_dir = data_dir / "wikitext2_raw"
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = cache_dir / "train.txt", cache_dir / "test.txt"
    if not train_path.exists():
        train_path.write_text(
            _download_text(f"{WIKITEXT_URL}/wiki.train.raw"), encoding="utf-8"
        )
    if not test_path.exists():
        test_path.write_text(
            _download_text(f"{WIKITEXT_URL}/wiki.test.raw"), encoding="utf-8"
        )
    return _limit(train_path.read_text(encoding="utf-8"), max_chars), _limit(
        test_path.read_text(encoding="utf-8"), max_chars
    )


def download_tiny_shakespeare(
    data_dir: Path, max_chars: Optional[int] = None
) -> tuple[str, str]:
    """Download Tiny Shakespeare and split it deterministically into 90/10."""
    cache_dir = data_dir / "tiny_shakespeare_raw"
    cache_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = cache_dir / "input.txt"
    if not corpus_path.exists():
        corpus_path.write_text(_download_text(TINY_SHAKESPEARE_URL), encoding="utf-8")
    text = corpus_path.read_text(encoding="utf-8")
    split = int(len(text) * 0.9)
    return _limit(text[:split], max_chars), _limit(text[split:], max_chars)


TASK_REGISTRY: dict[str, Callable[[Path, Optional[int]], tuple[str, str]]] = {
    "tiny_stories": download_tiny_stories,
    "wikitext2": download_wikitext2,
    "tiny_shakespeare": download_tiny_shakespeare,
}


class CharacterTokenizer:
    """A shared, fixed vocabulary that maps one Unicode character per token."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self) -> None:
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}

    def train(self, texts: list[str]) -> None:
        chars = sorted(set("".join(texts)))
        self._token_to_idx = {
            self.PAD_TOKEN: 0,
            self.UNK_TOKEN: 1,
            **{char: index + 2 for index, char in enumerate(chars)},
        }
        self._idx_to_token = {
            index: token for token, index in self._token_to_idx.items()
        }

    @property
    def token_to_idx(self) -> dict[str, int]:
        return self._token_to_idx

    def encode(self, text: str) -> list[int]:
        unknown = self._token_to_idx[self.UNK_TOKEN]
        return [self._token_to_idx.get(character, unknown) for character in text]

    def decode(self, ids: list[int]) -> str:
        chars = []
        for token_id in ids:
            token = self._idx_to_token.get(int(token_id), self.UNK_TOKEN)
            if token == self.PAD_TOKEN:
                continue
            chars.append("�" if token == self.UNK_TOKEN else token)
        return "".join(chars)

    def get_vocab_size(self) -> int:
        return len(self._token_to_idx)

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self._token_to_idx, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class TextTaskDataset:
    """Sliding-window next-character batches for one task."""

    def __init__(
        self,
        text: str,
        tokenizer: CharacterTokenizer,
        seq_len: int,
        batch_size: int,
        *,
        shuffle: bool,
        seed: Optional[int],
        max_samples: Optional[int],
    ) -> None:
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.vocab_size = tokenizer.get_vocab_size()
        tokens = tokenizer.encode(text)
        if max_samples is not None:
            tokens = tokens[: max_samples + seq_len]
        self.data = np.asarray(tokens, dtype=np.int32)
        self.num_sequences = max(0, len(self.data) - seq_len)
        self.num_sequences = (
            min(self.num_sequences, max_samples) if max_samples else self.num_sequences
        )
        self._num_batches = self.num_sequences // batch_size
        self._epoch = 0

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self):
        indices = np.arange(self.num_sequences)
        if self.shuffle:
            rng = np.random.default_rng(
                None if self.seed is None else self.seed + self._epoch
            )
            rng.shuffle(indices)
        self._epoch += 1
        for start in range(0, self._num_batches * self.batch_size, self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            x = np.stack(
                [self.data[index : index + self.seq_len] for index in batch_indices]
            )
            y = np.stack(
                [
                    self.data[index + 1 : index + self.seq_len + 1]
                    for index in batch_indices
                ]
            )
            yield x, y


class SequentialBenchmark:
    """Ordered A → B → C text tasks using one shared character vocabulary."""

    def __init__(
        self,
        tasks: list[str],
        *,
        seq_len: int = 128,
        batch_size: int = 16,
        data_dir: str = "data/forgetting_benchmark",
        seed: int = 42,
        max_samples_per_task: Optional[int] = None,
        max_chars_per_task: Optional[int] = None,
    ) -> None:
        unknown = [task for task in tasks if task not in TASK_REGISTRY]
        if unknown:
            raise ValueError(
                f"Unknown task(s): {unknown}. Available: {sorted(TASK_REGISTRY)}"
            )
        self.tasks = tasks
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.seed = seed
        self.max_samples_per_task = max_samples_per_task
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._train_texts: dict[str, str] = {}
        self._test_texts: dict[str, str] = {}
        self._load_tasks(max_chars_per_task)
        self.tokenizer = CharacterTokenizer()
        self.tokenizer.train([self._train_texts[task] for task in tasks])

    def _load_tasks(self, max_chars: Optional[int]) -> None:
        for task in self.tasks:
            suffix = "full" if max_chars is None else f"first_{max_chars}_chars"
            train_path = self.data_dir / f"{task}_{suffix}_train.txt"
            test_path = self.data_dir / f"{task}_{suffix}_test.txt"
            if not train_path.exists() or not test_path.exists():
                train_text, test_text = TASK_REGISTRY[task](self.data_dir, max_chars)
                train_path.write_text(train_text, encoding="utf-8")
                test_path.write_text(test_text, encoding="utf-8")
            self._train_texts[task] = train_path.read_text(encoding="utf-8")
            self._test_texts[task] = test_path.read_text(encoding="utf-8")

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def __len__(self) -> int:
        return len(self.tasks)

    def get_task_name(self, index: int) -> str:
        return self.tasks[index]

    def get_train_loader(self, index: int) -> TextTaskDataset:
        return TextTaskDataset(
            self._train_texts[self.tasks[index]],
            self.tokenizer,
            self.seq_len,
            self.batch_size,
            shuffle=True,
            seed=self.seed + index,
            max_samples=self.max_samples_per_task,
        )

    def get_test_loader(self, index: int) -> TextTaskDataset:
        return TextTaskDataset(
            self._test_texts[self.tasks[index]],
            self.tokenizer,
            self.seq_len,
            self.batch_size,
            shuffle=False,
            seed=None,
            max_samples=self.max_samples_per_task,
        )
