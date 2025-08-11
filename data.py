import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import kagglehub
from kagglehub import KaggleDatasetAdapter

from config import CHECKPOINT_DIR

UNK_TOKEN = "<unk>"
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]

TOKENIZER_FILE = os.path.join(CHECKPOINT_DIR, "tokenizer.json")
VOCAB_SIZE = 37_000


class TrainDataset(Dataset):
    def __init__(self, source_sentences, target_sentences, tokenizer):
        self.source_sentences = source_sentences
        self.target_sentences = target_sentences
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.source_sentences)

    def __getitem__(self, idx):
        source = self.source_sentences[idx]
        target = self.target_sentences[idx]
        source_indices = self.tokenizer.encode(source).ids
        target_indices = self.tokenizer.encode(target).ids
        return torch.tensor(source_indices), torch.tensor(target_indices)


def build_or_load_tokenizer(sentences):
    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.train_from_iterator(sentences, trainer)

    tokenizer.save(TOKENIZER_FILE)
    print(f"--> Tokenizer saved to {TOKENIZER_FILE}")

    return tokenizer


def collate_fn(batch, tokenizer):
    source_batch, target_batch = [], []
    sos_token_id = tokenizer.token_to_id(SOS_TOKEN)
    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)
    pad_token_id = tokenizer.token_to_id(PAD_TOKEN)

    for source, target in batch:
        source_batch.append(
            torch.cat(
                [
                    torch.tensor([sos_token_id]),
                    source,
                    torch.tensor([eos_token_id]),
                ]
            )
        )
        target_batch.append(
            torch.cat(
                [
                    torch.tensor([sos_token_id]),
                    target,
                    torch.tensor([eos_token_id]),
                ]
            )
        )

    source_padded = pad_sequence(source_batch, padding_value=pad_token_id)
    target_padded = pad_sequence(target_batch, padding_value=pad_token_id)
    return source_padded, target_padded


def load_data(batch_size=32):
    ds = kagglehub.load_dataset(
        KaggleDatasetAdapter.HUGGING_FACE,
        "rajpulapakura/english-to-french-small-dataset",
        "english_french.csv",
    )
    dataset_size = int(len(ds["English"]) * 0.1)
    if dataset_size > 0:
        source_sentences = [row for row in ds["English"][:dataset_size]]
        target_sentences = [row for row in ds["French"][:dataset_size]]
    else:
        source_sentences = [row for row in ds["English"]]
        target_sentences = [row for row in ds["French"]]

    # Train a shared tokenizer on both source and target sentences
    tokenizer = build_or_load_tokenizer(source_sentences + target_sentences)

    dataset = TrainDataset(source_sentences, target_sentences, tokenizer)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer),
    )

    return loader, tokenizer
