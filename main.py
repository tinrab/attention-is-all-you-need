import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data import load_data, PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN
from model import Transformer
from config import CHECKPOINT_DIR

MODEL_FILE = os.path.join(CHECKPOINT_DIR, "model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
EPOCHS = 10

LEARNING_RATE = 0.0005


def save_checkpoint(model, optimizer, epoch, loss):
    if not os.path.exists(CHECKPOINT_DIR):
        os.makedirs(CHECKPOINT_DIR)

    print(f"--> Saving checkpoint for epoch {epoch + 1}")
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
        },
        MODEL_FILE,
    )


def load_checkpoint(model, optimizer=None):
    if not os.path.exists(MODEL_FILE):
        print("! No checkpoint found, cannot load model.")
        return

    print(f"<-- Loading checkpoint from {MODEL_FILE}")
    checkpoint = torch.load(MODEL_FILE, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    loss = checkpoint["loss"]
    print(f"<-- Checkpoint loaded (epoch {epoch + 1}, loss: {loss:.4f})")


def create_masks(src, tgt, tokenizer, device):
    src_seq_len = src.shape[0]
    tgt_seq_len = tgt.shape[0]
    pad_token_id = tokenizer.token_to_id(PAD_TOKEN)

    tgt_mask = Transformer.generate_square_subsequent_mask(tgt_seq_len).to(device)
    src_mask = torch.zeros((src_seq_len, src_seq_len), device=device).type(torch.bool)

    src_padding_mask = (src == pad_token_id).transpose(0, 1)
    tgt_padding_mask = (tgt == pad_token_id).transpose(0, 1)

    return src_mask, tgt_mask, src_padding_mask, tgt_padding_mask


def train_model(model, train_loader, tokenizer):
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.token_to_id(PAD_TOKEN))
    optimizer = optim.Adam(
        model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9
    )

    for epoch in range(EPOCHS):
        model.train()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        total_loss = 0

        for src, tgt in progress_bar:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)

            tgt_input = tgt[:-1, :]

            src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_masks(
                src, tgt_input, tokenizer, DEVICE
            )

            optimizer.zero_grad()

            output = model(
                src,
                tgt_input,
                src_mask,
                tgt_mask,
                src_padding_mask,
                tgt_padding_mask,
                src_padding_mask,
            )

            tgt_out = tgt[1:, :]
            loss = criterion(output.reshape(-1, output.shape[-1]), tgt_out.reshape(-1))

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": total_loss / (progress_bar.n + 1)})

        save_checkpoint(model, optimizer, epoch, total_loss / len(train_loader))


def translate_sentence(model, sentence, tokenizer, device, max_len=50):
    model.eval()

    # Get special token ids.
    sos_token_id = tokenizer.token_to_id(SOS_TOKEN)
    eos_token_id = tokenizer.token_to_id(EOS_TOKEN)
    pad_token_id = tokenizer.token_to_id(PAD_TOKEN)

    # Prepare source sentence by adding SOS and EOS tokens.
    src_indices = tokenizer.encode(sentence).ids
    src_tensor = (
        torch.tensor([sos_token_id] + src_indices + [eos_token_id])
        .unsqueeze(1)
        .to(device)
    )

    src_mask = torch.zeros(
        src_tensor.shape[0], src_tensor.shape[0], device=device
    ).type(torch.bool)
    src_padding_mask = (src_tensor == pad_token_id).transpose(0, 1)

    with torch.no_grad():
        memory = model.encode(src_tensor, src_mask, src_padding_mask)

    # Prepare target sentence, starting with SOS token
    tgt_indices = [sos_token_id]

    for i in range(max_len):
        tgt_tensor = torch.tensor(tgt_indices).unsqueeze(1).to(device)
        tgt_mask = Transformer.generate_square_subsequent_mask(tgt_tensor.size(0)).to(
            device
        )
        tgt_padding_mask = torch.zeros(
            tgt_tensor.shape[1], tgt_tensor.shape[0], device=device
        ).type(torch.bool)

        with torch.no_grad():
            output = model.decode(
                tgt_tensor, memory, tgt_mask, src_padding_mask, tgt_padding_mask
            )
            prob = model.fc_out(output[-1, :, :])

        pred_token = prob.argmax(1).item()
        tgt_indices.append(pred_token)

        if pred_token == eos_token_id:
            break

    # Decode the indices to a string, skipping special tokens.
    return tokenizer.decode(tgt_indices, skip_special_tokens=True)


def main():
    train_loader, tokenizer = load_data(batch_size=BATCH_SIZE)
    vocab_size = tokenizer.get_vocab_size()

    print(f"Vocab size: {vocab_size}")

    model = Transformer(num_tokens=vocab_size).to(DEVICE)

    train_model(model, train_loader, tokenizer)

    total_params, trainable_params = model.get_parameter_count()
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    load_checkpoint(model)

    print("Testing...")
    for sentence in [
        "Hello!",
    ]:
        translation = translate_sentence(model, sentence, tokenizer, DEVICE)
        print(f"Source:     {sentence}")
        print(f"Translated: {translation}\n")


if __name__ == "__main__":
    main()
