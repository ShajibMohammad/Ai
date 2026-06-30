!pip install pandas python-docx PyPDF2 tiktoken

import os
import json
import time
import random
from math import exp

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import pandas as pd
import docx
from PyPDF2 import PdfReader
import tiktoken


PAD_ID = 50256  # GPT-2 end-of-text token id


def load_all_formats(folder_path):
    all_texts = []
    supported_ext = [".txt", ".pdf", ".docx", ".csv", ".json"]

    for root, _, files in os.walk(folder_path):
        for file in files:
            file_path = os.path.join(root, file)
            ext = os.path.splitext(file)[1].lower()
            if ext not in supported_ext:
                continue

            file_content = ""
            try:
                if ext == ".txt":
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        file_content = f.read()

                elif ext == ".pdf":
                    reader = PdfReader(file_path)
                    for page in reader.pages:
                        text = page.extract_text()
                        if text:
                            file_content += text + "\n"

                elif ext == ".docx":
                    doc = docx.Document(file_path)
                    for para in doc.paragraphs:
                        file_content += para.text + "\n"

                elif ext == ".csv":
                    df = pd.read_csv(file_path)
                    file_content = df.to_string(index=False)

                elif ext == ".json":
                    with open(file_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        file_content = json.dumps(data, indent=2)

                if file_content.strip():
                    all_texts.append(file_content)

            except Exception as e:
                print(f"⚠️ Error reading {file_path}: {e}")

    print(f" Loaded {len(all_texts)} text files from '{folder_path}'")
    return "\n\n---NEW DOCUMENT---\n\n".join(all_texts)



class GPTDatasetV1(Dataset):
    # MODIFIED: Accepts tokens directly instead of raw text
    def __init__(self, tokens, tokenizer, max_length, stride):
        self.tokenizer = tokenizer
        self.tokens = tokens  # Use pre-encoded tokens
        self.max_length = max_length
        self.stride = max(1, stride)
        self.pad_id = PAD_ID

    def __len__(self):
        n = len(self.tokens)
        if n < 2:  # Need at least one input and one target
            return 0

        # MODIFIED: Simpler calculation that doesn't drop as much data
        # Calculates the number of valid starting positions
        return (n - 2) // self.stride + 1

    def __getitem__(self, idx):
        start = idx * self.stride
        end = start + self.max_length + 1
        chunk = self.tokens[start:end]

        if len(chunk) < self.max_length + 1:
            chunk += [self.pad_id] * (self.max_length + 1 - len(chunk))

        input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
        target_ids = torch.tensor(chunk[1:], dtype=torch.long)
        return input_ids, target_ids


# MODIFIED: Accepts tokens directly
def create_dataloader_v1(tokens, tokenizer, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=False):
    dataset = GPTDatasetV1(tokens, tokenizer, max_length, stride)
    if len(dataset) == 0:
        raise ValueError("Dataset has zero samples — check input text.")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
    return dataloader



class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) *
                                         (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )
    def forward(self, x):
        return self.layers(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_q = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_k = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_v = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x):
        b, n, _ = x.shape
        q = self.W_q(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = self.mask[:n, :n].unsqueeze(0).unsqueeze(0)
        attn = attn.masked_fill(mask, float('-inf'))

        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(b, n, self.d_out)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(cfg["emb_dim"], cfg["emb_dim"], cfg["context_length"],
                                      cfg["drop_rate"], cfg["n_heads"], cfg["qkv_bias"])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        x = x + self.drop(self.att(self.norm1(x)))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop = nn.Dropout(cfg["drop_rate"])
        self.blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.norm = LayerNorm(cfg["emb_dim"])
        self.head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, idx):
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device)).unsqueeze(0)
        x = self.drop(tok + pos)
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x)



def text_to_token_ids(text, tokenizer, device):
    return torch.tensor(tokenizer.encode(text), dtype=torch.long).unsqueeze(0).to(device)


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def generate(model, idx, max_new_tokens, context_size, temperature=0.8, top_k=50, eos_id=None):
    device = next(model.parameters()).device
    idx = idx.to(device)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)[:, -1, :]

        top_k = min(top_k, logits.size(-1))
        if top_k and top_k < logits.size(-1):
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_val, float('-inf'), logits)

        if temperature > 0:
            logits /= temperature
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)

        idx = torch.cat((idx, next_id), dim=1)
        if eos_id is not None and (next_id == eos_id).all():
            break
    return idx



def calc_loss_batch(inp, tgt, model, device):
    inp, tgt = inp.to(device), tgt.to(device)
    logits = model(inp)
    loss = nn.CrossEntropyLoss(ignore_index=PAD_ID)(logits.view(-1, logits.size(-1)), tgt.view(-1))
    return loss


def calc_loss_loader(loader, model, device, num_batches):
    total = 0.0
    if len(loader) == 0:
        return float("nan")
    num_batches = min(num_batches, len(loader))
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i >= num_batches:
                break
            total += calc_loss_batch(x, y, model, device).item()
    return total / max(1, num_batches)


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    train_loss = calc_loss_loader(train_loader, model, device, eval_iter)
    val_loss = calc_loss_loader(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss


def save_checkpoint(model, optimizer, epoch, loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)


def train_model_simple(model, train_loader, val_loader, optimizer, device,
                       num_epochs, eval_freq, eval_iter, start_context, tokenizer,
                       checkpoint_every=1, checkpoint_prefix='checkpoint_epoch_',
                       starting_epoch=0, grad_clip=1.0):

    train_losses, val_losses = [], []
    encoded_start = text_to_token_ids(start_context, tokenizer, device)
    context_size = model.pos_emb.weight.shape[0]
    global_step = 0

    print(f"Starting training from epoch {starting_epoch+1}...")
    for epoch in range(starting_epoch, num_epochs):
        model.train()
        for i, (x, y) in enumerate(train_loader):
            optimizer.zero_grad()
            loss = calc_loss_batch(x, y, model, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            global_step += 1

            if global_step % eval_freq == 0:
                tr, va = evaluate_model(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(tr)
                val_losses.append(va)
                print(f"Epoch {epoch+1}/{num_epochs} | Step {global_step} | Train {tr:.4f} | Val {va:.4f}")

                model.eval()
                with torch.no_grad():
                    out = generate(model, encoded_start, 80, context_size, temperature=0.8, top_k=50)
                    print("---- SAMPLE ----")
                    print(token_ids_to_text(out, tokenizer))
                    print("----------------")
                model.train()

        if (epoch + 1) % checkpoint_every == 0:
            path = f"{checkpoint_prefix}{epoch+1}.pt"
            save_checkpoint(model, optimizer, epoch, loss.item(), path)
            print(f"💾 Saved {path}")

    print(" Training complete.")
    return {"train_loss": train_losses, "val_loss": val_losses}


def start_interactive_chat(model, tokenizer, device, context_size):
    print("\n================================================================")
    print("🤖 Mini-GPT Chatbot Initialized.")
    print("Type your question and press Enter. Type 'exit' or 'quit' to end.")
    print("================================================================\n")

    model.eval()

    while True:
        try:
            user_input = input("You: ")
            if user_input.lower() in ["exit", "quit"]:
                print("\n🤖 Goodbye!")
                break

            prompt = f"Question: {user_input}\nAnswer: "
            encoded_prompt = text_to_token_ids(prompt, tokenizer, device)

            with torch.no_grad():
                out_ids = generate(
                    model=model,
                    idx=encoded_prompt,
                    max_new_tokens=150,
                    context_size=context_size,
                    temperature=0.7,
                    top_k=40
                )

            # decode only the new part
            generated_ids = out_ids[0, encoded_prompt.shape[1]:].tolist()
            generated_answer = tokenizer.decode(generated_ids).strip()

            # MODIFIED: Removed .split('\n')[0] to allow multi-line answers
            print(f"Bot: {generated_answer}")
            print("----------------")

        except KeyboardInterrupt:
            print("\n🤖 Interrupted. Type 'exit' to quit.")
            break
        except Exception as e:
            print(f"⚠️ Error: {e}")



if __name__ == "__main__":

    DATA_FOLDER_PATH = "your_data_folder"  # 👈 Change to your folder
    CHECKPOINT_TO_LOAD = None  # or e.g. "checkpoint_epoch_5.pt"

    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 256,
        "emb_dim": 768,
        "n_layers": 12,
        "n_heads": 12,
        "drop_rate": 0.1,
        "qkv_bias": False
    }

    NUM_EPOCHS = 5
    BATCH_SIZE = 8
    LEARNING_RATE = 3e-4
    EVAL_FREQ = 100
    EVAL_ITER = 20
    START_CONTEXT = "Hello, I am"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading data...")
    all_text = load_all_formats(DATA_FOLDER_PATH)
    if not all_text:
        print(f"No text found in {DATA_FOLDER_PATH}. Exiting.")
        exit()

    tokenizer = tiktoken.get_encoding("gpt2")

    print("Tokenizing and splitting data...")
    all_tokens = tokenizer.encode(all_text)
    split_idx = int(len(all_tokens) * 0.9)
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]
    print(f"Total tokens: {len(all_tokens)} | Train: {len(train_tokens)} | Val: {len(val_tokens)}")

    print("Creating dataloaders...")
    # MODIFIED: Pass token lists directly
    train_loader = create_dataloader_v1(
        train_tokens, tokenizer,
        batch_size=BATCH_SIZE,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"]
    )
    val_loader = create_dataloader_v1(
        val_tokens, tokenizer,
        batch_size=BATCH_SIZE,
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        shuffle=False
    )
    print("✅ Dataloaders created.")

    model = GPTModel(GPT_CONFIG_124M).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    starting_epoch = 0

    if CHECKPOINT_TO_LOAD and os.path.exists(CHECKPOINT_TO_LOAD):
        print(f"Loading model from {CHECKPOINT_TO_LOAD}...")
        checkpoint = torch.load(CHECKPOINT_TO_LOAD, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        starting_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {starting_epoch}")
    else:
        print("No checkpoint found, training from scratch...")

    #
    # ✅ FIX: Training function is now OUTSIDE the else block
    # It will run in both cases: from scratch (epoch=0) or resuming (epoch=starting_epoch)
    #
    train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=NUM_EPOCHS,
        eval_freq=EVAL_FREQ,
        eval_iter=EVAL_ITER,
        start_context=START_CONTEXT,
        tokenizer=tokenizer,
        starting_epoch=starting_epoch
    )

    # Chat starts after training is finished
    start_interactive_chat(model, tokenizer, device, context_size=GPT_CONFIG_124M["context_length"])
