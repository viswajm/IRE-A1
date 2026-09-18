import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import yaml

# Ensure project root is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

class AttentionUserEncoder(nn.Module):
    """4-head, 2-layer transformer over history embeddings."""
    def __init__(self, embed_dim: int, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Learnable positional encoding (max_hist = 30)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 30, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Additive attention pooling parameters
        self.W = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, 1, bias=False)

    def forward(self, history_embs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            history_embs: (B, max_hist, D)
            mask: (B, max_hist) boolean where True means PAD (ignored)
        Returns:
            user_vecs: (B, D) L2-normalized user vectors
        """
        B, seq_len, D = history_embs.shape
        
        # 1. Add positional encoding
        x = history_embs + self.pos_embedding[:, :seq_len, :]
        
        # 2. Transformer
        x = self.transformer(x, src_key_padding_mask=mask)
        
        # 3. Additive attention pooling
        # alpha_i = softmax(v^T tanh(W h_i))
        attn_weights = self.v(torch.tanh(self.W(x))).squeeze(-1)  # (B, seq_len)
        
        # Mask out padding items so they get 0 attention
        attn_weights = attn_weights.masked_fill(mask, -1e9)
        alpha = torch.softmax(attn_weights, dim=-1)  # (B, seq_len)
        
        # user_vec = sum_i alpha_i * h_i
        user_vec = torch.bmm(alpha.unsqueeze(1), x).squeeze(1)  # (B, D)
        
        # Edge case: empty history (mask is all True for the row). Use global mean (which we'll handle as 0 or handled before)
        # Actually, if mask is all True, alpha becomes NaN. Let's fix that.
        all_pad = mask.all(dim=1, keepdim=True)
        user_vec = torch.where(all_pad, torch.zeros_like(user_vec), user_vec)
        
        # 4. L2-normalize
        norm = torch.norm(user_vec, p=2, dim=1, keepdim=True)
        user_vec = user_vec / torch.clamp(norm, min=1e-8)
        
        return user_vec


class ClickDataset(Dataset):
    def __init__(self, behaviors_df: pl.DataFrame, embeddings: np.ndarray, article_id_to_idx: dict, max_hist: int = 30):
        self.histories = behaviors_df["article_id_fixed"].to_list()
        self.inviews = behaviors_df["article_ids_inview"].to_list()
        self.clicked = behaviors_df["article_ids_clicked"].to_list()
        self.embeddings = embeddings
        self.article_id_to_idx = article_id_to_idx
        self.max_hist = max_hist
        self.D = embeddings.shape[1]
        
        # Generate positive/negative pairs. 1 pos + up to 4 neg per impression.
        self.samples = []
        for i, (hist, inview, click) in enumerate(zip(self.histories, self.inviews, self.clicked)):
            if not inview or not click:
                continue
            hist = [aid for aid in (hist or []) if aid in self.article_id_to_idx]
            inview = [aid for aid in inview if aid in self.article_id_to_idx]
            click = set([aid for aid in click if aid in self.article_id_to_idx])
            
            if not inview or not click:
                continue
                
            positives = [aid for aid in inview if aid in click]
            negatives = [aid for aid in inview if aid not in click]
            
            if not positives:
                continue
                
            # Sample 1 pos
            pos = np.random.choice(positives)
            self.samples.append((hist, pos, 1.0))
            
            # Sample up to 4 neg
            n_neg = min(4, len(negatives))
            if n_neg > 0:
                negs = np.random.choice(negatives, size=n_neg, replace=False)
                for neg in negs:
                    self.samples.append((hist, neg, 0.0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist, cand, label = self.samples[idx]
        
        # Build history embs
        seq_len = min(len(hist), self.max_hist)
        hist_embs = np.zeros((self.max_hist, self.D), dtype=np.float32)
        mask = np.ones(self.max_hist, dtype=bool)  # True means PAD
        
        for i in range(seq_len):
            idx_in_emb = self.article_id_to_idx[hist[-seq_len + i]] # take most recent
            hist_embs[i] = self.embeddings[idx_in_emb]
            mask[i] = False
            
        cand_emb = self.embeddings[self.article_id_to_idx[cand]]
        
        return (
            torch.tensor(hist_embs),
            torch.tensor(mask),
            torch.tensor(cand_emb),
            torch.tensor(label, dtype=torch.float32)
        )


def train_attention_encoder(
    config_path: str,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> Path:
    """Train attention encoder on click data (binary CE loss). Save model checkpoint."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    
    print(f"Loading training behaviors for {dataset}...")
    train_df = pl.read_parquet(proc_dir / "train_behaviors.parquet")
    
    index_dir = Path(f"data/index/{dataset}_faiss")
    print("Loading embeddings...")
    embeddings = np.load(index_dir / "embeddings.npy")
    article_ids = np.load(index_dir / "article_ids.npy")
    article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(article_ids)}
    
    print("Preparing dataset...")
    train_dataset = ClickDataset(train_df, embeddings, article_id_to_idx)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    D = embeddings.shape[1]
    num_heads = config.get("reranker", {}).get("attention_heads", 4)
    num_layers = config.get("reranker", {}).get("attention_layers", 2)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionUserEncoder(embed_dim=D, num_heads=num_heads, num_layers=num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    
    print(f"Starting training on {device} for {epochs} epochs...")
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0.0
        for batch_idx, (hist_embs, mask, cand_emb, labels) in enumerate(train_loader):
            hist_embs = hist_embs.to(device)
            mask = mask.to(device)
            cand_emb = cand_emb.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            user_vecs = model(hist_embs, mask)
            
            # score = dot(user_vec, cand_emb)
            scores = torch.sum(user_vecs * cand_emb, dim=1)
            
            loss = criterion(scores, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            if (batch_idx + 1) % 100 == 0:
                print(f"Epoch {epoch+1}/{epochs} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
        
    model_dir = Path(config.get("reranker", {}).get("model_dir", "data/models"))
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{dataset}_attention.pt"
    
    torch.save(model.state_dict(), model_path)
    print(f"Saved model to {model_path}")
    return model_path


def encode_users_with_attention(
    config_path: str,
    model_path: Path,
    split: str = "train",
) -> Path:
    """Encode all users in split using trained attention model."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    dataset = config["dataset"]
    proc_dir = Path(config["paths"]["processed_dir"])
    
    behaviors_path = proc_dir / f"{split}_behaviors.parquet"
    print(f"Loading {split} behaviors for encoding...")
    df = pl.read_parquet(behaviors_path)
    histories = df["article_id_fixed"].to_list()
    
    index_dir = Path(f"data/index/{dataset}_faiss")
    embeddings = np.load(index_dir / "embeddings.npy")
    article_ids = np.load(index_dir / "article_ids.npy")
    global_mean = np.load(index_dir / "global_mean.npy") if (index_dir / "global_mean.npy").exists() else np.zeros(embeddings.shape[1], dtype=np.float32)
    article_id_to_idx = {int(aid): int(idx) for idx, aid in enumerate(article_ids)}
    
    D = embeddings.shape[1]
    num_heads = config.get("reranker", {}).get("attention_heads", 4)
    num_layers = config.get("reranker", {}).get("attention_layers", 2)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AttentionUserEncoder(embed_dim=D, num_heads=num_heads, num_layers=num_layers).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    batch_size = 512
    all_user_vecs = []
    
    max_hist = 30
    
    print("Generating user vectors in batches...")
    with torch.no_grad():
        for i in range(0, len(histories), batch_size):
            batch_hist = histories[i:i+batch_size]
            B = len(batch_hist)
            
            hist_embs = np.zeros((B, max_hist, D), dtype=np.float32)
            mask = np.ones((B, max_hist), dtype=bool)
            
            for b, hist in enumerate(batch_hist):
                if not hist:
                    continue
                hist = [aid for aid in hist if aid in article_id_to_idx]
                seq_len = min(len(hist), max_hist)
                if seq_len == 0:
                    continue
                for j in range(seq_len):
                    idx_in_emb = article_id_to_idx[hist[-seq_len + j]]
                    hist_embs[b, j] = embeddings[idx_in_emb]
                    mask[b, j] = False
                    
            hist_embs_t = torch.tensor(hist_embs).to(device)
            mask_t = torch.tensor(mask).to(device)
            
            user_vecs = model(hist_embs_t, mask_t)
            
            # fallback to global mean for empty histories
            all_pad = mask_t.all(dim=1)
            if all_pad.any():
                global_mean_t = torch.tensor(global_mean).to(device)
                global_mean_t = global_mean_t / torch.clamp(torch.norm(global_mean_t), min=1e-8)
                user_vecs[all_pad] = global_mean_t
                
            all_user_vecs.append(user_vecs.cpu().numpy())
            
    user_vecs_np = np.concatenate(all_user_vecs, axis=0)
    out_path = proc_dir / f"{split}_attention_vecs.npy"
    np.save(out_path, user_vecs_np)
    print(f"Saved {len(user_vecs_np)} attention user vectors to {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mind", "ebnerd"], required=True)
    parser.add_argument("--mode", choices=["train", "encode"], default="train")
    parser.add_argument("--split", choices=["train", "val"], default="train", help="Split to encode")
    args = parser.parse_args()
    
    config_path = f"config/{args.dataset}.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    model_dir = Path(config.get("reranker", {}).get("model_dir", "data/models"))
    model_path = model_dir / f"{args.dataset}_attention.pt"
    
    if args.mode == "train":
        epochs = config.get("reranker", {}).get("attention_epochs", 5)
        lr = config.get("reranker", {}).get("attention_lr", 0.001)
        train_attention_encoder(config_path, epochs=epochs, lr=lr)
        
        # After training, encode both train and val splits
        encode_users_with_attention(config_path, model_path, split="train")
        encode_users_with_attention(config_path, model_path, split="val")
        
    elif args.mode == "encode":
        encode_users_with_attention(config_path, model_path, split=args.split)


if __name__ == "__main__":
    main()
