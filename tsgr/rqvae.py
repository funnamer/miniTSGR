"""Train a residual-quantized autoencoder on the frozen item embeddings."""

from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
from torch import nn

from .index import device, residual_index_path
from .io import artifact, file_hash, write_json


class ResidualAutoencoder(nn.Module):
    def __init__(self, input_dim, width, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 256), nn.GELU(), nn.Linear(256, 128),
                                     nn.GELU(), nn.Linear(128, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 128), nn.GELU(), nn.Linear(128, 256),
                                     nn.GELU(), nn.Linear(256, input_dim))
        self.codebooks = nn.ModuleList(nn.Embedding(width, latent_dim) for _ in range(3))

    @staticmethod
    @torch.no_grad()
    def nearest(residual, weights):
        return (weights.square().sum(dim=1) - 2 * residual @ weights.T).argmin(dim=1)

    @torch.no_grad()
    def initialize_centroids(self, samples, seed):
        residual = self.encoder(samples)
        with threadpool_limits(limits=4):
            for book in self.codebooks:
                kmeans = MiniBatchKMeans(n_clusters=book.num_embeddings, batch_size=2048,
                                         n_init=1, random_state=seed)
                kmeans.fit(residual.cpu().numpy())
                book.weight.copy_(torch.as_tensor(kmeans.cluster_centers_, device=residual.device))
                residual -= book(self.nearest(residual, book.weight))

    def quantize(self, latent):
        residual = latent
        quantization_loss = latent.new_zeros(())
        codes = []
        for book in self.codebooks:
            code = self.nearest(residual, book.weight)
            vector = book(code)
            codebook = (residual.detach() - vector).square().sum(dim=1).mean()
            commitment = (residual - vector.detach()).square().sum(dim=1).mean()
            quantization_loss = quantization_loss + codebook + 0.25 * commitment
            residual = residual - vector.detach()
            codes.append(code)
        return latent - residual, quantization_loss, torch.stack(codes, dim=1)

    def forward(self, inputs):
        latent = self.encoder(inputs)
        quantized, penalty, _ = self.quantize(latent)
        reconstructed = self.decoder(latent + (quantized - latent).detach())
        reconstruction = (reconstructed - inputs).square().sum(dim=1).mean()
        return reconstruction, penalty

    @torch.no_grad()
    def encode(self, inputs):
        residual = self.encoder(inputs)
        codes = []
        for book in self.codebooks:
            code = self.nearest(residual, book.weight)
            residual -= book(code)
            codes.append(code)
        return torch.stack(codes, dim=1)


def write_residual_index(out, codes, width):
    # Sorting by the three-code key preserves catalog order within tied tuples.
    keys = (codes[:, 0] * width + codes[:, 1]) * width + codes[:, 2]
    order = np.argsort(keys, kind="stable").astype(np.int32)
    triples, offsets, counts = np.unique(keys[order], return_index=True, return_counts=True)
    pairs, parents = np.unique(triples // width, return_inverse=True)
    prefixes = np.column_stack((pairs // width, pairs % width)).astype(np.int32)

    first = np.full((1, width), -1, dtype=np.int32)
    used_first = np.unique(prefixes[:, 0])
    first[0, used_first] = used_first
    second = np.full((width, width), -1, dtype=np.int32)
    second[prefixes[:, 0], prefixes[:, 1]] = np.arange(len(pairs), dtype=np.int32)
    third = np.full((len(pairs), width), -1, dtype=np.int32)
    third[parents, triples % width] = np.arange(len(triples), dtype=np.int32)

    group_of = second[codes[:, 0], codes[:, 1]]
    full_codes = np.empty((len(codes), 4), dtype=np.int32)
    full_codes[:, :3] = codes
    full_codes[order, 3] = np.arange(len(codes), dtype=np.int32) - np.repeat(offsets, counts)
    for name, array in (("codes", full_codes), ("prefixes", prefixes), ("group_of", group_of),
                        ("children_0", first), ("children_1", second), ("children_2", third),
                        ("offsets", offsets), ("counts", counts), ("order", order)):
        np.save(out / f"{name}.npy", array)
    return {
        "items": len(codes),
        "sizes": [width, width, width, int(counts.max())],
        "used_codes_per_level": [int(len(np.unique(codes[:, level]))) for level in range(3)],
        "distinct_triples": len(triples),
        "items_with_unique_triple": int((counts == 1).sum()),
        "largest_collision_bucket": int(counts.max()),
    }


def build_rqvae_index(cfg, seed):
    root = Path(cfg["output"])
    settings = cfg["rqvae"]
    width, latent_dim = settings["codebook_size"], settings["latent_dim"]
    epochs, batch_size = settings["epochs"], settings["batch_size"]
    warmup_steps = settings.get("warmup_steps", 0)
    source = root / "index/embeddings.npy"
    data = np.load(source, mmap_mode="r")
    ids = root / "prepared/item_ids.npy"
    if len(data) != len(np.load(ids, mmap_mode="r")) or not 1 < width <= min(len(data), 1024):
        raise ValueError("RQ-VAE requires aligned item embeddings and a valid codebook size.")
    if min(epochs, latent_dim, batch_size) < 1 or warmup_steps < 0:
        raise ValueError("RQ-VAE dimensions and training settings must be positive.")
    slot = residual_index_path(root, seed)
    meta = {"protocol": "tiger_residual_autoencoder_v1", "seed": seed, "rqvae": settings,
            "item_ids": file_hash(ids), "source_index": file_hash(root / "index/manifest.json")}
    with artifact(slot, meta) as out:
        if out is None:
            return
        torch.manual_seed(seed)
        gpu = device()
        corpus = torch.from_numpy(np.array(data)).to(gpu)
        model = ResidualAutoencoder(data.shape[1], width, latent_dim).to(gpu)
        if warmup_steps:
            warmup = torch.optim.AdamW(model.parameters(), lr=settings["warmup_learning_rate"])
            for _ in range(warmup_steps):
                indices = torch.randint(len(corpus), (min(batch_size, len(corpus)),), device=gpu)
                inputs = corpus[indices].float()
                warmup.zero_grad(set_to_none=True)
                reconstructed = model.decoder(model.encoder(inputs))
                loss = (reconstructed - inputs).square().sum(dim=1).mean()
                loss.backward()
                warmup.step()
            print(f"rqvae seed={seed} warmup_steps={warmup_steps} reconstruction={loss.item():.6f}", flush=True)

        sample = torch.randperm(len(corpus), device=gpu)[:min(len(corpus), 32768)]
        model.initialize_centroids(corpus[sample].float(), seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
        history = []
        for epoch in range(1, epochs + 1):
            order = torch.randperm(len(corpus), device=gpu)
            losses = torch.zeros(2, device=gpu)
            for indices in order.split(batch_size):
                optimizer.zero_grad(set_to_none=True)
                reconstruction, penalty = model(corpus[indices].float())
                (reconstruction + penalty).backward()
                optimizer.step()
                losses += len(indices) * torch.stack((reconstruction.detach(), penalty.detach()))
            reconstruction, penalty = (losses / len(corpus)).tolist()
            if not np.isfinite([reconstruction, penalty]).all():
                raise ValueError(f"Non-finite RQ-VAE loss at epoch {epoch}.")
            history.append({"epoch": epoch, "reconstruction": reconstruction, "quantization_loss": penalty})
            print(f"rqvae seed={seed} epoch={epoch}/{epochs} reconstruction={reconstruction:.6f} "
                  f"quantization_loss={penalty:.6f}", flush=True)

        model.eval()
        codes = np.empty((len(corpus), 3), dtype=np.int32)
        for start in range(0, len(corpus), batch_size):
            stop = min(start + batch_size, len(corpus))
            codes[start:stop] = model.encode(corpus[start:stop].float()).cpu().numpy()
        torch.save(model.state_dict(), out / "autoencoder.pt")
        summary = write_residual_index(out, codes, width)
        write_json(out / "training.json", history)
        write_json(out / "stats.json", summary)
        print(f"RQ-VAE codebook: {summary}", flush=True)
