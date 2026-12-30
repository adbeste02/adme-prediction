"""
A message-passing neural network for molecules, in plain PyTorch.

The whole idea in one paragraph: every atom starts with a vector describing
itself. In each round, every atom collects information from the atoms it is
bonded to, combines that with what it already knew, and updates its vector.
After one round an atom "knows about" its neighbours; after three, about
everything within three bonds. Finally all the atom vectors in a molecule are
averaged into a single molecule vector, which feeds a small prediction head.

Compare that with a Morgan fingerprint, which does something structurally
similar -- expanding outward from each atom -- but with a *fixed* rule chosen
in advance and identical for every prediction task. Here the rule is learned,
and learned specifically for predicting logD. That is the entire hypothesis
being tested: does a learned representation beat a hand-designed one at this
data scale?

Implemented without torch-geometric (torch 2.16 removed the public
torch.jit.script API that PyG 2.8.1 depends on), so every operation is
visible.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from molgraph import EDGE_DIM, NODE_DIM


def scatter_mean(src: torch.Tensor, index: torch.Tensor, num_rows: int) -> torch.Tensor:
    """
    Average rows of `src` into `num_rows` buckets given by `index`.

    This is the one primitive graph networks need and plain PyTorch does not
    provide directly. `index_add_` sums rows into buckets; dividing by the
    per-bucket count turns the sum into a mean. Empty buckets are clamped to
    a count of 1 so they come out as zeros rather than NaN.
    """
    out = torch.zeros(num_rows, src.shape[1], device=src.device, dtype=src.dtype)
    out.index_add_(0, index, src)

    counts = torch.zeros(num_rows, device=src.device, dtype=src.dtype)
    counts.index_add_(0, index, torch.ones(index.shape[0], device=src.device,
                                           dtype=src.dtype))
    return out / counts.clamp(min=1).unsqueeze(1)


class MessagePassingLayer(nn.Module):
    """
    One round of message passing.

    For every directed edge (source -> destination):
      1. Build a message from the source atom's state and the bond's features.
      2. Average all messages arriving at each destination atom.
      3. Update each atom from its old state plus the aggregated message.

    Averaging rather than summing matters: a carbon with four neighbours would
    otherwise produce messages four times larger than one with a single
    neighbour, and the network would be learning about atom degree through the
    back door rather than from the degree feature that is already supplied.
    """

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(hidden_dim + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr):
        if edge_index.shape[1] == 0:
            # No bonds (single-atom molecule): nothing to aggregate.
            return self.norm(h)

        source, destination = edge_index[0], edge_index[1]

        # 1. message per edge, from the source atom plus the bond
        messages = self.message(torch.cat([h[source], edge_attr], dim=1))

        # 2. average the messages arriving at each atom
        aggregated = scatter_mean(messages, destination, num_rows=h.shape[0])

        # 3. update, with a residual connection so information from earlier
        #    rounds is not overwritten
        updated = self.update(torch.cat([h, aggregated], dim=1))
        return self.norm(h + self.dropout(updated))


class MolecularGNN(nn.Module):
    """
    Embed atoms, pass messages, pool to a molecule vector, predict.

    Pooling uses both mean and max over each molecule's atoms, concatenated.
    The mean captures the molecule's average character; the max captures
    whether any single atom has an extreme feature, which the mean would wash
    out. Both are permutation-invariant, so the prediction does not depend on
    the arbitrary order atoms happen to be listed in -- a symmetry built into
    the architecture rather than learned from data.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
    ):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.ReLU(),
        )
        self.layers = nn.ModuleList(
            [MessagePassingLayer(hidden_dim, edge_dim, dropout)
             for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch):
        h = self.embed(batch.x)

        for layer in self.layers:
            h = layer(h, batch.edge_index, batch.edge_attr)

        mean_pool = scatter_mean(h, batch.batch, batch.num_graphs)
        max_pool = self._scatter_max(h, batch.batch, batch.num_graphs)
        molecule = torch.cat([mean_pool, max_pool], dim=1)

        return self.head(molecule).squeeze(-1)

    @staticmethod
    def _scatter_max(src, index, num_rows):
        out = torch.full(
            (num_rows, src.shape[1]), float("-inf"),
            device=src.device, dtype=src.dtype,
        )
        out = out.index_reduce(0, index, src, reduce="amax", include_self=True)
        # A molecule with no atoms cannot occur, but guard against -inf anyway.
        return torch.nan_to_num(out, neginf=0.0)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def count_message_passing_reach(num_layers: int) -> str:
    """Plain-language description of how far information travels."""
    return (
        f"{num_layers} rounds of message passing: each atom's final vector "
        f"reflects every atom within {num_layers} bonds of it."
    )


if __name__ == "__main__":
    from molgraph import collate, mol_to_graph

    torch.manual_seed(0)
    model = MolecularGNN()
    print(f"Node features in: {NODE_DIM}, edge features in: {EDGE_DIM}")
    print(f"Parameters: {model.num_parameters():,}")
    print(count_message_passing_reach(len(model.layers)))

    graphs = [
        mol_to_graph("CC(=O)Oc1ccccc1C(=O)O", 1.31),   # aspirin
        mol_to_graph("Cn1cnc2c1c(=O)n(C)c(=O)n2C", -0.07),  # caffeine
        mol_to_graph("C", 1.09),                        # methane, no bonds
    ]
    batch = collate(graphs)

    model.eval()
    with torch.no_grad():
        pred = model(batch)
    print(f"\nForward pass on {batch.num_graphs} molecules -> {tuple(pred.shape)}")
    print(f"Untrained predictions: {[round(p, 3) for p in pred.tolist()]}")

    # Permutation invariance check: reordering a molecule's atoms must not
    # change its prediction. This is a property of the architecture, so it
    # should hold exactly (to floating-point tolerance) even untrained.
    g = graphs[0]
    perm = torch.randperm(g.num_atoms)
    inverse = torch.argsort(perm)
    shuffled = type(g)(
        x=g.x[perm],
        edge_index=inverse[g.edge_index],
        edge_attr=g.edge_attr,
        y=g.y,
        smiles=g.smiles,
    )
    with torch.no_grad():
        a = model(collate([g])).item()
        b = model(collate([shuffled])).item()
    print(f"\nPermutation invariance: {a:.6f} vs {b:.6f} "
          f"(difference {abs(a - b):.2e})")
    assert abs(a - b) < 1e-4, "model is not permutation invariant"
    print("Passed: atom ordering does not affect the prediction.")
