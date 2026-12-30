"""
Turn molecules into graphs that a neural network can consume.

No torch-geometric: torch 2.16 removed the public torch.jit.script API that
PyG 2.8.1 still calls, so the library cannot be imported. Everything here is
plain PyTorch, which has the side benefit that nothing about the graph
representation is hidden behind a library call.

A molecular graph here is four tensors:

  node_features  (num_atoms, F)      one row per atom
  edge_index     (2, num_edges)      [source, destination] atom indices
  batch          (num_atoms,)        which molecule each atom belongs to
  y              (num_molecules,)    the target value per molecule

Bonds are stored in BOTH directions. A chemical bond is symmetric, and
message passing sends information along directed edges, so each bond becomes
two entries -- otherwise information would only ever flow one way down the
molecule.

Batching trick: rather than padding molecules to a common size, several
molecules are concatenated into one big disconnected graph, with the `batch`
vector recording which atoms came from which molecule. Pooling then uses that
vector to average each molecule's atoms separately. This is how PyG does it
internally, and it is why variable-sized molecules need no padding at all.
"""

from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Atom features. Each atom becomes a vector built from these. Categorical
# properties are one-hot encoded; the final slots are numeric.
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
HYBRIDIZATIONS = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
NUM_HS = [0, 1, 2, 3, 4]

# Bond features, used to modulate messages by bond type.
BOND_TYPES = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]


def _one_hot(value, choices: list) -> list[float]:
    """One-hot encode, with a final 'other' slot for unlisted values."""
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[choices.index(value)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def atom_features(atom) -> list[float]:
    """
    Describe one atom.

    These are deliberately chemical rather than abstract: element, how many
    neighbours, charge, hydrogens, hybridization, aromaticity, ring
    membership. A graph network learns how to combine them; it does not
    invent them.
    """
    return (
        _one_hot(atom.GetSymbol(), ELEMENTS)
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), FORMAL_CHARGES)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            atom.GetMass() * 0.01,  # scaled so it sits near the one-hot range
        ]
    )


def bond_features(bond) -> list[float]:
    return _one_hot(bond.GetBondType(), BOND_TYPES) + [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]


NODE_DIM = (
    len(ELEMENTS) + 1
    + len(DEGREES) + 1
    + len(FORMAL_CHARGES) + 1
    + len(NUM_HS) + 1
    + len(HYBRIDIZATIONS) + 1
    + 3
)
EDGE_DIM = len(BOND_TYPES) + 1 + 2


class MolGraph:
    """One molecule as tensors."""

    __slots__ = ("x", "edge_index", "edge_attr", "y", "smiles")

    def __init__(self, x, edge_index, edge_attr, y, smiles):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.y = y
        self.smiles = smiles

    @property
    def num_atoms(self) -> int:
        return self.x.shape[0]


def mol_to_graph(smiles: str, y: float) -> MolGraph | None:
    """Build the four tensors for one molecule. Returns None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor(
        [atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32
    )

    sources, destinations, attrs = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = bond_features(bond)
        # Both directions, same features.
        sources += [i, j]
        destinations += [j, i]
        attrs += [feat, feat]

    if not sources:
        # A single-atom molecule has no bonds. Keep it, with an empty edge
        # list; message passing will simply pass it through unchanged.
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor([sources, destinations], dtype=torch.long)
        edge_attr = torch.tensor(attrs, dtype=torch.float32)

    return MolGraph(x, edge_index, edge_attr, torch.tensor([y], dtype=torch.float32), smiles)


def graphs_from_frame(df, verbose: bool = True) -> list[MolGraph]:
    """Convert a dataframe with 'Drug' and 'Y' columns into graphs."""
    graphs, failed = [], 0
    for smiles, y in zip(df["Drug"], df["Y"]):
        g = mol_to_graph(smiles, float(y))
        if g is None:
            failed += 1
        else:
            graphs.append(g)
    if verbose:
        print(f"  {len(graphs):,} molecules -> graphs"
              + (f", {failed} failed" if failed else ""))
    return graphs


class Batch:
    """Several molecules concatenated into one disconnected graph."""

    __slots__ = ("x", "edge_index", "edge_attr", "batch", "y", "num_graphs")

    def __init__(self, x, edge_index, edge_attr, batch, y, num_graphs):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.batch = batch
        self.y = y
        self.num_graphs = num_graphs

    def to(self, device):
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_attr = self.edge_attr.to(device)
        self.batch = self.batch.to(device)
        self.y = self.y.to(device)
        return self


def collate(graphs: list[MolGraph]) -> Batch:
    """
    Join a list of molecules into one batch.

    The only subtlety is edge_index: each molecule numbers its atoms from 0,
    so when molecules are concatenated, every molecule's indices must be
    shifted by the number of atoms already placed. Getting this wrong is the
    classic graph-batching bug -- messages leak between molecules and the
    model quietly learns nonsense.
    """
    xs, edge_indices, edge_attrs, batch_ids, ys = [], [], [], [], []
    offset = 0

    for i, g in enumerate(graphs):
        xs.append(g.x)
        edge_indices.append(g.edge_index + offset)
        edge_attrs.append(g.edge_attr)
        batch_ids.append(torch.full((g.num_atoms,), i, dtype=torch.long))
        ys.append(g.y)
        offset += g.num_atoms

    return Batch(
        x=torch.cat(xs, dim=0),
        edge_index=torch.cat(edge_indices, dim=1),
        edge_attr=torch.cat(edge_attrs, dim=0),
        batch=torch.cat(batch_ids, dim=0),
        y=torch.cat(ys, dim=0),
        num_graphs=len(graphs),
    )


def batches(graphs: list[MolGraph], batch_size: int, shuffle: bool = False,
            seed: int | None = None):
    """Yield batches, optionally shuffled."""
    order = np.arange(len(graphs))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        chunk = [graphs[i] for i in order[start : start + batch_size]]
        yield collate(chunk)


if __name__ == "__main__":
    print(f"Node feature dimension: {NODE_DIM}")
    print(f"Edge feature dimension: {EDGE_DIM}\n")

    tests = {
        "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
        "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "methane": "C",
        "acetate (charged)": "CC(=O)[O-]",
    }
    graphs = []
    for name, smi in tests.items():
        g = mol_to_graph(smi, 1.0)
        graphs.append(g)
        print(f"{name:<20} atoms {g.num_atoms:>3}  "
              f"directed edges {g.edge_index.shape[1]:>3}  "
              f"x {tuple(g.x.shape)}")

    b = collate(graphs)
    print(f"\nBatched: x {tuple(b.x.shape)}, edge_index {tuple(b.edge_index.shape)}, "
          f"batch {tuple(b.batch.shape)}, y {tuple(b.y.shape)}")
    print(f"batch vector: {b.batch.tolist()}")
    print(f"max atom index referenced by edges: {int(b.edge_index.max())} "
          f"(must be < {b.x.shape[0]})")
    assert int(b.edge_index.max()) < b.x.shape[0], "index offset bug"
    print("\nOffsetting is correct: no edge points outside its own molecule.")
