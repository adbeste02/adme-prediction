"""
Phase 1, part 1: get a feel for RDKit using molecules you already know.

Run it:
    python explore_molecules.py

It prints a descriptor table for a set of familiar drugs, flags which ones
satisfy Lipinski's rule of five, and writes a grid image of the structures to
output/molecules.png so you can check RDKit parsed them the way you expect.

The point of this script is calibration, not modeling. You have four years of
chemistry intuition; this is where you find out whether the numbers a computer
assigns to a molecule line up with it.
"""

from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Draw

# RDKit prints parse warnings to stderr; keep them but make them quiet by
# default so the table is readable. Comment this out when debugging SMILES.
RDLogger.DisableLog("rdApp.info")

OUT_DIR = Path("output")

# Familiar drugs spanning a wide range of size, polarity and lipophilicity.
# Swap in molecules from your own coursework -- recognising the structures is
# the point.
MOLECULES = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "diazepam": "CN1c2ccc(Cl)cc2C(=NCC1=O)c1ccccc1",
    "atorvastatin": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O",
    "morphine": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
    "penicillin G": "CC1([C@@H](N2[C@H](S1)[C@@H](C2=O)NC(=O)Cc1ccccc1)C(=O)O)C",
    "metformin": "CN(C)C(=N)NC(=N)N",
    "cholesterol": "CC(C)CCC[C@@H](C)[C@H]1CC[C@H]2[C@@H]3CC=C4C[C@@H](O)CC[C@]4(C)[C@H]3CC[C@]12C",
    # PFOS -- from your own field, and chemically unlike every drug above
    "PFOS": "C(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)(F)S(=O)(=O)O",
}


def describe(name: str, smiles: str) -> dict | None:
    """Compute a handful of interpretable descriptors for one molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # Never silently drop a molecule: a failed parse is usually a typo in
        # the SMILES, and in a real dataset you want a record of which rows
        # were lost and why.
        print(f"  !! {name}: RDKit could not parse {smiles!r}")
        return None

    row = {
        "name": name,
        "MW": Descriptors.MolWt(mol),
        "logP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotB": Descriptors.NumRotatableBonds(mol),
        "rings": Descriptors.RingCount(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
    }

    # Lipinski's rule of five: an old rule of thumb for whether a molecule is
    # likely to be orally bioavailable. Violating it is common and not fatal,
    # but it is a useful sanity check that the descriptors are sensible.
    violations = sum(
        [row["MW"] > 500, row["logP"] > 5, row["HBD"] > 5, row["HBA"] > 10]
    )
    row["lipinski_violations"] = violations
    return row


def morgan_example(smiles: str) -> None:
    """Show what a fingerprint actually is, using one molecule."""
    mol = Chem.MolFromSmiles(smiles)
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fp = gen.GetFingerprint(mol)
    on_bits = list(fp.GetOnBits())
    print(f"\nMorgan fingerprint of aspirin (radius 2, 2048 bits):")
    print(f"  {len(on_bits)} bits set out of 2048")
    print(f"  first few indices: {on_bits[:12]}")
    print(
        "  Each set bit means 'this molecule contains a particular atom "
        "environment'.\n  That is the whole idea: a molecule becomes a fixed-"
        "length vector of\n  substructure presence/absence, which a model can "
        "take as input."
    )


def main() -> None:
    print("Computing descriptors\n")
    rows = [r for name, smi in MOLECULES.items() if (r := describe(name, smi))]
    df = pd.DataFrame(rows).set_index("name").round(2)

    print(df.to_string())
    print(
        "\nMW = molecular weight | logP = calculated lipophilicity "
        "(higher = more fat-soluble)\nTPSA = topological polar surface area, "
        "A^2 | HBD/HBA = H-bond donors/acceptors\nRotB = rotatable bonds"
    )

    print("\nLipinski violations (>1 suggests poor oral bioavailability):")
    flagged = df[df["lipinski_violations"] > 0]["lipinski_violations"]
    print("  none" if flagged.empty else flagged.to_string())

    morgan_example(MOLECULES["aspirin"])

    OUT_DIR.mkdir(exist_ok=True)
    mols = [Chem.MolFromSmiles(s) for s in MOLECULES.values()]
    img = Draw.MolsToGridImage(
        mols, molsPerRow=4, subImgSize=(260, 220), legends=list(MOLECULES)
    )
    path = OUT_DIR / "molecules.png"
    # MolsToGridImage returns a PIL image in scripts, an SVG in notebooks.
    if hasattr(img, "save"):
        img.save(path)
    else:
        path = path.with_suffix(".svg")
        path.write_text(img.data)
    print(f"\nStructures written to {path}")

    df.to_csv(OUT_DIR / "descriptors.csv")
    print(f"Descriptor table written to {OUT_DIR / 'descriptors.csv'}")

    print(
        "\n--- Questions to answer in notes.md ---\n"
        "1. Rank these by logP from memory, then compare with the table.\n"
        "   Where was your intuition off, and why might RDKit disagree?\n"
        "2. PFOS is in the list. How do its descriptors compare with the\n"
        "   drugs? What does that suggest about using a model trained on\n"
        "   drug-like molecules to predict properties of PFAS?\n"
        "3. Atorvastatin violates Lipinski's rules but is one of the best-\n"
        "   selling drugs ever made. What does that tell you about rules of\n"
        "   thumb as model features?"
    )


if __name__ == "__main__":
    main()
