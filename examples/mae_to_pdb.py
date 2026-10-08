"""Write a PDB topology from a Maestro (.mae) structure file.

Some DESRES folding sets ship a PDB next to their DCD segments and some ship
only ``system.mae`` / ``<name>-protein.mae``. ``prepare_folding_traj.py`` needs
a topology mdtraj can read, so this converts one.

Only the ``m_atom`` block is read, and only the PDB-ish columns in it: atom
name, residue name, chain, residue number, coordinates and atomic number. That
is all a topology needs, and it keeps the atom *order* of the .mae, which is
what makes the result line up with the DCD frames.

    python examples/mae_to_pdb.py .../NuG2-0-protein/NuG2-0-protein.mae \\
        --out .../NuG2-0-protein/NuG2-0.pdb
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ELEMENTS = {
    1: "H", 6: "C", 7: "N", 8: "O", 11: "NA", 12: "MG", 15: "P", 16: "S",
    17: "CL", 19: "K", 20: "CA", 26: "FE", 30: "ZN",
}


def parse_atom_block(text: str) -> tuple[list[str], list[list[str]]]:
    """Return ``(field names, rows)`` of the ``m_atom`` block, in file order."""
    m = re.search(r"m_atom\[(\d+)\]\s*\{", text)
    if m is None:
        raise ValueError("no m_atom block found; is this a Maestro file?")
    n_atoms = int(m.group(1))

    body = text[m.end() :]
    first, second = body.index(":::"), body.index(":::", body.index(":::") + 3)
    fields = [ln.strip() for ln in body[:first].splitlines() if ln.strip()]
    rows = []
    for line in body[first + 3 : second].splitlines():
        line = line.strip()
        if not line:
            continue
        # values are whitespace-separated but quoted strings may contain spaces
        rows.append(re.findall(r'"[^"]*"|\S+', line))
    if len(rows) != n_atoms:
        raise ValueError(f"header declares {n_atoms} atoms but {len(rows)} rows were read")
    return fields, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mae")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fields, rows = parse_atom_block(Path(a.mae).read_text(errors="replace"))
    # rows start with the atom index, so every field sits one column later
    col = {name: i + 1 for i, name in enumerate(fields)}
    need = ("s_m_pdb_atom_name", "s_m_pdb_residue_name", "i_m_residue_number",
            "r_m_x_coord", "r_m_y_coord", "r_m_z_coord", "i_m_atomic_number")
    missing = [f for f in need if f not in col]
    if missing:
        raise SystemExit(f"the m_atom block is missing {missing}")

    def val(row, field, default=""):
        i = col.get(field)
        if i is None or i >= len(row):
            return default
        return row[i].strip('"')

    lines = []
    for serial, row in enumerate(rows, start=1):
        name = val(row, "s_m_pdb_atom_name").strip()
        resn = val(row, "s_m_pdb_residue_name").strip()[:3]
        chain = (val(row, "s_m_chain_name", "A").strip() or "A")[0]
        resi = int(float(val(row, "i_m_residue_number", "1")))
        x, y, z = (float(val(row, f"r_m_{c}_coord")) for c in "xyz")
        elem = ELEMENTS.get(int(float(val(row, "i_m_atomic_number", "6"))), "C")
        # PDB puts a one- to three-character name in columns 14-16; four-character
        # names start in column 13. Getting this wrong makes mdtraj guess the
        # element from the wrong characters.
        field = f"{name:<4}" if len(name) >= 4 else f" {name:<3}"
        lines.append(
            f"ATOM  {serial:>5} {field}{resn:>4} {chain}{resi:>4}    "
            f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00  0.00          {elem:>2}"
        )
    lines.append("END")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out}: {len(rows)} atoms, {len({int(float(val(r, 'i_m_residue_number', '1'))) for r in rows})} residues")


if __name__ == "__main__":
    main()
