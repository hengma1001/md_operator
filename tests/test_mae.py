"""Parsing a Maestro structure file into a topology.

Some DESRES folding sets ship a PDB and some ship only ``.mae``; NuG2 is one of
the latter. The parser only has to recover the PDB-ish columns, but it has to
recover them in the file's own atom order, because that order is what makes the
result line up with the DCD frames.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from mae_to_pdb import parse_atom_block  # noqa: E402

MAE = """{
  s_m_m2io_version
  :::
  2.0.0
}

f_m_ct {
  s_m_title
  :::
  "test"
  m_atom[3] {
    s_m_pdb_atom_name
    s_m_pdb_residue_name
    s_m_chain_name
    i_m_residue_number
    r_m_x_coord
    r_m_y_coord
    r_m_z_coord
    i_m_atomic_number
    :::
    1 " N  " " ASP" "A" 6 -11.350 -6.079 -0.703 7
    2 " CA " " ASP" "A" 6 -10.979 -6.212 -2.184 6
    3 " HA " " ASP" "A" 6 -10.100 -5.600 -2.400 1
    :::
  }
}
"""


def test_parses_fields_and_rows_in_file_order():
    fields, rows = parse_atom_block(MAE)
    assert fields[0] == "s_m_pdb_atom_name"
    assert len(rows) == 3
    # rows keep the leading atom index, so fields sit one column later
    col = {n: i + 1 for i, n in enumerate(fields)}
    assert [r[col["s_m_pdb_atom_name"]].strip('"').strip() for r in rows] == ["N", "CA", "HA"]
    assert [int(r[col["i_m_atomic_number"]]) for r in rows] == [7, 6, 1]


def test_quoted_values_containing_spaces_survive():
    """Atom and residue names are padded inside quotes; naive splitting breaks them."""
    fields, rows = parse_atom_block(MAE)
    col = {n: i + 1 for i, n in enumerate(fields)}
    assert rows[0][col["s_m_pdb_residue_name"]] == '" ASP"'
    assert all(len(r) == len(fields) + 1 for r in rows), "a row lost or gained a column"


def test_a_row_count_mismatch_is_an_error():
    broken = MAE.replace("m_atom[3]", "m_atom[4]")
    with pytest.raises(ValueError, match="declares 4 atoms"):
        parse_atom_block(broken)


def test_a_file_without_an_atom_block_is_rejected():
    with pytest.raises(ValueError, match="no m_atom block"):
        parse_atom_block("{\n  s_m_m2io_version\n  :::\n  2.0.0\n}\n")
