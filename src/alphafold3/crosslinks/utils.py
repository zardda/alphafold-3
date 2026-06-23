from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from alphafold3.common.folding_input import ProteinChain, RnaChain, DnaChain, Ligand

from alphafold3.constants import atom_types
from alphafold3.structure import mmcif as mmcif_lib
from alphafold3.crosslinks import crosslink_definitions
from alphafold3.constants import residue_names

BondAtomId = Tuple[str, int, str]

def restype_matches(restype: str, resid: int, expected: list[str]) -> bool:
    return restype in expected or (resid == 1 and "NTER" in expected)

def atom_in_residue(atom: str, restype: str) -> bool:
    expected_atoms = atom_types.RESIDUE_ATOMS.get(restype, [])
    return atom in expected_atoms

def get_unused_chain_id(used_ids: list[str]) -> str:
    i = 1
    while True:
        candidate = mmcif_lib.int_id_to_str_id(i)
        if candidate not in used_ids:
            return candidate
        i += 1

class Residue:
    def __init__(self, chain_id: str, resid: int, restype: str):
        self.chain_id = chain_id
        self.resid = resid
        self.restype = restype

    def __repr__(self) -> str:
        return f"Residue({self.chain_id}:{self.resid} {self.restype})"


# Chain-type aware 1-letter to CCD/3-letter code mapping
_DNA_1TO3 = {"A": "DA", "C": "DC", "G": "DG", "T": "DT"}
_RNA_1TO3 = {"A": "A", "C": "C", "G": "G", "U": "U"}


def _resolve_restype(chain, resid: int) -> str:
    """Get the 3-letter/CCD residue type for a chain at a given position."""
    if hasattr(chain, 'paired_msa'):  # ProteinChain
        one = chain.sequence[resid - 1]
        # Check for PTM modifications
        if hasattr(chain, '_ptms') and chain._ptms:
            for ptm_code, ptm_index in chain._ptms:
                if ptm_index == resid:
                    return ptm_code
        return residue_names.PROTEIN_COMMON_ONE_TO_THREE.get(one, "UNK")
    elif hasattr(chain, '_description'):  # RnaChain or DnaChain
        one = chain.sequence[resid - 1]
        # Check for DNA/RNA base modifications
        if hasattr(chain, '_modifications') and chain._modifications:
            for mod_code, mod_pos in chain._modifications:
                if mod_pos == resid:
                    return mod_code
        # Distinguish RNA vs DNA: RNA has 'U', DNA has 'T'
        if hasattr(chain, 'modifications') and one in _DNA_1TO3:
            return _DNA_1TO3.get(one, one)
        return _RNA_1TO3.get(one, one)
    elif hasattr(chain, 'ccd_ids'):  # Ligand
        return chain.ccd_ids[resid - 1] if resid <= len(chain.ccd_ids) else "UNK"
    return "UNK"


@dataclass(frozen=True)
class LinkHandler:
    link_definition: crosslink_definitions.LinkDefinition
    chains: "Sequence"
    residue_pairs: Sequence[Tuple["Residue", "Residue"]]

    def validate_and_get_bond_info(
            self,
            residue1: "Residue",
            residue2: "Residue",
        ) -> Tuple[str, str, str, str]:
        expected1 = self.link_definition.get_expected_restypes_bond1()
        expected2 = self.link_definition.get_expected_restypes_bond2()
        if not restype_matches(residue1.restype, residue1.resid, expected1):
            raise ValueError(
                f"Residue {residue1.chain_id}:{residue1.resid} {residue1.restype} "
                f"does not match expected {expected1}"
            )
        if not restype_matches(residue2.restype, residue2.resid, expected2):
            raise ValueError(
                f"Residue {residue2.chain_id}:{residue2.resid} {residue2.restype} "
                f"does not match expected {expected2}"
            )
        bond1_atom1 = self.link_definition.get_bond_atom1(residue1.restype, residue1.resid, bond=1)
        bond2_atom1 = self.link_definition.get_bond_atom1(residue2.restype, residue2.resid, bond=2)
        bond1_atom2 = self.link_definition.get_bond_atom2(bond=1)
        bond2_atom2 = self.link_definition.get_bond_atom2(bond=2)
        return bond1_atom1, bond1_atom2, bond2_atom1, bond2_atom2

    def create_bonded_atom_pairs(
        self,
        used_chain_ids: List[str]
    ) -> Tuple[List[Tuple[BondAtomId, BondAtomId]], List[str]]:
        bond_pairs = []
        ligand_ids = []
        ligand_resid = 1
        id_to_chain = {chain.id: chain for chain in self.chains}

        for (chain_id1, resid1), (chain_id2, resid2) in self.residue_pairs:
            residue1 = Residue(
                chain_id1, resid1,
                _resolve_restype(id_to_chain[chain_id1], resid1)
            )
            residue2 = Residue(
                chain_id2, resid2,
                _resolve_restype(id_to_chain[chain_id2], resid2)
            )

            bond1_atom1, bond1_atom2, bond2_atom1, bond2_atom2 = \
                self.validate_and_get_bond_info(residue1, residue2)
            new_ligand_id = get_unused_chain_id(used_chain_ids)
            ligand_ids.append(new_ligand_id)
            used_chain_ids.append(new_ligand_id)

            pair1 = ((residue1.chain_id, residue1.resid, bond1_atom1),
                     (new_ligand_id, ligand_resid, bond1_atom2))
            pair2 = ((residue2.chain_id, residue2.resid, bond2_atom1),
                     (new_ligand_id, ligand_resid, bond2_atom2))
            bond_pairs.extend([pair1, pair2])
        return bond_pairs, ligand_ids
