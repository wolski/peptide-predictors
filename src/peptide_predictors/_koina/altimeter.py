# Source: wilhelm-lab/koina at d17616997e45f6684a41a898c598e85d06130397 (Apache-2.0).
# Adapted for direct CPU calls. Removed Triton imports and request plumbing.

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pyteomics import mass as pm
from pyteomics.mass import Composition, nist_mass, std_aa_mass

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

C13C12_MASSDIFF_U = nist_mass["C"][13][0] - nist_mass["C"][12][0]
PROTON_MASS_U = nist_mass["H+"][0][0]


class FragmentFilter:
    def __init__(self) -> None:
        base = Path(__file__).parent / "data" / "altimeter"
        model_config = json.loads((base / "config.json").read_text(encoding="utf-8"))
        self.parseIonDictionary(base / "ion_dictionary.txt")
        self.ion_names = np.array(list(self.ion2index.keys()), dtype=np.object_)

        self.max_charge = model_config["max_charge"]
        self.max_length = model_config["seq_len"]
        self.unimodID2mass = {int(k): v for k, v in model_config["unimodID2mass"].items()}
        self.nl2mass = {nl: pm.calculate_mass(formula=nl) for nl in model_config["NLs"]}

        # Precompute immonium masses and num sulfurs
        self.immonium2composition = {
            k: Composition(formula=v) for k, v in model_config["immonium2composition"].items()
        }
        self.aa2nl2imm_annotations: defaultdict[str, dict[str, annot_stats]] = defaultdict(dict)
        self.aa2nl2mod_imm_annotations: defaultdict[int, dict[str, annot_stats]] = defaultdict(dict)

        for i, ion in enumerate(self.ion_names):
            if ion[0] == "I":  # immonium
                annot = imm_annotation(ion, i)
                if "(" in annot.name:  # immonium + PTM
                    unimod = model_config["mod2unimodID"][annot.name.split("(")[-1].split(")")[0]]
                    self.aa2nl2mod_imm_annotations[unimod][annot.getNLString()] = annot_stats(
                        annot.name,
                        annot.NL,
                        annot.NG,
                        annot.index,
                        self.immonium2composition,
                    )
                else:
                    self.aa2nl2imm_annotations[annot.name[1]][annot.getNLString()] = annot_stats(
                        annot.name,
                        annot.NL,
                        annot.NG,
                        annot.index,
                        self.immonium2composition,
                    )

    def parseIonDictionary(self, path: Path) -> None:
        self.ion2index: dict[str, int] = {}
        with path.open(encoding="utf-8") as infile:
            reader = csv.reader(infile, delimiter="\t")
            for row in reader:
                self.ion2index[row[0]] = len(self.ion2index)
        self.index2ion = {b: a for a, b in self.ion2index.items()}
        self.dicsz = len(self.ion2index)

    def populateValidIon(self, i: int, mz: float, mzs: NDArray[Any], filt: NDArray[Any]) -> None:
        mzs[i] = mz
        filt[i] = True

    def getAnnotName(self, frag_type: str, nl: str, frag_z: int) -> str:
        name = frag_type if nl == "" else frag_type + "-" + nl
        if frag_z > 1:
            name += "^" + str(frag_z)
        return name

    def getIonSeries(
        self,
        mono_mass_base: float,
        charge: int,
        frag_type: str,
        mzs: NDArray[Any],
        filt: NDArray[Any],
        by_NLs: Sequence[str],
        min_mz: float,
        max_mz: float,
    ) -> None:
        for nl in by_NLs:
            mono_mass = mono_mass_base - self.nl2mass[nl]

            for frag_z in range(1, 1 + min(self.max_charge, charge)):
                ion = self.getAnnotName(frag_type, nl, frag_z)

                if ion not in self.ion2index:
                    continue

                mz = (mono_mass / frag_z) + PROTON_MASS_U
                if mz < min_mz or mz > max_mz:
                    continue

                ion_index = self.ion2index[ion]

                self.populateValidIon(ion_index, mz, mzs, filt)

    def filter(
        self,
        seq: str,
        mods: dict[int, int],
        charge: int,
        mzs: NDArray[Any],
        return_b: bool,
        return_y: bool,
        return_p: bool,
        return_imm: bool,
        min_length: int,
        by_NLs: Sequence[str],
        min_mz: float,
        max_mz: float,
    ) -> NDArray[Any]:

        filt = np.full_like(mzs, False, dtype=np.bool_)

        if return_b:
            mono_mass_base = 0
            for i, aa in enumerate(seq[:-1]):
                mono_mass_base += std_aa_mass[aa] + self.unimodID2mass[mods[i]]
                if i >= min_length - 1:
                    self.getIonSeries(
                        mono_mass_base,
                        charge,
                        "b" + str(i + 1),
                        mzs,
                        filt,
                        by_NLs,
                        min_mz,
                        max_mz,
                    )

        if return_y:
            mono_mass_base = self.nl2mass["H2O"]
            for i, aa in enumerate(reversed(seq[1:])):
                mono_mass_base += std_aa_mass[aa] + self.unimodID2mass[mods[len(seq) - i - 1]]
                if i >= min_length - 1:
                    self.getIonSeries(
                        mono_mass_base,
                        charge,
                        "y" + str(i + 1),
                        mzs,
                        filt,
                        by_NLs,
                        min_mz,
                        max_mz,
                    )

        if return_p:
            mono_mass_base = self.nl2mass["H2O"]
            for i, aa in enumerate(seq):
                mono_mass_base += std_aa_mass[aa] + self.unimodID2mass[mods[i]]

            self.getIonSeries(mono_mass_base, charge, "p", mzs, filt, by_NLs, min_mz, max_mz)

        if return_imm and min_length <= 1:
            unique_AAs = set(seq)
            for aa in unique_AAs:
                if aa in self.aa2nl2imm_annotations:
                    for nl in self.aa2nl2imm_annotations[aa]:
                        annot = self.aa2nl2imm_annotations[aa][nl]
                        if annot.mono_mass < min_mz or annot.mono_mass > max_mz:
                            continue
                        self.populateValidIon(annot.index, annot.mono_mass, mzs, filt)
            for mod in mods.values():
                for nl in self.aa2nl2mod_imm_annotations[mod]:
                    annot = self.aa2nl2mod_imm_annotations[mod][nl]
                    if annot.mono_mass < min_mz or annot.mono_mass > max_mz:
                        continue
                    self.populateValidIon(annot.index, annot.mono_mass, mzs, filt)

        return ~filt


class annot_stats:
    def __init__(
        self,
        name: str,
        NLs: Sequence[str],
        NGs: Sequence[str],
        index: int,
        immonium2composition: dict[str, Any],
    ) -> None:
        self.index = index
        self.mono_mass, self.sulfurs = self.computeStats(name, NLs, NGs, immonium2composition)

    def computeStats(
        self,
        name: str,
        NLs: Sequence[str],
        NGs: Sequence[str],
        immonium2composition: dict[str, Any],
    ) -> tuple[float, int]:
        # Reusing a mutable base carries previous gains/losses into later ions.
        ef = immonium2composition[name].copy()
        for nl in NLs:
            if nl[0].isdigit():
                nl_count = int(re.findall(r"^\d+", nl)[0])
                for _ in range(nl_count):
                    ef -= Composition(formula=nl[len(str(nl_count)) :])
            else:
                ef -= Composition(formula=nl)
        for ng in NGs:
            if ng[0].isdigit():
                ng_count = int(re.findall(r"^\d+", ng)[0])
                for _ in range(ng_count):
                    ef += Composition(formula=ng[len(str(ng_count)) :])
            else:
                ef += Composition(formula=ng)
        return ef.mass() + PROTON_MASS_U, ef["S"]


class imm_annotation:
    def __init__(self, entry: str, index: int) -> None:
        self.NG: list[str] = []
        self.NL: list[str] = []
        self.index = index

        # get neutral gain
        if "+" in entry:
            splits = entry.split("+")
            self.NG.extend(splits[1:])
            entry = splits[0]

        # get neutral loss
        if "-" in entry:
            splits = entry.split("-")
            self.NL.extend(splits[1:])
            entry = splits[0]

        # get remaining name
        self.name = entry

    def getNLString(self) -> str:
        out = ""
        if self.NL:
            out += "-" + "-".join(self.NL)
        if self.NG:
            out += "+" + "+".join(self.NG)
        return out
