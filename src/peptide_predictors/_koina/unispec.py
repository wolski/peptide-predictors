# Adapted for direct calls from wilhelm-lab/koina
# Commit d17616997e45f6684a41a898c598e85d06130397. Apache 2.0.
# Removed Triton plumbing and pointed data paths to staged local copies.

from __future__ import annotations

from functools import reduce
from operator import add
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import NDArray


def _mass_sum(values: Iterable[float]) -> float:
    """Preserve UniSpec's left-to-right accumulation across Python versions."""
    return reduce(add, values, 0.0)


def NCE2eV(nce: float, mz: float, charge: int, instrument: str = "lumos") -> float:
    """Allowed instrument types (230807):
    - QE: q_exactive, QEHFX: q_exactive_hfx, LUMOS: lumos, ELITE: elite, VELOS: velos,
      NONE: use nce (or eV) straight.
    """
    # NONE should be used when directly inputting eV
    if instrument.lower() == "none":
        return nce

    if instrument.lower() in ["qe", "qehfx", "elite"]:
        if charge == 2:
            cf = 0.9
        elif charge == 3:
            cf = 0.85
        elif charge == 4:
            cf = 0.8
        elif charge == 5:
            cf = 0.75
        else:
            msg = "Charge not supported"
            raise RuntimeError(msg)
        ev = nce * mz / 500 * cf
        if instrument.lower() != "elite":
            ev += 5.7
    elif instrument.lower() == "velos":
        if charge == 2:
            ev = (0.0015 * nce - 0.0004) * mz
        elif charge == 3:
            ev = (0.0012 * nce - 0.0006) * mz
        elif charge == 4:
            ev = (0.0008 * nce + 0.0061) * mz
        else:
            msg = "Charge not supported"
            raise RuntimeError(msg)
    elif instrument.lower() == "lumos":
        if charge == 1:
            crosspoint = (-0.4873 * nce + 0.1931) / (-0.00094 * nce + 5.11e-4)
            if mz < crosspoint:
                ev = (9.85e-4 * nce + 5.89e-4) * mz + (0.4049 * nce + 5.752)
            else:
                ev = (1.920e-3 * nce + 7.84e-5) * mz - 8.24e-2 * nce + 5.945
        elif charge == 2:
            crosspoint = 0.4106 * nce / (7.836e-4 * nce - 2.704e-6)
            if mz < crosspoint:
                ev = (8.544e-4 * nce - 5.135e-5) * mz + 0.3383 * nce + 5.998
            else:
                ev = (1.638e-3 * nce - 5.405e-5) * mz - 0.07234 * nce + 5.998
        elif charge == 3:
            crosspoint = (-0.3802 * nce + 0.3261) / (-7.3e-4 * nce + 1.027e-3)
            if mz < crosspoint:
                ev = (8.09e-4 * nce + 1.011e-3) * mz + 0.3129 * nce + 5.673
            else:
                ev = (1.540e-3 * nce - 1.62e-5) * mz - 0.0673 * nce + 5.999
        elif charge >= 4:
            crosspoint = (0.3083 * nce + 0.9073) / (5.61e-4 * nce + 2.143e-3)
            if mz < crosspoint:
                ev = (8.79e-4 * nce - 2.183e-3) * mz + 0.245 * nce + 6.917
            else:
                ev = (1.44e-3 * nce - 4e-5) * mz - 0.0633 * nce + 6.010
        else:
            msg = "Charge not supported"
            raise RuntimeError(msg)
    else:
        msg = "instrument type not found"
        raise RuntimeError(msg)

    return ev


class UniSpecMath:
    minimum_mz = 60

    def __init__(self) -> None:
        super().__init__()
        self.output_dtype = None

        chlim = [1, 8]
        self.chrng = chlim[-1] - chlim[0] + 1

        P = Path(__file__).parent / "data" / "unispec"
        self.dic = {b: a for a, b in enumerate("ARNDCQEGHILKMFPSTWYVX")}
        self.revdic = {b: a for a, b in self.dic.items()}
        self.mdic = {
            b: a + len(self.dic)
            for a, b in enumerate(
                ["", *(P / "modifications.txt").read_text(encoding="utf-8").splitlines()]
            )
        }
        # unimod mappings
        self.mdicum = {
            1: "Acetyl",
            4: "Carbamidomethyl",
            28: "Gln->pyro-Glu",
            27: "Glu->pyro-Glu",
            35: "Oxidation",
            21: "Phospho",
            26: "Pyro-carbamidomethyl",
            # 4: 'CAM'
        }
        self.rev_mdicum = {n: m for m, n in self.mdicum.items()}
        self.um2ch: Callable[[int], int] = lambda num: self.mdic[self.mdicum[num]]

        self.revmdic = {b: a for a, b in self.mdic.items()}
        self.mass = {
            line.split()[0]: float(line.split()[1])
            for line in (P / "masses.txt").read_text(encoding="utf-8").splitlines()
        }
        self.dictionary = {
            line.split()[0]: int(line.split()[1])
            for line in (P / "dictionary.txt").read_text(encoding="utf-8").splitlines()
        }
        self.revdictionary = {b: a for a, b in self.dictionary.items()}
        self.dicsz = len(self.dictionary)
        self._possible: dict[tuple[int, bool, frozenset[str]], NDArray[np.bool_]] = {}

        self.seq_channels = len(self.dic) + len(self.mdic)
        self.channels = len(self.dic) + len(self.mdic) + self.chrng + 1
        self.seq_len = 40

    def calcmass(self, seq: str, pcharge: int, mods: Sequence[tuple[int, int]], ion: str) -> float:
        """Calculating the mass of fragments.

        Parameters
        ----------
        seq : Peptide sequence (str)
        pcharge : Precursor charge (int)
        mods : Modification lists of list ([[pos(int), typ(int)],...])
        ion : Ion type (str)

        Returns:
        -------
        mass as a float

        """
        # modification
        modamt = len(mods)
        modlst: list[tuple[int, float]] = []
        if modamt > 0:
            for mod in mods:
                [pos, typ] = mod  # mod position, amino acid, and type
                typ = self.mdicum[typ]
                modlst.append((int(pos), self.mass[typ]))

        # isotope
        isomass = self.mass["iso1"] if "+i" in ion else self.mass["iso2"]
        if ion[-1] == "i":  # evaluate isotope and set variable iso
            hold = ion.split("+")
            iso = 1 if hold[-1] == "i" else int(hold[-1][:-1])
            ion = "+".join(hold[:-1])  # join back if +CO was split
        else:
            iso = 0

        # If internal calculate here and return
        if ion[:3] == "Int":
            ion = ion.split("+")[0] if iso != 0 else ion
            parts = ion.split("-")
            nl = self.mass[parts[1]] if len(parts) > 1 else 0
            [start, extent] = [int(z) for z in parts[0][3:].split(">")]
            modmass = _mass_sum(
                [ms[1] for ms in modlst if ((ms[0] >= start) & (ms[0] < (start + extent)))]
            )
            return (
                _mass_sum([self.mass[aa] for aa in seq[start : start + extent]])
                - nl
                + iso * isomass
                + self.mass["i"]
                + modmass
            )
        # if TMT, calculate here and return
        if ion[:3] == "TMT":
            ion = ion.split("+")[0] if iso != 0 else ion

        # product charge
        hold = ion.split("^")  # separate off the charge at the end, if at all
        charge = 1 if len(hold) == 1 else int(hold[-1])  # no ^ means charge 1
        # extent
        letnum = hold[0].split("-")[0]
        let = letnum[0]  # ion type and extent is always first string separated by -
        num = (
            int(letnum[1:]) if ((let != "p") & (let != "I")) else 0
        )  # p type ions never have number

        # neutral loss
        nl = 0
        hold = hold[0].split("-")[1:]  # most are minus, separated by -
        """If NH2-CO-CH2SH, make the switch to C2H5NOS. Get rid of CO and CH2SH."""
        if len(hold) > 0 and ("NH2" in hold[0]):
            mult = int(hold[0][0]) if ((ord(hold[0][0]) >= 48) & (ord(hold[0][0]) <= 57)) else ""
            hold[0] = str(mult) + "C2H5NOS"
            del (hold[1], hold[1])
        for loss in hold:
            item = loss
            if "+" in item:  # only CO can be a +
                items = item.split("+")  # split it e.g. H2O+CO
                nl -= self.mass[items[0]]  # always minus the first
                nl += self.mass[items[1]]  # always plus the second
            else:
                if (ord(item[0]) >= 48) & (
                    ord(item[0]) <= 57
                ):  # if there are e.g. 2 waters -> 2H2O
                    mult = int(item[0])
                    item = item[1:]
                else:
                    mult = 1
                nl -= mult * self.mass[item]

        if let == "a":
            sm = _mass_sum([self.mass[aa] for aa in seq[:num]])
            modmass = _mass_sum(
                [mod[1] for mod in modlst if num > mod[0]]
            )  # if modification is before extent from n terminus
            return self.mass["i"] + (sm + modmass - self.mass["CO"] + nl + iso * isomass) / charge
        if let == "b":
            sm = _mass_sum([self.mass[aa] for aa in seq[:num]])
            modmass = _mass_sum(
                [mod[1] for mod in modlst if num > mod[0]]
            )  # if modification is before extent from n terminus
            return self.mass["i"] + (sm + modmass + nl + iso * isomass) / charge
        if let == "p":
            # p eq.: proton + (aa+H2O+mods+i)/charge
            sm = _mass_sum([self.mass[aa] for aa in seq])
            charge = int(pcharge) if ((charge == 1) & ("^1" not in ion)) else charge
            modmass = _mass_sum([mod[1] for mod in modlst])  # add all modifications
            return self.mass["i"] + (sm + self.mass["H2O"] + modmass + nl + iso * isomass) / charge
        if let == "y":
            sm = _mass_sum([self.mass[aa] for aa in seq[-num:]])
            modmass = _mass_sum(
                [mod[1] for mod in modlst if ((len(seq) - num) <= mod[0])]
            )  # if modification is before extent from c terminus
            return (
                self.mass["i"] + (sm + self.mass["H2O"] + modmass + nl + iso * isomass) / charge
            )  # 0.9936 1.002
        if let == "I":
            sm = self.mass[letnum]
            return (sm + iso * isomass) / charge
        return False

    def inptsr(self, info: Any) -> NDArray[Any]:

        (seq, mod, charge, ev, _nce) = info
        output = np.zeros((self.channels, self.seq_len), dtype=np.float32)

        # Sequence
        assert len(seq) <= self.seq_len, "Exceeded maximum peptide length."
        intseq = [self.dic[o] for o in seq] + (self.seq_len - len(seq)) * [self.dic["X"]]
        assert len(intseq) == self.seq_len
        output[: len(self.dic)] = np.eye(len(self.dic))[intseq].T

        # PTMs
        output[len(self.dic)] = 1.0
        if len(mod) > 0:
            for n in mod:
                [pos, modtyp] = n
                output[self.um2ch(modtyp), int(pos)] = 1.0
                output[len(self.dic), int(pos)] = 0.0

        output[self.seq_channels + int(charge) - 1] = 1.0
        output[-1, :] = float(ev) / 100.0

        return output

    def filter_fake(self, pepinfo: Any, masses: NDArray[Any], ions: Sequence[str]) -> NDArray[Any]:
        """Filter out the ions which cannot possibly occur for the peptide being
         predicted.

        Parameters
        ----------
        pepinfo : tuple of (sequence, mods, charge, ev, nce). Identical to
                   second output of str2dat().
        masses: array of predicted ion masses
        ions : array or list of predicted ion strings.

        Returns:
        -------
        Return a numpy boolean array which you can use externally to select
         indices of m/z, abundance, or ion arrays

        """
        seq, mods, *_ = pepinfo
        names = frozenset(self.mdicum[typ] for _, typ in mods)
        return self._structural_mask(len(seq), "P" in seq, names, ions) & (masses > self.minimum_mz)

    @staticmethod
    def _structural_mask(
        length: int, proline: bool, modlst: frozenset[str], ions: Sequence[str]
    ) -> NDArray[np.bool_]:
        filt: list[bool] = []
        for ion in ions:
            a = True
            if "Int" in ion:
                start, ext = (int(j) for j in ion[3:].split("+")[0].split("-")[0].split(">")[:2])
                if start + ext >= length:
                    a = False
            if ion[0] in "aby" and int(ion[1:].split("-")[0].split("+")[0].split("^")[0]) >= length:
                a = False
            if "H3PO4" in ion and "Phospho" not in modlst:
                a = False
            if "CH3SOH" in ion and "Oxidation" not in modlst:
                a = False
            if "CH2SH" in ion and "Carbamidomethyl" not in modlst:
                a = False
            if "IPA" in ion and not proline:
                a = False
            filt.append(a)
        return np.array(filt)

    def grid_layout(
        self, info: Any, indices: Sequence[int] | None
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Order the unranked ion dictionary once for the whole collision-energy grid."""
        dictionary = list(self.dictionary)
        columns = np.arange(self.dicsz) if indices is None else np.asarray(indices)
        labels = np.tile(np.array(dictionary, dtype=object)[columns], (len(info), 1))
        masses = np.zeros(labels.shape)
        for i, (seq, mods, charge, _, _) in enumerate(info):
            # Only the structural mask can be shared across different sequences.
            # Exact masses still depend on sequence and localized modifications.
            key = (len(seq), "P" in seq, frozenset(self.mdicum[t] for _, t in mods))
            if key not in self._possible:
                self._possible[key] = self._structural_mask(*key, dictionary)
            possible = self._possible[key][columns]
            masses[i, possible] = [
                self.calcmass(seq, charge, mods, label) for label in labels[i, possible]
            ]
        self.convert_internal_batch(labels, info)
        order = np.argsort(labels, axis=1)
        row = np.arange(len(info))[:, None]
        return masses[row, order], labels[row, order], columns[order]

    def convert_internal_batch(self, ions: NDArray[Any], info: Any) -> None:
        for i, j in enumerate(info):
            seq, _mod, _charge, _ev, _nce = j
            for k, ion in enumerate(ions[i]):
                if "Int" in ion:
                    [start, ext] = [
                        int(j) for j in ion[3:].split("+")[0].split("-")[0].split(">")[:2]
                    ]
                    back = ion[len(str(start)) + len(str(ext)) + 4 :]
                    ret_ion = f"Int/{seq[start : start + ext]}{back}/{start}"
                    ions[i, k] = ret_ion

    def ToSpec(
        self,
        pred: NDArray[Any],
        pepinfo: Any,
        top: int = 200,
        rm_lowmz: bool = True,  # noqa: ARG002 - shared adapter signature
        rm_fake: bool = True,
        ion_indices: Sequence[int] | None = None,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:

        pred /= pred.max(1, keepdims=True)
        if ion_indices is None:
            rdinds = np.argsort(pred, axis=-1)[:, -top:]
        else:
            # Preserve the full-spectrum normalization above. Evaluate masses
            # only for structurally eligible ions when there is no top-k cut.
            top = len(ion_indices)
            rdinds = np.broadcast_to(ion_indices, (len(pred), top))
        tile = np.tile(np.arange(pred.shape[0])[:, None], [1, top])
        pions = np.array(list(self.dictionary.keys()), dtype=np.object_)[rdinds]

        pints = pred[tile, rdinds]
        pmass = np.array(
            [
                [
                    self.calcmass(pepinfo[n][0], pepinfo[n][2], pepinfo[n][1], ion)
                    for ion in pions[n]
                ]
                for n in range(pred.shape[0])
            ]
        )

        if rm_fake:
            filt = np.array(
                [self.filter_fake(pepinfo[n], pmass[n], pions[n]) for n in range(len(pepinfo))]
            )
            pints[~filt] = -1

        self.convert_internal_batch(pions, pepinfo)
        sort = np.argsort(pions, axis=1)
        pmass = pmass[tile, sort]
        pints = pints[tile, sort]
        pions = pions[tile, sort]
        return (pmass, pints, pions)
