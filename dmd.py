__version__ = "1.99"
# This is a minor update to the code written by David Sousa, which may be seen in earlier repositories.

import pyscf
import pyscf.mcscf
import pyscf.ao2mo
import numpy as np
import csv

######################################################################################################################
#
# Here system specific parameters are defined as a list of strings.
#

supported_params = [
    "E0",
    "tsFeS",
    "tsext",
    "tpFeS",
    "tsFeFe1",
    "tsFeFe2",
    "tpFeFe",
    "espext",
    "espS",
    "eppS",
    "edp",
    "edxy",
    "edz2",
    "edx2y2",
    "Up",
    "Ud",
    "U",
    "Vs",
    "Vp",
    "K",
    "J",
    "beta",
    "delta",
    "2J",
    "B",
    "J1",
    "J2",
    "J3",
    "J4",
    "J5",
    "b1",
    "b2",
    "b3",
    "b4",
    "b5",
    "d1",
    "d2",
    "d3",
    "d4",
    "d5",
]

# Here we define a dictionary specifying what orbital index maps to what type of localized orbital.
# In that manner, this is really the only system specific part of the code. Just visually inspect the orbitals and fill indices in.
#
# IF THIS DIC IS INCORRECT THEN ALL RESULTS ARE INCORRECT. ENSURE YOU HAVE VISUALLY INSPECTED THE ORDERING OF ORBITALS IN THE ACTIVE SPACE.
#
orb_index = {
    "Fe1_dxy": 18,
    "Fe2_dxy": 19,
    "Fe1_dx2y2": 5,
    "Fe2_dx2y2": 8,
    "Fe1_dxz": 14,
    "Fe2_dxz": 15,
    "Fe1_dyz": 11,
    "Fe2_dyz": 12,
    "Fe1_dz2": 16,
    "Fe2_dz2": 17,
    "Spzt": 13,
    "Spzb": 10,
    "SsigFe1t": 6,
    "SsigFe1b": 4,
    "SsigFe2t": 9,
    "SsigFe2b": 7,
    "Ssigfl": 0,
    "Ssigbl": 1,
    "Ssigfr": 2,
    "Ssigbr": 3,
}

def get_parameter(d1, d2, norb, param, eig, orb_index):
    """Here DM expressions are defined for each of the supported parameters.
    Parameter assume appropriate ordering of orb_index dictionary.

    Returns: s, descriptor value from DM expression"""

    Fe1 = [v for k, v in orb_index.items() if k.startswith("Fe1_")]
    Fe2 = [v for k, v in orb_index.items() if k.startswith("Fe2_")]
    Fe3d = [Fe1, Fe2]

    if eig:
        (dm1a, dm1b) = d1
        (dm2aa, dm2ab, dm2bb) = d2
        dm2ba = dm2ab.transpose((2, 3, 0, 1))  # (iijj) --> (jjii)
    else:
        (dm1a, dm1b) = d1
        (dm2aa, dm2ab, dm2ba, dm2bb) = d2
    s = 0.0
    sd, sp = 0.0, 0.0
    sdp = 0
    st = 0

    ### Here the combinations of density matrix elements for model parameters are defined based on the orbital indices.
    # 0-body
    if param == "E0":
        s = 1.0

    # 1-body

    # Hopping terms
    elif param == "tsFeS":
        pairs = [
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1t"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1b"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2t"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2b"]),
        ]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif (
        param == "tpFeS"
    ):  # Should be cumulative pi-symmetry one electron hopping between Fe-3d-pi orbitals and S-p orbitals
        pairs = [
            (orb_index["Fe1_dxz"], orb_index["Spzt"]),
            (orb_index["Fe1_dyz"], orb_index["Spzb"]),
            (orb_index["Fe2_dxz"], orb_index["Spzt"]),
            (orb_index["Fe2_dyz"], orb_index["Spzb"]),
        ]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif (
        param == "tFeS"
    ):  # Should be cumulative pi-symmetry one electron hopping between Fe-3d-pi orbitals and S-p orbitals
        pairs = [
            (orb_index["Fe1_dxz"], orb_index["Spzt"]),
            (orb_index["Fe1_dyz"], orb_index["Spzb"]),
            (orb_index["Fe2_dxz"], orb_index["Spzt"]),
            (orb_index["Fe2_dyz"], orb_index["Spzb"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1t"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1b"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2t"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2b"]),
        ]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif param == "tFeS_sq":
        pairs = [
            (orb_index["Fe1_dxz"], orb_index["Spzt"]),
            (orb_index["Fe1_dyz"], orb_index["Spzb"]),
            (orb_index["Fe2_dxz"], orb_index["Spzt"]),
            (orb_index["Fe2_dyz"], orb_index["Spzb"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1t"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1b"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2t"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2b"]),
        ]
        for i, j in pairs:  # first hop
            for k, l in pairs:  # second hop
                s += dm2ab[i, j, l, k] + dm2ba[i, j, l, k]
                s += dm2aa[i, j, l, k] + dm2bb[i, j, l, k]

    elif (
        param == "tsFeFe1"
    ):  # One electron hopping directly between Fe-3d orbitals with sigma overlap.
        pairs = [(orb_index["Fe1_dxy"], orb_index["Fe2_dxy"])]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif param == "tsFeFe2":  # One electron hopping directly between Fe-3dz2 orbitals
        pairs = [(orb_index["Fe1_dz2"], orb_index["Fe2_dz2"])]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif param == "tsFeFe":
        pairs = [
            (orb_index["Fe1_dz2"], orb_index["Fe2_dz2"]),
            (orb_index["Fe1_dxy"], orb_index["Fe2_dxy"]),
            (orb_index["Fe1_dx2y2"], orb_index["Fe2_dx2y2"]),
        ]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif param == "tpFeFe":  # One electron hopping directly between Fe-3d orbitals
        pairs = [(orb_index["Fe1_dx2y2"], orb_index["Fe2_dx2y2"])]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    elif param == "tsext":  # One electron hopping directly between Fe-3d orbitals
        pairs = [
            (orb_index["Ssigfl"], orb_index["Fe1_dyz"]),
            (orb_index["Ssigfl"], orb_index["Fe1_dxz"]),
            (orb_index["Ssigbl"], orb_index["Fe1_dyz"]),
            (orb_index["Ssigbl"], orb_index["Fe1_dxz"]),
            (orb_index["Ssigfr"], orb_index["Fe2_dyz"]),
            (orb_index["Ssigfr"], orb_index["Fe2_dxz"]),
            (orb_index["Ssigbr"], orb_index["Fe2_dyz"]),
            (orb_index["Ssigbr"], orb_index["Fe2_dxz"]),
        ]
        for i, j in pairs:
            s += -dm1a[i, j] - dm1a[j, i] - dm1b[i, j] - dm1b[j, i]

    # Orbital Energy terms

    elif (
        param == "espS"
    ):  # Cumulative orbital energy for bridge sulfur p-orbitals (sigma)
        orbs = [
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "eppS":  # Cumulative orbital energy for bridge sulfur p-orbitals (pi)
        orbs = [orb_index["Spzt"], orb_index["Spzb"]]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "eS":  # Cumulative orbital energy for bridge sulfur p-orbitals (pi)
        orbs = [
            orb_index["Spzt"],
            orb_index["Spzb"],
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edp":  # Cumulative orbital energy for Fe-3d-pi orbitals
        orbs = [
            orb_index["Fe1_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe2_dyz"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edxz":  # Cumulative orbital energy for Fe-3d-pi orbitals
        orbs = [orb_index["Fe1_dxz"], orb_index["Fe2_dxz"]]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edyz":  # Cumulative orbital energy for Fe-3d-pi orbitals
        orbs = [orb_index["Fe1_dyz"], orb_index["Fe2_dyz"]]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edxy":  # Cumulative orbital energy for Fe-3dxy orbitals
        orbs = [orb_index["Fe1_dxy"], orb_index["Fe2_dxy"]]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edz2":  # Cumulative orbital energy for Fe-3dz2 orbitals
        orbs = [orb_index["Fe1_dz2"], orb_index["Fe2_dz2"]]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edd":  # Cumulative orbital energy for Fe-3dz2 orbitals
        orbs = [
            orb_index["Fe1_dz2"],
            orb_index["Fe2_dz2"],
            orb_index["Fe1_dx2y2"],
            orb_index["Fe2_dx2y2"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "edx2y2":  # Cumulative orbital energy for Fe-3dx2y2 orbitals
        orbs = [orb_index["Fe1_dx2y2"], orb_index["Fe2_dx2y2"]]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "eD":  # Cumulative orbital energy for Fe-3dx2y2 orbitals
        orbs = [
            orb_index["Fe1_dx2y2"],
            orb_index["Fe2_dx2y2"],
            orb_index["Fe1_dz2"],
            orb_index["Fe2_dz2"],
            orb_index["Fe1_dxy"],
            orb_index["Fe2_dxy"],
            orb_index["Fe1_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe2_dyz"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "espext":  # Cumulative orbital energy for Fe-3dx2y2 orbitals
        orbs = [
            orb_index["Ssigfl"],
            orb_index["Ssigbl"],
            orb_index["Ssigfr"],
            orb_index["Ssigbr"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "dSs":
        for i in [orb_index["Fe1_dx2y2"], orb_index["Fe2_dx2y2"]]:
            s += dm1a[i, i] + dm1b[i, i]
        for j in [
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]:
            s -= dm1a[j, j] + dm1b[j, j]

    elif param == "dSp":
        for i in [
            orb_index["Fe1_dxz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dyz"],
        ]:
            s += dm1a[i, i] + dm1b[i, i]
        for j in [orb_index["Spzt"], orb_index["Spzb"]]:
            s -= dm1a[j, j] + dm1b[j, j]

    elif param == "dFes":
        for i in [orb_index["Fe1_dxy"], orb_index["Fe1_dz2"]]:
            s += dm1a[i, i] + dm1b[i, i]
        for j in [orb_index["Fe2_dxy"], orb_index["Fe2_dz2"]]:
            s -= dm1a[j, j] + dm1b[j, j]

    elif param == "dFep":
        for i in [
            orb_index["Fe1_dx2y2"],
        ]:
            s += dm1a[i, i] + dm1b[i, i]
        for j in [
            orb_index["Fe2_dx2y2"],
        ]:
            s -= dm1a[j, j] + dm1b[j, j]

    elif param == "dFe":
        for i in [orb_index["Fe1_dxy"], orb_index["Fe1_dz2"], orb_index["Fe1_dx2y2"]]:
            s += dm1a[i, i] + dm1b[i, i]
        for j in [orb_index["Fe2_dxy"], orb_index["Fe2_dz2"], orb_index["Fe2_dx2y2"]]:
            s -= dm1a[j, j] + dm1b[j, j]

    # 2-body

    # Coulomb terms
    elif param == "Up":  # Coulomb repulsion (onsite) for sulfur bridge p-orbitals
        orbs = [
            orb_index["Spzt"],
            orb_index["Spzb"],
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]
        for i in orbs:
            s += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )

    elif param == "Ud":  # Coulomb repulsion (onsite) for Fe-3d orbitals
        orbs = [
            orb_index["Fe1_dxy"],
            orb_index["Fe2_dxy"],
            orb_index["Fe1_dx2y2"],
            orb_index["Fe2_dx2y2"],
            orb_index["Fe1_dz2"],
            orb_index["Fe2_dz2"],
            orb_index["Fe1_dxz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dyz"],
        ]
        for i in orbs:
            s += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )

    elif param == "Ud-Up":  # Coulomb repulsion (onsite) for Fe-3d orbitals
        orbs = [
            orb_index["Fe1_dxy"],
            orb_index["Fe2_dxy"],
            orb_index["Fe1_dx2y2"],
            orb_index["Fe2_dx2y2"],
            orb_index["Fe1_dz2"],
            orb_index["Fe2_dz2"],
            orb_index["Fe1_dxz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dyz"],
        ]
        for i in orbs:
            sd += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )

        orbs = [
            orb_index["Spzt"],
            orb_index["Spzb"],
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]
        for i in orbs:
            sp += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )
        sdp = sd - sp
        print(f"sdp is :{sdp}\n")
        s = sdp

    elif param == "Ud+Up":  # Coulomb repulsion (onsite) for Fe-3d orbitals
        orbs = [
            orb_index["Fe1_dxy"],
            orb_index["Fe2_dxy"],
            orb_index["Fe1_dx2y2"],
            orb_index["Fe2_dx2y2"],
            orb_index["Fe1_dz2"],
            orb_index["Fe2_dz2"],
            orb_index["Fe1_dxz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dyz"],
        ]
        for i in orbs:
            sd += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )

        orbs = [
            orb_index["Spzt"],
            orb_index["Spzb"],
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]
        for i in orbs:
            sp += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )
        s = (sd + sp) / 2

    elif param == "Ut":  # Coulomb repulsion (onsite) for Fe-3d orbitals
        orbs = [
            orb_index["Fe1_dxy"],
            orb_index["Fe2_dxy"],
            orb_index["Fe1_dx2y2"],
            orb_index["Fe2_dx2y2"],
            orb_index["Fe1_dz2"],
            orb_index["Fe2_dz2"],
            orb_index["Fe1_dxz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dyz"],
            orb_index["Spzt"],
            orb_index["Spzb"],
            orb_index["SsigFe1t"],
            orb_index["SsigFe1b"],
            orb_index["SsigFe2t"],
            orb_index["SsigFe2b"],
        ]
        for i in orbs:
            s += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )

    elif param == "U":  # Total coulomb repulsion onsite
        for i in range(norb):
            s += (
                dm2aa[i, i, i, i]
                + dm2ab[i, i, i, i]
                + dm2ba[i, i, i, i]
                + dm2bb[i, i, i, i]
            )

    elif param == "Vs":  # Inter-site coulomb repulsion (sigma symmetry interactions)
        pairs = [
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1t"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1b"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2t"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2b"]),
        ]
        for i, j in pairs:
            s += (
                dm2aa[i, i, j, j]
                + dm2ba[i, i, j, j]
                + dm2ab[i, i, j, j]
                + dm2bb[i, i, j, j]
            )  # + etc. d2[j,j,i,i]

    elif param == "Vs_corr":
        pairs = [
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1t"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1b"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2t"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2b"]),
        ]
        for i, j in pairs:
            ni = dm1a[i, i] + dm1b[i, i]
            nj = dm1a[j, j] + dm1b[j, j]
            nij = (
                dm2aa[i, i, j, j]
                + dm2ba[i, i, j, j]
                + dm2ab[i, i, j, j]
                + dm2bb[i, i, j, j]
            )
            s += nij - ni * nj

    elif param == "Vp":  # Inter-site coulomb repulsion (pi symmetry interactions)
        pairs = [
            (orb_index["Fe1_dxz"], orb_index["Spzt"]),
            (orb_index["Fe1_dyz"], orb_index["Spzb"]),
            (orb_index["Fe2_dxz"], orb_index["Spzt"]),
            (orb_index["Fe2_dyz"], orb_index["Spzb"]),
        ]
        for i, j in pairs:
            s += (
                dm2aa[i, i, j, j]
                + dm2ba[i, i, j, j]
                + dm2ab[i, i, j, j]
                + dm2bb[i, i, j, j]
            )  # + etc. d2[j,j,i,i]

    elif param == "Vp_edp":  # Inter-site coulomb repulsion (pi symmetry interactions)
        pairs = [
            (orb_index["Fe1_dxz"], orb_index["Spzt"]),
            (orb_index["Fe1_dyz"], orb_index["Spzb"]),
            (orb_index["Fe2_dxz"], orb_index["Spzt"]),
            (orb_index["Fe2_dyz"], orb_index["Spzb"]),
        ]
        for i, j in pairs:
            s += (
                dm2aa[i, i, j, j]
                + dm2ba[i, i, j, j]
                + dm2ab[i, i, j, j]
                + dm2bb[i, i, j, j]
            )  # + etc. d2[j,j,i,i]
        orbs = [
            orb_index["Fe1_dxz"],
            orb_index["Fe1_dyz"],
            orb_index["Fe2_dxz"],
            orb_index["Fe2_dyz"],
        ]
        for i in orbs:
            s += dm1a[i, i] + dm1b[i, i]

    elif param == "Vt":  # Inter-site coulomb repulsion (pi symmetry interactions)
        pairs = [
            (orb_index["Fe1_dxz"], orb_index["Spzt"]),
            (orb_index["Fe1_dyz"], orb_index["Spzb"]),
            (orb_index["Fe2_dxz"], orb_index["Spzt"]),
            (orb_index["Fe2_dyz"], orb_index["Spzb"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1t"]),
            (orb_index["Fe1_dx2y2"], orb_index["SsigFe1b"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2t"]),
            (orb_index["Fe2_dx2y2"], orb_index["SsigFe2b"]),
        ]
        for i, j in pairs:
            s += (
                dm2aa[i, i, j, j]
                + dm2ba[i, i, j, j]
                + dm2ab[i, i, j, j]
                + dm2bb[i, i, j, j]
            )  # + etc. d2[j,j,i,i]

    # mixed terms
    elif param == "K":
        # only intraatomic exchange
        for atom in Fe3d:
            for a in range(len(atom)):
                i = atom[a]
                for b in range(a + 1, len(atom)):
                    j = atom[b]
                    s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
                    s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])

    elif param == "J":
        for i in Fe3d[0]:
            for j in Fe3d[1]:
                s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
                s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
    elif param == "2J":
        for i in Fe3d[0]:
            for j in Fe3d[1]:
                s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
                s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
        s *= 2.0

    elif param == "beta":
        for i, j in zip(Fe3d[0], Fe3d[1]):
            s += dm1a[i, j] + dm1a[j, i] + dm1b[i, j] + dm1b[j, i]
    elif param == "B":
        from pyscf.mcscf.addons import get_spin_square

        casdm1 = dm1a + dm1b
        casdm2 = dm2aa + dm2ab + dm2ba + dm2bb
        spin = np.sqrt(get_spin_square(casdm1, casdm2) + 0.25) - 0.5
        s = spin + 0.5

    # terms for Sandeep's low-energy model, these are loaded based on order of parameters in Fe3d list
    elif param == "delta":
        for i, j in zip(Fe3d[0], Fe3d[1]):
            s += dm1a[i, i] + dm1b[i, i] + dm1a[j, j] + dm1b[j, j]
    elif param == "J1":
        i, j = Fe3d[0][0], Fe3d[1][0]
        s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
        s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
    elif param == "J2":
        i, j = Fe3d[0][1], Fe3d[1][1]
        s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
        s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
    elif param == "J3":
        i, j = Fe3d[0][2], Fe3d[1][2]
        s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
        s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
    elif param == "J4":
        i, j = Fe3d[0][3], Fe3d[1][3]
        s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
        s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
    elif param == "J5":
        i, j = Fe3d[0][4], Fe3d[1][4]
        s += -0.5 * (dm2ab[i, j, j, i] + dm2ba[i, j, j, i])
        s += 0.25 * (dm1a[i, i] - dm1b[i, i]) * (dm1a[j, j] - dm1b[j, j])
    elif param == "b1":
        i, j = Fe3d[0][0], Fe3d[1][0]
        s += dm1a[i, j] + dm1a[j, i] + dm1b[i, j] + dm1b[j, i]
    elif param == "b2":
        i, j = Fe3d[0][1], Fe3d[1][1]
        s += dm1a[i, j] + dm1a[j, i] + dm1b[i, j] + dm1b[j, i]
    elif param == "b3":
        i, j = Fe3d[0][2], Fe3d[1][3]
        s += dm1a[i, j] + dm1a[j, i] + dm1b[i, j] + dm1b[j, i]
    elif param == "b4":
        i, j = Fe3d[0][3], Fe3d[1][3]
        s += dm1a[i, j] + dm1a[j, i] + dm1b[i, j] + dm1b[j, i]
    elif param == "b5":
        i, j = Fe3d[0][4], Fe3d[1][4]
        s += dm1a[i, j] + dm1a[j, i] + dm1b[i, j] + dm1b[j, i]
    elif param == "d1":
        i, j = Fe3d[0][0], Fe3d[1][0]
        s += dm1a[i, i] + dm1b[i, i] + dm1a[j, j] + dm1b[j, j]
    elif param == "d2":
        i, j = Fe3d[0][1], Fe3d[1][1]
        s += dm1a[i, i] + dm1b[i, i] + dm1a[j, j] + dm1b[j, j]
    elif param == "d3":
        i, j = Fe3d[0][2], Fe3d[1][2]
        s += dm1a[i, i] + dm1b[i, i] + dm1a[j, j] + dm1b[j, j]
    elif param == "d4":
        i, j = Fe3d[0][3], Fe3d[1][3]
        s += dm1a[i, i] + dm1b[i, i] + dm1a[j, j] + dm1b[j, j]
    elif param == "d5":
        i, j = Fe3d[0][4], Fe3d[1][4]
        s += dm1a[i, i] + dm1b[i, i] + dm1a[j, j] + dm1b[j, j]
    else:
        s = 0.0
    return s


####################################################################################################################

ha2ev = 27.211399  # conversion from Hartree to electron-volt
ha2cm = 219474.63  # conversion from Hartree to cm^-1

####################################################################################################################
#
# Utility functions & Output Printing Functions
#


def load_state(state, norb, nelec, nroots, inputdir, inputname):
    """Loads mol and mf object from converged KS-DFT alongside a CASCI or DMRG-CI result.
    Returns: mol, mf, mc as PySCF mol, mf, and cas objects respectively."""
    # Load SCF result
    try:
        mol, mf_dict = pyscf.scf.chkfile.load_scf(f"{inputdir}/mf_{state}.hdf5")
    except FileNotFoundError:
        mol, mf_dict = pyscf.scf.chkfile.load_scf(f"{inputdir}/mf_{state}.chk")
    mf = pyscf.scf.RHF(mol)
    mf.__dict__.update(mf_dict)

    # Load CASCI result
    mc = pyscf.mcscf.CASCI(mf, norb, nelec)

    mc.natorb = False
    mc.canonicalization = False
    mc.sorting_mo_energy = False
    mc.fcisolver.nroots = nroots

    mc_dict = pyscf.lib.chkfile.load(f"{inputdir}/mc_{state}.hdf5", "ci")
    mc.__dict__.update(mc_dict)

    return mol, mf, mc

def filter_points(Hij, A, trace, nelec, tr_tol, le_window):
    """This function is responsible for applying the low-energy filter over the ab initio energies prior to fitting."""
    npts = len(Hij)
    Emin = min(Hij)
    exclude = []
    for i in range(npts):
        erel = (Hij[i] - Emin) * ha2ev
        if abs(trace[i] - nelec) / nelec > tr_tol or not (
            le_window[0] <= erel <= le_window[1]
        ):
            exclude.append(i)

    HIJ = np.array([Hij[i] for i in range(npts) if i not in exclude])
    DATA = np.array([A[i] for i in range(npts) if i not in exclude])
    TRACE = np.array([trace[i] for i in range(npts) if i not in exclude])

    return HIJ, DATA, TRACE

def r2(x, y):
    import warnings

    warnings.filterwarnings("ignore")  # ignore division by zero
    zx = (x - np.mean(x)) / np.std(x, ddof=1)
    zy = (y - np.mean(y)) / np.std(y, ddof=1)
    r = np.sum(zx * zy) / (len(x) - 1)
    return r**2

def test_correlations(DATA, params_list, nparams):
    rows = []
    pprint(f"Correlation between parameters:", outfile, verbose, skip=True)
    for x in range(nparams - 1):
        for y in range(x + 1, nparams):
            r2coeff = r2(DATA[:, x], DATA[:, y])
            pprint(
                f"        {params_list[x]:3s} vs. {params_list[y]:3s} : R^2 = {r2coeff:.6f}",
                outfile,
                verbose,
            )
            rows.append(
                {"Param1": params_list[x], "Param2": params_list[y], "R2": r2coeff}
            )
    return rows

def fix_model(HIJ, DATA, params_list, fixed_pnames, fixed_p):
    """Remove fixed parameters from the DATA table."""
    fixed_pindex = [params_list.index(p) for p in fixed_pnames]
    fixed_cols = np.transpose([DATA[:, n] for n in fixed_pindex])
    DATAfix = np.delete(DATA, fixed_pindex, axis=1)  # delete fixed parameter columns
    HIJfix = HIJ - np.dot(fixed_cols, fixed_p)
    return HIJfix, DATAfix, fixed_pindex

# Printing & Parsing
def print_header(INP, params_list, SIZE, outfile):
    pprint("Density Matrix Downfolding from CASCI/DMRG", outfile, verbose)
    pprint(f"              Version {__version__}", outfile, verbose)
    pprint("     Written by David W.O. de Sousa; 2026 modifications by Wyatt Gibbs", outfile, verbose)
    pprint("The Pennsylvania State University, 2023-2026", outfile, verbose)
    pprint("Program Parameters", outfile, verbose, uline=True, skip=True)
    pprint(
        f"Number of orbitals in active space:          {INP['norb']}", outfile, verbose
    )
    pprint(
        f"Scanned spin states:                         {INP['nspin']}", outfile, verbose
    )
    pprint(
        f"Number of eigenstates per spin state:        {INP['nroots']}",
        outfile,
        verbose,
    )
    pprint(
        f"Number of non-eigenstates per eigenstate:    {INP['nsamples']}",
        outfile,
        verbose,
    )
    pprint(
        f"Standard deviation of CI coeffs:             {INP['var']}", outfile, verbose
    )
    pprint(f"Total number of points:                      {SIZE}", outfile, verbose)
    pprint(
        f"Tolerance factor of descriptor assessment:   {INP['tr_tol'] * 100:.1f}%",
        outfile,
        verbose,
    )
    pprint(
        f"Low-energy space energy window:              {INP['le_window'][0]:.3f} - {INP['le_window'][1]:.3f} eV",
        outfile,
        verbose,
        skip=True,
    )
    pprint(
        f"Parameters in the effective model:           {params_list}", outfile, verbose
    )
    if INP["inputdir"] != "." or INP["inputname"] != "" or INP["outputdir"] != ".":
        pprint("I/O Parameters", outfile, verbose, uline=True, skip=True)
        if INP["inputdir"] != ".":
            pprint(
                f"Read inputs from directory:                  {INP['inputdir']}",
                outfile,
                verbose,
            )
        if INP["inputname"] != "":
            pprint(
                f"Suffix for input filenames:                  {INP['inputname']}",
                outfile,
                verbose,
            )
        if INP["outputdir"] != ".":
            pprint(
                f"Write outputs to directory:                  {INP['outputdir']}",
                outfile,
                verbose,
                skip=True,
            )

def print_mem(mem, outfile, verbose):
    if mem < 1000:
        pprint(f"Estimated memory required for 2-DMs: {mem} bytes", outfile, verbose)
    else:
        mem /= 1024.0
        if mem < 1000:
            pprint(
                f"Estimated memory required for 2-DMs: {mem:.1f} KB", outfile, verbose
            )
        else:
            mem /= 1024.0
            if mem < 1000:
                pprint(
                    f"Estimated memory required for 2-DMs: {mem:.1f} MB",
                    outfile,
                    verbose,
                )
            else:
                mem /= 1024.0
                pprint(
                    f"Estimated memory required for 2-DMs: {mem:.1f} GB",
                    outfile,
                    verbose,
                )

def pprint(text, outfile, verbose, margin=1, uline=False, skip=False):
    s = " "
    l = "="
    if skip:
        _pprint("", outfile, verbose)
    _pprint(s * margin + text, outfile, verbose)
    if uline:
        _pprint(s * margin + l * len(text), outfile, verbose)

def _pprint(text, outfile, verbose=True):
    if verbose:
        print(text)
    outfile.write(text + "\n")

def getLine(source, string, pos=0, none=True, comments=True):
    """Get the line index of the ($pos+1)-th
    occurrence of $string in $source."""
    count = 0
    for index in range(len(source)):
        if string in source[index]:
            if source[index][0] == "#":
                continue  # Ignore comments
            if pos == count:
                return index
            count += 1
    if none:
        return None
    else:
        raise ValueError(f"string {string} not found.")

def truefalse(s):
    return s.lower() in ("yes", "true", "t", "y", "1")

def parse(lines, string, default="", vtype="str", req=False):
    n = getLine(lines, string)
    if n is not None:
        line = lines[n].replace(" ", "")  # remove spaces
        line = line.split("#", 1)[0]  # remove comments
        result = line.split("=")[1]
    else:
        if not req:
            result = default
        else:
            print(f" ERROR. Variable {string} is required.")
            exit(1)

    if vtype == "str":
        return result.replace("'", "").replace('"', "")
    elif vtype == "int":
        return int(result)
    elif vtype == "bool":
        return truefalse(result)
    elif vtype == "float":
        return float(result)
    elif vtype == "afloat":
        return list(map(float, result.split(",")))
    elif vtype == "aint":
        return list(map(int, result.split(",")))
    else:
        raise TypeError(f"Wrong type: '{vtype}'.")

def parse_input(inputfile):
    global supported_params
    f = open(inputfile, "r").read().split("\n")
    INPUTVARS = {}
    # Required variables
    INPUTVARS["params"] = parse(f, "params", req=True)
    INPUTVARS["norb"] = parse(f, "norb", req=True, vtype="int")
    INPUTVARS["nroots"] = parse(f, "nroots", req=True, vtype="int")
    #
    INPUTVARS["nspin"] = parse(f, "nspin", default="0", vtype="aint")
    INPUTVARS["nelec"] = parse(f, "nelec", default=INPUTVARS["norb"], vtype="int")
    INPUTVARS["nsamples"] = parse(f, "nsamples", default=0, vtype="int")
    INPUTVARS["var"] = parse(f, "var", default="1.0", vtype="afloat")
    INPUTVARS["tr_tol"] = parse(f, "tr_tol", default=0.02, vtype="float")
    #
    INPUTVARS["save"] = parse(f, "save", default="false", vtype="bool")
    INPUTVARS["cross"] = parse(f, "cross", default="false", vtype="bool")
    INPUTVARS["verbose"] = parse(f, "verbose", default="false", vtype="bool")
    INPUTVARS["debug"] = parse(f, "debug", default="false", vtype="bool")
    INPUTVARS["textbox"] = parse(f, "textbox", default="false", vtype="bool")
    INPUTVARS["dmrg"] = parse(f, "dmrg", default="false", vtype="bool")
    INPUTVARS["dmread"] = parse(f, "dmread", default="false", vtype="bool")
    #
    INPUTVARS["fixed_pnames"] = parse(f, "fixed_pnames")
    INPUTVARS["fixed_p"] = parse(f, "fixed_pvalues", default="nan", vtype="afloat")
    lew = parse(f, "le_window", default="1.0", vtype="afloat")
    INPUTVARS["le_window"] = [0.0, lew[0]] if len(lew) == 1 else [lew[0], lew[1]]
    INPUTVARS["rel"] = parse(f, "rel", default="false", vtype="bool")
    INPUTVARS["unit"] = parse(f, "unit", default="au")
    #
    INPUTVARS["inputdir"] = parse(f, "inputdir", default=".")
    INPUTVARS["inputname"] = parse(f, "inputname", default="")
    INPUTVARS["outputdir"] = parse(f, "outputdir", default=".")

    params_list = INPUTVARS["params"].split(",")
    for p in params_list:
        if p not in supported_params:
            print(f"ERROR. Parameter {p} not supported.")
            exit(1)

    return INPUTVARS, params_list

####################################################################################################################
#
# Non-Eigenstate DMD functions
#
# These functions are unchanged from the non-eigenstate paper. These are not used in the presently supported paper.
#

def gen_noneigs(ci0, nsamples=10, var=[1.0], debug=False, outputdir=".", ispin=0):
    """Documentation string"""
    size = ci0.shape
    noneigs = np.zeros((nsamples, *size))
    # Method 1: array of different values
    if var[0] != 0 and var[0] != 10:
        nvar = len(var)
        npts = nsamples // nvar
        extra = 0
        for v in range(nvar):
            if v == nvar - 1:
                extra = nsamples % nvar
            for n in range(npts + extra):
                noneigs[v * npts + n] = noneig(var[v], size, ci0)

    # Method 3: random var in a range
    # To flag this method the first element of the var array should be 10.
    # The following values are the variances for each spin
    elif var[0] == 10:
        # Check errors
        try:
            vi = var[ispin + 1]
        except IndexError:
            print(
                " ERROR. When var[0] = 10 there must be `nspin` var elements afterwards."
            )
            exit(1)
        for i in range(nsamples):
            noneigs[i] = noneig(vi, size, ci0)

    # Method 2: random var in a range
    # To flag this method the first element of the var array should be zero.
    # The following two are the lower and upper limits of the range of variances.
    # Then the variance is chosen randomly from this range for each sample point.
    else:
        # Check for input errors
        if len(var) < 3:
            print(
                " ERROR. When var[0] = 0 the next two elements (lowerlimit, upperlimit) are required."
            )
            exit(1)
        if var[1] > var[2]:
            print(
                " ERROR. var[1] (lowerlimit) should be less than var[2] (upperlimit)."
            )
            exit(1)
        vi = np.random.uniform(var[1], var[2], nsamples)
        for i in range(nsamples):
            noneigs[i] = noneig(vi[i], size, ci0)

    if debug:
        for i in range(nsamples):
            np.savetxt(
                f"{outputdir}/{outname}_neig_{ispin}{i}.dat",
                noneigs[i],
                delimiter=" ",
                fmt="%16.10f",
            )  # DEBUG

    return noneigs

def noneig(v, size, ci0):
    R = np.random.normal(0, v, size)
    cimod = ci0 + R  # additive variation
    cimod = cimod / np.sqrt(np.square(cimod).sum())  # renormalize ci vector
    return cimod

def _noneig_energy(mol, mf, mc, ci0):
    """Documentation string"""
    dm1, dm2 = pyscf.mcscf.addons.make_rdm12(mc, mo_coeff=mc.mo_coeff, ci=ci0)
    h1e = mf.get_hcore()
    eri = mol.intor("int2e", aosym="s1")
    E = (
        np.einsum("ij,ji", h1e, dm1)
        + 0.5 * np.einsum("ijkl,ijkl", eri, dm2)
        + mol.energy_nuc()
    )
    return E

def noneig_energy(mc, ci0):
    """Returns the energy of a CI state."""
    dm1, dm2 = mc.fcisolver.make_rdm12(ci0, mc.ncas, mc.nelecas)  # MO basis
    h1_eff, h0 = mc.get_h1eff()
    h2_eff = mc.get_h2eff()
    h2_eff = pyscf.ao2mo.restore(1, h2_eff, mc.ncas)  # h2_eff is now 4-D
    E = h0 + h1_eff.ravel().dot(dm1.ravel()) + 0.5 * h2_eff.ravel().dot(dm2.ravel())
    return E

def get_descriptors_noneig(mc, noneigs, params_list, nparams, energies, spin, cross):
    """Documentation string"""
    nsamples = len(energies)
    nsamples2 = nsamples * nsamples if cross else nsamples
    Hij = np.zeros(nsamples2)
    A = np.zeros((nsamples2, nparams))
    trace = np.zeros(nsamples2)
    x = 0
    for i in range(nsamples):
        for j in range(nsamples):
            if i == j:
                Hij[x] = energies[i]
            else:
                if not cross:
                    continue
                Hij[x] = cross_energy(mc, noneigs[i], noneigs[j])

            # nelec = ((mc.nelecas+2*spin)//2, (mc.nelecas-2*spin)//2)
            d1, d2 = mc.fcisolver.trans_rdm12s(
                noneigs[i], noneigs[j], norb=mc.ncas, nelec=mc.nelecas
            )

            for p in range(nparams):
                A[x, p] = get_parameter(d1, d2, mc.ncas, params_list[p], eig=False)

            trace[x] = np.trace(d1[0]) + np.trace(d1[1])

            x += 1

    return Hij, A, trace

def cross_energy(mc, ci_i, ci_j):
    """Returns the hamiltonian element <Phi_i H Phi_j>."""
    tdm1, tdm2 = mc.fcisolver.trans_rdm12(ci_i, ci_j, mc.ncas, mc.nelecas)
    ovlp = ci_i.ravel().dot(ci_j.ravel())
    h1_eff, h0 = mc.get_h1eff()
    h2_eff = mc.get_h2eff()
    h2_eff = pyscf.ao2mo.restore(1, h2_eff, mc.ncas)  # h2_eff is now 4-D
    return (
        (h0 * ovlp)
        + h1_eff.ravel().dot(tdm1.ravel())
        + (0.5 * h2_eff.ravel().dot(tdm2.ravel()))
    )

####################################################################################################################
#
# Eigenstate DMD functions
#


def get_descriptors_eig(
    mc, nroots, params_list, nparams, spin, dmread, inputdir, inputname, orb_index
):
    """This function is responsible for parsing the DMs and building the descriptor matrix A."""
    A = np.zeros((nroots, nparams))
    trace = np.zeros(nroots)
    ncas = mc.ncas
    nelec = mc.nelecas  # ((nelec+2*spin)//2, (nelec-2*spin)//2)

    if dmread:
        # DM format
        # DM1 = [ nroots, alpha/beta, p, q]
        # DM2 = [ nroots, aa/ab/bb,   p, q, r, s]
        DM1 = np.fromfile(f"{inputdir}/dm1_S{spin}{inputname}.dat")
        DM2 = np.fromfile(f"{inputdir}/dm2_S{spin}{inputname}.dat")
        total_nroots = len(DM1) // ncas // ncas // 2
        DM1 = DM1.reshape((total_nroots, 2, ncas, ncas))
        DM2 = DM2.reshape((total_nroots, 3, ncas, ncas, ncas, ncas))

    for i in range(nroots):
        if dmread:
            d1 = DM1[i]
            d2 = DM2[i]
        else:
            d1, d2 = mc.fcisolver.make_rdm12s(mc.ci[i], norb=ncas, nelec=nelec)
        eig = True
        for p in range(nparams):
            A[i, p] = get_parameter(d1, d2, ncas, params_list[p], eig, orb_index)

        trace[i] = np.trace(d1[0]) + np.trace(d1[1])

    return mc.e_tot[:nroots], A, trace


####################################################################################################################
#
# Core DMD functions
#


def DMD_fit_fixp(Hij, A, fixed_p, fixed_pindex):
    """This function performs the linear fitting assuming fixed parameters."""
    P = np.linalg.lstsq(A, Hij, rcond=None)
    sol = P[0]
    fixed = sorted(list(zip(fixed_pindex, fixed_p)))
    for i in range(len(fixed)):
        sol = np.insert(sol, fixed[i][0], fixed[i][1])
    return (sol, P[1], P[2], P[3])


def DMD_fit(Hij, A):
    """This function performs the linear fitting."""
    P = np.linalg.lstsq(A, Hij, rcond=None)
    return P


def DMD_results(
    Hij,
    A,
    sol,
    params_list,
    nparams,
    outfile,
    outname,
    textbox,
    unit,
    rel,
    dmrg,
    fixed_pnames,
    outputdir,
):
    """This function takes the DMD fit and other data to construct some output results and print statements."""
    global ha2ev, ha2cm

    # Units treatment
    if unit.lower() in ["au", "ha", "hartree"]:
        unitname = "Ha"
        factor = 1.0
        d = 4
    elif unit.lower() == "ev":
        unitname = "eV"
        factor = ha2ev
        d = 2
    elif unit.lower() == "cm":
        unitname = "cm^-1"
        factor = ha2cm
        d = 1
    else:
        unitname = "Ha"
        factor = 1.0
        pprint(
            f"WARNING: energy unit {unit} not recognized. Using atomic units instead",
            outfile,
            verbose,
        )
        d = 4

    # Statistical treatment
    dE = Hij - A @ sol[0]
    dE_max = max(dE)
    dE_rms = np.sqrt(np.square(dE).sum() / len(dE))
    # Calculate R² only if correct data rank
    fit_ok = (
        sol[2] >= nparams
        and fixed_pnames == ""
        or sol[2] >= nparams - len(fixed_pnames)
    )
    if fit_ok:
        [R2] = 1 - sol[1] / (Hij.size * Hij.var())

    # Print results
    pprint("DMD Results", outfile, verbose, uline=True, skip=True)
    pprint(f"{params_list}  = {sol[0] * factor} {unitname}", outfile, verbose)
    pprint(f"residue = {sol[1] * factor} {unitname}", outfile, verbose, skip=True)
    pprint(f"dE_max  = {dE_max * factor} {unitname}", outfile, verbose)
    pprint(f"dE_rms  = {dE_rms * factor} {unitname}", outfile, verbose)
    if fit_ok:
        pprint(f"R^2     = {R2}", outfile, verbose)
    else:
        pprint(
            f"WARNING: possible redundancy in fit data. rank ={sol[2]} but fit has {nparams} parameters.",
            outfile,
            verbose,
        )

    # Write parameters and fit metrics to CSV
    csv_path = os.path.join(outputdir, f"{outname}_parameters.csv")
    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Parameter", f"Value ({unitname})", "Fixed"])
        for i in range(len(params_list)):
            is_fixed = "yes" if params_list[i] in fixed_pnames else ""
            writer.writerow([params_list[i], f"{sol[0][i] * factor:.{d}f}", is_fixed])
        writer.writerow([])
        writer.writerow(["Metric", f"Value ({unitname})", ""])
        writer.writerow(["dE_max", f"{dE_max * factor:.{d}f}", ""])
        writer.writerow(["dE_rms", f"{dE_rms * factor:.{d}f}", ""])
        if fit_ok:
            writer.writerow(["R^2", f"{R2:.6f}", ""])


####################################################################################################################
#
# Main DMD program
#


if __name__ == "__main__":
    # Load program input
    import sys
    import os
    import time

    t = time.time()

    # Handle command line input and check for .dmd input
    if len(sys.argv) < 2:
        print(" ERROR. Input file not specified.")
        exit(1)

    inputfile = sys.argv[1]
    if not os.path.isfile(inputfile):
        print(" ERROR. Input file does not exist.")
        exit(1)

    # Parse the input file and assign key variables
    INP, params_list = parse_input(inputfile)
    norb = INP["norb"]
    nelec = INP["nelec"]
    nroots = INP["nroots"]
    nspin = INP["nspin"]
    nsamples = INP["nsamples"]
    nparams = len(params_list)
    nsamples2 = nsamples * nsamples if INP["cross"] else nsamples
    SIZE = len(nspin) * (nroots * (1 + nsamples2))

    # Create output
    if not os.path.exists(INP["outputdir"]):
        os.makedirs(INP["outputdir"])
    outname = os.path.splitext(os.path.basename(inputfile))[0]
    outfile = open(INP["outputdir"] + "/" + outname + ".out", "w")
    verbose = INP["verbose"]

    # Start printing output
    print_header(INP, params_list, SIZE, outfile)
    pprint("Load Data", outfile, verbose, uline=True, skip=True)

    HIJ = np.zeros(SIZE)  # this array contains the matrix elements H_ij
    DATA = np.zeros(
        (SIZE, nparams)
    )  # this array contains all the DM parameter data i.e. the descriptors
    TRACE = np.zeros(SIZE)

    idx1 = 0
    ispin = 0
    spin_ranges = []
    all_diagnose_rows = []

    # Here we require spin specific 1- and 2-RDMs so input for this is loaded for each spin
    for spin in nspin:
        spin_start = idx1
        pprint(
            f"Loading calculation files for spin = {spin}...",
            outfile,
            verbose,
            skip=spin != 0,
        )
        mol, mf, mc = load_state(
            f"S{spin}", norb, nelec, nroots, INP["inputdir"], INP["inputname"]
        )
        # Estimate maximum memory usage
        if not INP["dmread"]:
            if idx1 == 0:
                mem = 8 * mf.mo_coeff.shape[0] ** 4
                print_mem(mem, outfile, verbose)
                mem_mb = int(mem / (1024.0) ** 2)
                mem_mb = 100 * int(np.ceil(mem_mb / 100))  # round up
            if mem_mb > 4000:
                mol.max_memory = mem_mb
                mf.max_memory = mem_mb
                mc.max_memory = mem_mb

        if not INP["dmread"]:
            pprint("Generating descriptors...", outfile, verbose)
        else:
            pprint("Reading descriptors from file...", outfile, verbose)

        # Main function, grabs the descriptors for each parameter and constructs matrices for fitting
        Hij, A, trace = get_descriptors_eig(
            mc,
            nroots,
            params_list,
            nparams,
            spin,
            INP["dmread"],
            INP["inputdir"],
            INP["inputname"],
            orb_index,
        )
        idx2 = idx1 + nroots

        HIJ[idx1:idx2] = Hij
        DATA[idx1:idx2] = A
        TRACE[idx1:idx2] = trace

        idx1 = idx2
        spin_ranges.append((spin, spin_start, idx1))

        # Non-eigenstate DMD route
        if nsamples > 0:
            if INP["dmread"]:
                print(" ERROR. Non-eigenstate sampling not supported for DM read mode.")
                exit(1)

            for iroot in range(nroots):
                print(" noneig ", iroot)
                noneigs = gen_noneigs(
                    mc.ci[iroot],
                    nsamples,
                    INP["var"],
                    INP["debug"],
                    INP["outputdir"],
                    ispin,
                )
                energies = np.zeros(nsamples)

                for sample in range(nsamples):
                    print(" energy ", sample)
                    energies[sample] = noneig_energy(mc, noneigs[sample])

                Hij, A, trace = get_descriptors_noneig(
                    mc, noneigs, params_list, nparams, energies, spin, INP["cross"]
                )
                idx2 = idx1 + nsamples2

                HIJ[idx1:idx2] = Hij
                DATA[idx1:idx2] = A
                TRACE[idx1:idx2] = trace
                idx1 = idx2
        ispin += 1

    # Makes the energies for fitting relative
    if INP["rel"]:
        HIJ = HIJ - min(HIJ)

    # Assess descriptors
    pprint("Assess Data", outfile, verbose, uline=True, skip=True)
    pprint("Assessing descriptors...", outfile, verbose)
    Emin_all = min(HIJ)

    # Apply the low energy window, removing points above it for fitting
    HIJ, DATA, TRACE = filter_points(
        HIJ, DATA, TRACE, nelec, INP["tr_tol"], INP["le_window"]
    )
    pprint(f"Points rettained after assessment : {len(HIJ)}", outfile, verbose)

    # Write out the parameter v. parameter correlations and save to CSV
    corr_rows = test_correlations(DATA, params_list, nparams)
    corr_csv = os.path.join(INP["outputdir"], f"{outname}_correlations.csv")
    with open(corr_csv, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["Param1", "Param2", "R2"])
        writer.writeheader()
        writer.writerows(corr_rows)

    # Save the filtered descriptors (HIJ is always written below; DATA only when save=True)
    if INP["save"]:
        np.savetxt(
            f"{INP['outputdir']}/{outname}_DATA_filtered.dat",
            DATA,
            delimiter=" ",
            fmt="%16.10f",
        )

    # Handle case of fixed parameters or else do the DMD fit.
    fixed_pnames = INP["fixed_pnames"]
    fixed_p = INP["fixed_p"]
    if fixed_pnames != "":
        if len(fixed_p) == 1:
            fixed_pnames = [fixed_pnames]
        else:
            fixed_pnames = fixed_pnames.split(",")
        pprint(f"Fixed parameters       : {fixed_pnames}", outfile, verbose, skip=True)
        pprint(f"Fixed parameter values : {fixed_p}", outfile, verbose)
        HIJfix, DATAfix, fixed_pindex = fix_model(
            HIJ, DATA, params_list, fixed_pnames, fixed_p
        )
        # Numpy Least Squares
        P = DMD_fit_fixp(HIJfix, DATAfix, fixed_p, fixed_pindex)
    else:
        P = DMD_fit(HIJ, DATA)

    t = time.time() - t

    # Extract the DMD results
    DMD_results(
        HIJ,
        DATA,
        P,
        params_list,
        nparams,
        outfile,
        outname,
        INP["textbox"],
        INP["unit"],
        INP["rel"],
        INP["dmrg"],
        fixed_pnames,
        INP["outputdir"],
    )

    # Save ab initio and model energies for parity plots
    EMODEL = DATA @ P[0]
    np.savetxt(f"{INP['outputdir']}/{outname}_HIJ_filtered.dat", HIJ, fmt="%16.10f")
    np.savetxt(
        f"{INP['outputdir']}/{outname}_EMODEL_filtered.dat", EMODEL, fmt="%16.10f"
    )

    pprint(f"Total calculation time: {t:.1f} seconds ", outfile, verbose, skip=True)

    outfile.close()
