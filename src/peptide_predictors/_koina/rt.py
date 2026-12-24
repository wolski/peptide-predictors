# Source: wilhelm-lab/koina at d17616997e45f6684a41a898c598e85d06130397 (Apache-2.0).
# Chronologer token tables only. Validation and encoding live in the adapter.


# Dictionary for standard amino acids (1-20)
amino_acids = {
    "A": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6,
    "H": 7,
    "I": 8,
    "K": 9,
    "L": 10,
    "M": 11,
    "N": 12,
    "P": 13,
    "Q": 14,
    "R": 15,
    "S": 16,
    "T": 17,
    "V": 18,
    "W": 19,
    "Y": 20,
}

# Extended mapping for amino acid + UNIMOD combinations
amino_acid_unimod_map = {
    "C-4": 21,  # Carbamidomethyl Cysteine (C[UNIMOD:4])
    "M-35": 22,  # Oxidized Methionine (M[UNIMOD:35])
    "S-21": 25,  # Phosphoserine (S[UNIMOD:21])
    "T-21": 26,  # Phosphothreonine (T[UNIMOD:21])
    "Y-21": 27,  # Phosphotyrosine (Y[UNIMOD:21])
    "K-1": 28,  # Acetylated Lysine (K[UNIMOD:1])
    "K-125": 29,  # Succinylated Lysine (K[UNIMOD:125])
    "K-121": 30,  # Ubiquitinated Lysine (K[UNIMOD:121])
    "K-34": 31,  # Monomethyl Lysine (K[UNIMOD:34])
    "K-36": 32,  # Dimethyl Lysine (K[UNIMOD:36])
    "K-37": 33,  # Trimethyl Lysine (K[UNIMOD:37])
    "R-34": 34,  # Monomethyl Arginine (R[UNIMOD:34])
    "R-36": 35,  # Dimethyl Arginine (R[UNIMOD:36])
    "K-739": 36,  # TMT10-modified Lysine (K[UNIMOD:739])
    "K-737": 37,  # TMT0-modified Lysine (K[UNIMOD:737])
    "C-385": 23,  # S-carbamidomethylcysteine cyclization
    "E-27": 24,  # Pyroglutamate (E[UNIMOD:27])
    "Q-28": 24,  # Pyroglutamate (Q[UNIMOD:28])
}

# Corrected N-terminal modification mapping (TMT0 = 42, TMT10 = 43)
n_terminal_mod_map = {
    "": 38,  # Free N-terminal
    "1": 39,  # N-terminal acetylation
    "385": 41,  # S-carbamidomethylcysteine cyclization (index 0, first aa is 23)
    "27": 40,  # Pyroglutamate (Glu, first aa is 24)
    "28": 40,  # Pyroglutamate (Gln, first aa is 24)
    "737": 42,  # TMT0 N-terminal (swapped)
    "739": 43,  # TMT10 N-terminal (swapped)
}
