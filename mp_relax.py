# MP script which does not pick a chosen parameter first.

import numpy as np
import csv as _csv, glob as _glob, os as _os

def r2(x, y):
    import warnings

    warnings.filterwarnings("ignore")
    zx = (x - np.mean(x)) / np.std(x, ddof=1)
    zy = (y - np.mean(y)) / np.std(y, ddof=1)
    return (np.sum(zx * zy) / (len(x) - 1)) ** 2


def LinearFit(x, A):
    P = np.linalg.lstsq(A, x, rcond=None)
    return P


import csv as _csv, glob as _glob, os as _os

OUTPUTDIR = "./output"  # set to the dmd outputdir
OUTNAME = "example_input"  # set to the run name (e.g. 'j_all_20r')
OPTIMAL_FIT0 = (
    True  # True = proper lstsq for step 0; False = use energies.mean()
)

if OUTNAME:
    _outname = OUTNAME
else:
    _csvs = sorted(_glob.glob(_os.path.join(OUTPUTDIR, "*_parameters.csv")))
    if not _csvs:
        raise FileNotFoundError(f"No _parameters.csv found in {OUTPUTDIR}")
    _outname = _os.path.basename(_csvs[0]).replace("_parameters.csv", "")

_csv_path = _os.path.join(OUTPUTDIR, f"{_outname}_parameters.csv")
params = []
with open(_csv_path) as _f:
    for _row in _csv.reader(_f):
        if not _row or _row[0] in ("", "Parameter"):
            continue
        if _row[0] == "Metric":
            break
        params.append(_row[0])

energies = np.loadtxt(_os.path.join(OUTPUTDIR, f"{_outname}_HIJ_filtered.dat"))
descriptors = np.loadtxt(
    _os.path.join(OUTPUTDIR, f"{_outname}_DATA_filtered.dat")
).transpose()

ORDER = []
SOLUTIONS = []
DE_RMS = []
rem_params = params[:]
FIT_R2 = []


CORRELS = []
for j in rem_params:
    corrcoef = np.corrcoef(descriptors[params.index(j)], energies)[0, 1]
    print(j, corrcoef)
    CORRELS.append(abs(corrcoef))

maxcorr = rem_params[CORRELS.index(max(CORRELS))]
print("Max correlation (auto-selected):", maxcorr)

ORDER.append(maxcorr)
rem_params.remove(maxcorr)
A = np.transpose([descriptors[params.index(x)] for x in ORDER])
sol = LinearFit(energies, A)[0] if OPTIMAL_FIT0 else np.array([energies.mean()])
SOLUTIONS.append(sol)
de = energies - A @ sol
de_rms = np.sqrt(np.square(de).sum() / len(de))
DE_RMS.append(de_rms)
R2 = r2(energies, A @ sol)
FIT_R2.append(R2)
print(f"Iteration 0: {maxcorr} = ", sol)
print("solution: ", sol, " R2 = ", R2, " DeltaE_rms = ", de_rms)
print()

# other iterations
for i in range(len(params) - 1):
    residue = energies - A @ sol

    CORRELS = []

    for j in rem_params:
        # This is the Pearson Correlation Coefficient and NOT the R2!
        # np.corrcoef returns 2x2 matrix, off-diagonal element is corr(x,y)
        corrcoef = np.corrcoef(descriptors[params.index(j)], residue)[0, 1]
        print(j, corrcoef)
        CORRELS.append(abs(corrcoef))  # testar

    print("Iteration ", i + 1, ": correlations")
    print(CORRELS)

    maxcorr = rem_params[CORRELS.index(max(CORRELS))]

    print("Max correlation: ", maxcorr)
    ORDER.append(maxcorr)
    rem_params.remove(maxcorr)
    A = np.transpose([descriptors[params.index(x)] for x in ORDER])
    P = LinearFit(energies, A)
    sol = P[0]
    R2 = r2(energies, A @ sol)
    de = energies - A @ sol
    de_rms = np.sqrt(np.square(de).sum() / len(de))
    FIT_R2.append(R2)
    SOLUTIONS.append(sol)
    DE_RMS.append(de_rms)
    print("solution: ", sol, " R2 = ", R2, " DeltaE_rms = ", de_rms)
    print()

# make solutions square
for i in range(len(params)):
    SOLUTIONS[i] = np.append(SOLUTIONS[i], [0] * (len(params) - 1 - i))

SOLUTIONS = np.array(SOLUTIONS)

# Print out results
print()
print("MATCHING PURSUIT RESULTS")
print(" Iter ", end="")
for i in range(len(params)):
    print(f"{ORDER[i]:18s}", end="")
print()
for i in range(len(params)):
    print(f"{i:5d} ", end="")
    for j in range(len(params)):
        print(f"{SOLUTIONS[i][j]:18.6f}", end="")
    print()

print()
print("ERRORS AND CORRELATIONS")
print(" Iter   DE_rms     R2      ")
for i in range(len(params)):
    print(f"{i:5d} ", end="")
    print(f"{DE_RMS[i]:18.6f}", end="")
    print(f"{FIT_R2[i]:18.6f}")

print(ORDER)


with open(_os.path.join(OUTPUTDIR, f"{_outname}_mp_relax.out"), "w") as _f:
    _f.write("\nMATCHING PURSUIT RESULTS\n")
    _f.write(" Iter " + "".join(f"{ORDER[i]:18s}" for i in range(len(params))) + "\n")
    for i in range(len(params)):
        _f.write(
            f"{i:5d} "
            + "".join(f"{SOLUTIONS[i][j]:18.6f}" for j in range(len(params)))
            + "\n"
        )
    _f.write("\nERRORS AND CORRELATIONS\n")
    _f.write(" Iter   DE_rms     R2      \n")
    for i in range(len(params)):
        _f.write(f"{i:5d} {DE_RMS[i]:18.6f}{FIT_R2[i]:18.6f}\n")
    _f.write(str(ORDER) + "\n")
print(f"Results written to {OUTPUTDIR}/{_outname}_mp.out")
