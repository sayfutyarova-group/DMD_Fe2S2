# Updated DMD Used for [Fe2-S2] Modelling

The code here is used to generate the data found in (https://chemrxiv.org/doi/full/10.26434/chemrxiv.15008990/v1).

The original DMD code written by David W.O. de Sousa is still available here: (https://github.com/sayfutyarova-group/DMD)
This version had a few updates to how the active space orbital indices are referenced in terms of RDM elements, and some matching pursuit (MP) changes.
- Now the active orbital indices (value) are assigned a "character" (key) (dependent on the nature of the localization scheme used) and formed into a standard Python dictionary. This makes defining model terms cleaner and less prone to errors resulting from accidental misinterpretation of the active space orbitals.
- The MP scripts now come in two forms: mp.py (same as before), and mp_relax.py which does not constrain the 0-th iteration MP pick.

This code will be expanded on in the future. See the example inputs below.

Usage:

python3 dmd.py example_input.dmd

Required input data (DMRG-CI output, 1- and 2-RDMs).

The matching pursuit scripts are also included.

Usage:

"python3 mp.py" 

or

"python3 mp_relax.py"
