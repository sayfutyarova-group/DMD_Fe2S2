# Updated DMD Used for [Fe2-S2] Modelling

The code here is used to generate the data found in (PAPER LINK).

The original DMD code written by David W.O. de Sousa is still available here: (https://github.com/sayfutyarova-group/DMD)

An example input file is provided "example_input.dmd".

Usage:

python3 dmd.py example_input.dmd

Required input data (DMRG-CI output, 1- and 2-RDMs) are provided for the (31e, 20o)-active space (reduced complex; mixed-valence).

The matching pursuit scripts are also included.

Usage:

python3 mp.py 

or

python3 mp_relax.py

The latter script does not apply a constraint on the initial choice of model parameter in the 0-th iteration.
