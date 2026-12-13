# FIMM External Validation: SAP v1.1

## Purpose
This repository contains the pre-run statistical analysis plan (SAP), its v1.1 amendment, frozen BeatAML candidate list, analysis code, and non-patient-level preparation files for the planned external evaluation using the FIMM AML dataset.

## Preregistration status
The FIMM association analysis has NOT been run.
The SAP registration metadata must be completed after the public repository version is established. A Zenodo DOI must not be claimed before a Zenodo record is created.

## Frozen analysis
- Frozen main candidate pairs: 139
- Frozen candidate-list SHA-256: `80a4fff8eaff11155b2b606ccca1239d1915506bf801c2a43fbc3ae34ee0fc24`
- SAP version: 1.1
- SAP SHA-256: `1d51cf07b2408838faad1859ca8b044d784de7cad6dd1c5a8f2a7317c8fc2b9d`
- Amendment SHA-256: `9256a476f4b1b7f6546d28e459fb4932b7b0e49334864f37ae6d66929055c612`

The frozen candidate list has not been modified, re-ranked, or supplemented.

## Contents
- `protocol/`: SAP, amendment, and registration metadata
- `code/`: external validation script and required common modules
- `inputs/`: frozen candidate list, drug mapping, and evaluability summary
- `tests/`: synthetic workflow tests

## Data
FIMM source data are available from Zenodo: https://doi.org/10.5281/zenodo.7370747

Raw FIMM data are not included in this repository. Users must obtain the source data separately and follow the data provider's terms.

## Important
Preparation and synthetic tests are not the external association analysis. No FIMM association statistics have been computed as of this protocol version.
