# PyOmniTS dataset acquisition and preparation

This guide covers the PyOmniTS data used by the forecasting campaign. Section 4.4 uses the HeTVAE PhysioNet archive and its evaluation masks. [PhysioNet interpolation setup](../experiments/shukla_physionet/README.md)

The public artifact does not redistribute the three real datasets. Prepare
them locally, freeze their exact bytes in dataset manifests, and only then run
the ASOC campaign. The supported roots are fixed:

| Campaign name | Frozen repository-relative root |
| --- | --- |
| P12 | storage/datasets/P12 |
| HumanActivity | storage/datasets/HumanActivity |
| USHCN | storage/datasets/USHCN |

Each root has separate raw/ and processed/ directories. The entire storage/
tree is ignored by Git so data, generated frames, and manifests are not
accidentally published.

## Safe workflow

First inspect the exact sources, checksums, terms caveats, and local state.
This command performs no network access and creates no directories:

~~~bash
python asoc/prepare_datasets.py --dry-run
~~~

After independently reviewing the current upstream access, license, citation,
and redistribution terms, opt in to download and processing:

~~~bash
python asoc/prepare_datasets.py \
  --execute \
  --acknowledge-source-terms
~~~

The acknowledgement flag records no legal conclusion and grants no rights. It
only makes network access an explicit human action.

To prepare a subset, append (for example):

~~~bash
--datasets P12 USHCN
~~~

The preparation program validates the dataset names and insists that the
campaign config still points at the frozen roots above. It imports no loader
and performs no download merely by being imported or run with --dry-run.

All loader activity occurs in a temporary sibling directory. Valid existing
raw or processed files are copied into that staging area, so an interrupted or
partial preparation can be resumed. After the staged result is complete and
checksum-valid, each missing target file is published using no-replacement
semantics. The program never deletes or overwrites a pre-existing dataset
file. It rejects bad checksums, symbolic links, non-regular entries, and
unexpected files while leaving them untouched.

## Bundled sources and integrity references

These values are audited from the bundled loaders. They identify what the
artifact will request; they are not a statement that an upstream endpoint will
remain available.

### P12 / PhysioNet Challenge 2012

Information:
<https://archive.physionet.org/challenge/2012/>

Raw inputs:

| File | Bundled source | SHA-256 |
| --- | --- | --- |
| raw/set-a.tar.gz | https://archive.physionet.org/challenge/2012/set-a.tar.gz | 8cb250f179cd0952b4b9ebcf8954b63d70383131670fac1cfee13deaa13ca920 |
| raw/set-b.tar.gz | https://archive.physionet.org/challenge/2012/set-b.tar.gz | b1637a2a423a8e76f8f087896cfc5fdf28f88519e1f4e874fbda69b2a64dac30 |
| raw/set-c.tar.gz | https://archive.physionet.org/challenge/2012/set-c.tar.gz | a4a56b95bcee4d50a3874fe298bf2998f2ed0dd98a676579573dc10419329ee1 |

The bundled TSDM processor produces:

- processed/Physionet2012-set-A-sparse.tar
- processed/Physionet2012-set-B-sparse.tar
- processed/Physionet2012-set-C-sparse.tar

The bundled loader declares no checksum for those processed tar files, so the
local manifest supplies the content hash used by the campaign.

Licensing caveat: the bundled loader declares no SPDX license. Review the
current PhysioNet Challenge 2012 access, data-use, attribution, and
redistribution terms before downloading or sharing data. Do not assume that
availability from an archive permits redistribution.

### HumanActivity / UCI Localization Data for Person Activity

Information:
<https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity>

Raw input:

| File | Bundled source | MD5 |
| --- | --- | --- |
| raw/ConfLongDemo_JSI.txt | https://archive.ics.uci.edu/ml/machine-learning-databases/00196/ConfLongDemo_JSI.txt | 280a677ae0d673ec9a50ada480d8a529 |

The bundled processor produces processed/data.pt. It declares no processed
checksum, so the local manifest supplies the campaign hash.

Licensing caveat: the bundled legacy downloader declares no SPDX license.
Review the current UCI dataset license, citation, and redistribution terms.
The old download endpoint alone is not evidence of permission to republish.

### USHCN De Brouwer 2019 subset

Information: <https://github.com/edebrouwer/gru_ode_bayes>

Raw input:

| File | Bundled source | SHA-256 |
| --- | --- | --- |
| raw/small_chunked_sporadic.csv | https://raw.githubusercontent.com/edebrouwer/gru_ode_bayes/master/gru_ode_bayes/datasets/Climate/small_chunked_sporadic.csv | 671eb8d121522e98891c84197742a6c9e9bb5015e42b328a93ebdf2cfd393ecf |

The bundled processor produces
processed/USHCN_DeBrouwer2019.parquet; its bundled SHA-256 reference is
bbd12ab38b4b7f9c69a07409c26967fe16af3b608daae9816312859199b5ce86.
The CLI displays that value as reference-only because the bundled loader
itself warns that parquet bytes can vary with the serialization stack. Use the
repository's locked environment; the exact local manifest hash, not this
portable reference, is authoritative for the campaign.

The retained loader's two scikit-learn splits deterministically produce 901
training, 101 validation, and 112 test samples. These counts reflect
scikit-learn's ceil-based handling of fractional `test_size` values.

Licensing caveat: the underlying observations are from USHCN, while this file
is a third-party preprocessed subset. The bundled loader declares no SPDX
license. Review both NOAA data terms and the upstream repository terms before
use or redistribution.

## Freeze provenance before any experiment

Preparation intentionally does not write manifests. Once the requested
datasets are complete, run these as two distinct steps:

~~~bash
python asoc/dataset_manifest.py --write \
  --datasets P12 HumanActivity USHCN

python asoc/dataset_manifest.py --check \
  --datasets P12 HumanActivity USHCN
~~~

The --write step records every regular raw and processed file, the complete
declared preprocessing-source closure (wrapper, collator, task, and dataset
modules), and the exact frozen split identities. The --check step recomputes
all of them and refuses missing, unsafe, stale, or non-canonical evidence.
Re-run --check immediately before the preflight/final launcher; do not edit,
regenerate, or replace dataset files after the manifests are frozen.

If an upstream download requires a browser agreement, credentials, or manual
approval, stop the automated command. Obtain the exact named artifact through
the authorized upstream route, verify the bundled checksum, place it in the
corresponding raw/ directory, and rerun preparation. Existing valid raw files
are staged for processing and are not overwritten in the target root.
