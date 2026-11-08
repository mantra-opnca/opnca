---
layout: default
title: "18. Analysis Tensor Export"
description: "Inspect exactly what entered an analysis: export aligned concentration, time, and observation-state tensors as NumPy arrays with a JSON manifest."
parent: "User Guide"
nav_order: 18
---

## Overview

`opnca tensors` writes the aligned analysis batch as data: concentration, actual time,
optional nominal time and LLOQ, and the orthogonal observation-state masks
(`structural`, `observed`, `blq`, `missing`, `excluded`). Use it to see what a
calculation consumed, to build QC or plots without re-deriving the alignment,
or to feed the same aligned data to NumPy, PyTorch, or TensorFlow.

It computes no metrics, uses the same CSV parser and conventional BLQ / missingness
options as `calculate`, and exports observed-only (conventional) data. Because
censored-likelihood and multiple-imputation tensors correspond to a different estimand,
they are not part of this schema and those modes are rejected.

```bash
opnca tensors --input concentrations.csv --output analysis-tensors.npz \
  --lloq-col LLOQ --blq-col BLQ --stage both
```

This writes `analysis-tensors.npz` and `analysis-tensors.manifest.json`.

## Stages

| Stage | Meaning |
|---|---|
| `input` | The batch right after parsing/alignment, before any BLQ or missingness policy. |
| `prepared` | The exact batch used by an analysis after the requested BLQ and missingness policy, with the policy recorded. |
| `both` | Two separate snapshots. The input state is never overwritten. |

Each array is named `<stage>__<field>` (`input__concentration`, `prepared__usable`).

## Fields

Available at both stages: `concentration`, `actual_time`, `nominal_time` and `lloq` (only
when the input has them), `structural`, `observed`, `blq`, `missing`, `excluded`.

Only at `prepared`:

| Field | Definition |
|---|---|
| `usable` | Observed, and not structural, BLQ, missing, or excluded: the cells reductions may read. |
| `barrier` | Cells that break an integration/terminal segment: structural padding always; excluded and missing cells only under `exclude-no-bridge`. |
| `blq_substituted` | Cells that were BLQ in the input and received a deterministic substitution value in `concentration`. |

A substituted BLQ value therefore cannot be mistaken for an originally quantified
observation: the `input` stage still has `blq = true` there, and `blq_substituted`
marks it in the `prepared` stage.

Padding is never compacted away. A profile shorter than the longest one keeps its
trailing cells with `structural = true`, so the time axis is the padded position index.

## Selecting what is exported

`--fields concentration,usable` exports only those tensors, and unselected tensors are
never copied. Peak extra memory is the selected tensors (8 bytes per `f64` cell, 1 byte
per `bool` cell) plus one tensor's serialized bytes while writing. A field that exists at
only one stage contributes only to that stage; an unknown field, or an optional field
the input does not carry (for example `nominal_time` without `--nominal-time-col`), is an
error rather than a silent omission. The export is a single batch (it does not use
`calculate`'s profile chunking), so very large batches should select fewer fields.

## The manifest

An array container does not know what its axes mean, so the manifest records, per
snapshot: the schema version (`opnca-analysis-tensors/v1`), ordered axes and sizes
(`profile`, `time`), coordinates (`profile_id` in row order, `time_index`), each array's
name, dtype, NumPy dtype, axes and shape, units (the declared concentration, time and dose labels in `metadata.units`; default `ng/mL`, `h`, `mg`, set with `--concentration-unit`, `--time-unit` and `--dose-unit`; labels only, nothing is rescaled), layout, per-profile route and dose, the
BLQ and missingness policies, and per-profile observation-state counts. It also records
which engine prepared the data and the SHA-256 of the input file. `data_basis` is always
`"conventional"`.

With `--group-col` (repeatable), the manifest also records `profile_groups`: the selected
grouping columns and, for each profile in `profile_id` order, its values (`null` when
missing). Grouping columns are profile metadata, so they label the rows but are never part
of any tensor (see [Data Formats](03_data_formats.md)).

Scientific tensors are `f64` (`<f8`) and masks are `bool` (`|b1`); nothing is down-cast
implicitly, and the archive contains no pickled or object arrays.

## Reading the export

```python
import json
import numpy as np

z = np.load("analysis-tensors.npz", allow_pickle=False)
m = json.load(open("analysis-tensors.manifest.json"))
ids = m["snapshots"][0]["coordinates"]["profile_id"]   # row order of every array

conc = z["prepared__concentration"]    # float64, shape (profiles, time)
usable = z["prepared__usable"]         # bool
print(np.where(usable, conc, np.nan)[ids.index("S01")])
```

PyTorch and TensorFlow take the NumPy arrays; cast only when you decide to:

```python
import torch
x = torch.from_numpy(z["prepared__concentration"])        # float64 retained
mask = torch.from_numpy(z["prepared__usable"])            # bool

import tensorflow as tf
x = tf.convert_to_tensor(z["prepared__concentration"])    # float64 retained
mask = tf.convert_to_tensor(z["prepared__usable"])
# Deliberate down-cast, if you want one:
x32 = tf.cast(x, tf.float32)
```

## From R

The R package surfaces the same snapshot contract as `opnca_tensors()` (matrices with
`[profile, time]` dimnames, `print()` and `as.data.frame()` methods, an optional
`as_numpy()` helper, and `output =` / `write_opnca_tensors()` for the same `.npz` +
manifest). It calls the core once per batch and implements no tensorization or policy
logic of its own; see the opnca R package documentation.

## Scope

The export is read-only. Re-importing modified tensors as validated NCA input is not
supported, and zero-copy exchange (for example DLPack) is not available.
