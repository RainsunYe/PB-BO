# Offline BOOM dataset

This directory contains the offline evaluation dataset of 4,997 BOOM v3 designs generated with Chipyard v1.13.0. The evaluation designs are disjoint from the 2,000 configurations used for text–AST alignment, including the 100 PPA-labeled configurations used for supervised training.

## Files

- `offline.csv`: self-contained source table used by the conversion scripts.
- `data/offline_bo/embedding/`: fixed AST and hierarchy inputs omitted by a
  flat parameter/PPA table.

## `offline.csv` columns

The first column is `config_id`. It is followed by these 26 design parameters:

```text
fetchWidth
decodeWidth
MemDispatchWidth
MemIssueWidth
MemNumEntries
IntDispatchWidth
IntIssueWidth
IntNumEntries
FpDispatchWidth
FpIssueWidth
FpNumEntries
maxBrCount
numFetchBufferEntries
numRasEntries
numRobEntries
numIntPhysRegisters
numFpPhysRegisters
numLdqEntries
numStqEntries
numDCacheBanks
ICacheWay
ICacheFetchBytes
ICacheTLB
DCacheWay
DCacheMSHR
DCacheTLB
```

The nine benchmark columns are stored in the model's exact order:

```text
ipc_Dhrystone
ipc_median
ipc_mm
ipc_multiply
ipc_qsort
ipc_rsort
ipc_spmv
ipc_towers
ipc_vvadd
```

The remaining measurements are:

```text
avg_ipc     arithmetic mean IPC recorded by the source dataset
power_w     total power in watts
area_um2    total cell area in square micrometers
runtime_s   verilog + mem-comp + lib-comp + synth runtime in seconds
```

The feature builder converts power from watts to milliwatts for the surrogate.

## Static structural inputs

`offline.csv` does not contain elaborated RTL hierarchy or AST graphs. The
following structural assets are included under `data/offline_bo/embedding/`:

- `local_hierarchy_embeddings.pt`: per-configuration local hierarchy features.
- `system_wl_embeddings.pt`: per-configuration 64-dimensional WL features.
- `module_graphs.pkl`: the 14 fixed AST module graphs shared by all records.
- `param_ast_mask.pt`: the fixed parameter-to-AST-module mask.

The builder selects the structural rows by configuration ID and preserves the shared AST templates and WL basis.

## Provenance

The nine IPC columns and full-precision PPA values were taken from
the original PB-BO offline measurements. The AST and hierarchy features were derived from elaborated BOOM RTL. The
runtime remains the sum of the recorded flow stages.
