# `CPHDReaderOp`

The development package installs `holoscan/radar/io/cphd_file.hpp` as the
supported host-side CPHD metadata and fixture-reading API. Link
`holoscan::cphd_reader_op` when using it. The operator parameter codec is
installed as `holoscan/radar/io/cphd_reader_op/params_config.hpp`.

## Purpose

Read one selected CPHD channel and emit device phase history with its pulse geometry and an explicit boundary on each batch.

## Responsibilities

- Decode one selected CPHD channel, PVP geometry, and optional diagnostics into device tensors.
- Stamp every pulse batch with a typed, capture-time-aligned collection boundary.

## When to use

Use this source for recorded monostatic CPHD collections. It decodes selected pulse ranges and channels and keeps the collection boundary on the final batch so a downstream aperture manager can flush before the next collection begins.

Declarations and parameter defaults: [cphd_reader_op.hpp](include/holoscan/radar/io/cphd_reader_op.hpp). Behavioral requirements are documented below.

## Ports

There are no input ports: this is a clock-triggered source. `T=float` means
complex64/float32; `T=double` means complex128/float64.

A second template parameter sets geometry precision:
`CPHDReaderOp<T, TGeom>` defaults `TGeom` to `T`. `positions`,
`reference_position`, and `velocities` use `TGeom`; phase history and
`sample_axis` use `T`. `pulse_times` is always float64.

`<float, double>` keeps ECEF geometry in float64 while using single-precision
samples. At a coordinate magnitude of 6.4e6 m, adjacent float32 values are
0.5 m apart, many wavelengths at X band. `TGeom` may not be coarser than `T`.

| Kind | Port | Payload type / dtype | Shape | Timing / optionality | Responsibility |
| --- | --- | --- | --- | --- | --- |
| Out | `phase_history` | complex `T` | `(num_pulses,num_samples)` | Every batch | required data |
| Out | `positions` | real `TGeom` | `(num_pulses,3)` | Every batch | antenna phase centre |
| Out | `reference_position` | real `TGeom` | `(num_pulses,3)` | Every batch | per-pulse SRP |
| Out | `sample_axis` | real `T` | `(num_samples)` | Optional, latched | frequency samples |
| Out | `pulse_times` | float64 | `(num_pulses)` | Optional, latched | transmit times |
| Out | `velocities` | real `TGeom` | `(num_pulses,3)` | Optional, latched | only when both Tx/Rx velocities exist |
| Out | `coordinate_frame` | `CoordinateFrame` descriptor | descriptor | Optional, latched | configured ECEF frame |
| Out | `stream_boundary` | `uint8` | scalar | Every batch | `0` none, `1` collection, `2` EOS |

## Construction

| Item | Type | Requirement | Responsibility |
| --- | --- | --- | --- |
| Operator | `CPHDReaderOp` | Add to an HSDK 5 Graph | Own the named ports and Params |
| Tensor pool | `MaxTensorExtents` | Capture at `graph.op()` | Bound fat output tensors before arm |

`max_pulses` and `max_samples_per_pulse` must cover the largest selected reader batch and channel. The Graph captures these bounds before arm; it does not resize the output pool from later file headers.

## Parameters

| Parameter | Type | Default | Mutability | Responsibility |
| --- | --- | --- | --- | --- |
| `path` | `CollectionPaths` | required | Static | CPHD file, directory, or ordered list |
| `coordinate_frame` | `CoordinateFrame` | required | Static | Validate position frame |
| `pulses_per_tick` | `int64` | 1 | Static | Pulse batch limit |
| `channel` | `int64` | 0 | Static | Selected CPHD channel |
| `pulse_range` | `vector<int64>` | empty | Static | Half-open per-file selection |
| `loop` | `bool` | false | Static | Repeat the file list |
| `playback_rate` | `double` | 0 | Static | `0` unmetered (wait on full); `>0` pace by TxTime |
| `duty_cycle` | `double` | 1 | Static | Gap between collections |
| `wait_for_downstream` | `bool` | false | Static | Paced ingest waits on full queues |
| `io_chunk_bytes` | `int64` | 67108864 | Static | Read request limit per I/O worker; at least 8, multiple of 8 |

`io_chunk_bytes` is a static integer parameter, default `67108864` (64 MiB),
with minimum 8 and a multiple-of-8 requirement. For example, set
`cphd_reader.io_chunk_bytes: 16777216` in application YAML for 16 MiB reads.
It limits each filesystem request per I/O worker; it does not resize ticks
or bound total ingest memory. The same parameter works through the Python
provider. Changing it requires rebuilding the Graph.

## Decode and timing

`path` accepts a file, directory, or ordered list; directory entries are sorted
by filename. The reader validates all file headers before emitting any data.
`pulse_range` is a half-open `[first, last)` selection applied per file.
`channel` selects one CPHD channel. `pulses_per_tick` bounds each emitted batch;
the last batch may be shorter. With `loop: true`, the ordered file list repeats.
A positive `playback_rate` paces collection time relative to wall time;
`duty_cycle` adds an inter-collection gap. Collect time is the finite `TxTime`
span (non-finite PVP samples are skipped; some Umbra vectors store NaN there).
`OnNotified` wakes a pending-batch state machine. One lifecycle-owned worker
waits on absolute `steady_clock` deadlines outside the execution lane and
reads/prepares one batch ahead. Two bounded pinned host slots hold the current
batch and its successor; `compute()` performs GPU upload/decode and publication,
with the existing H2D completion synchronization. It performs no file reads.
The current batch emits ASAP, then its accumulated collect-time deadline gates
the next batch's promotion.
First-batch publication does not wait for its own end `TxTime`.

Before allocating a PVP result, signal result, or decode scratch, the host
reader checks size/offset arithmetic and verifies the requested bytes against
the open file and the declared block size when present. Signal checks apply
to the requested span, so a truncated collection can still emit its valid
leading batches. Missing block-size headers in minimal fixtures remain
supported; XML dimensions determine each request, bounded by the file.
Individual filesystem reads are at most `io_chunk_bytes` (64 MiB by default),
without changing tick sizes.
These are format and allocation checks, not a memory budget: valid large XML,
PVP records, and decoded tick outputs still require proportional memory.

The worker may read across file seams and loop wraps during playback or quiet
time. Only promotion starts a collection's HUD dwell and updates playback;
speculative reads never publish boundaries. A read exception is retained in
its slot and reported when that batch becomes current, after earlier batches.
The current slot survives all publication retries. The fixed pinned allocation
is twice `pulses_per_tick × max_samples_per_pulse × sizeof(complex<T>)`, plus
bounded metadata and decoded geometry for the two batches. Cancellation wakes
timer waits promptly; joining the worker may wait for an active synchronous
filesystem read to return. No second worker or new public configuration is used.

Unmetered playback and `wait_for_downstream: true` retry pool/queue pressure
on a notification after 10 ms. Successful publications are tracked across
callbacks; retries retain the original capture timestamp and host data,
without rereading or duplicating outputs. A positive rate otherwise fails
fast with the existing queue/pool explanation and cancellation. The sender
has two finite credits (one active activation and one pending wake); the
worker retries startup/posting pressure after a cancellable 1 ms wait.
The sender binds at `kArm`, the worker starts at `kStart`, `kStop` wakes and
joins it, and `kRelease` releases storage and the sender. The lag HUD
is live target versus wall (`TxTime` span / `playback_rate` versus now since
the collection start), matching the HSDK 4 `playback_status()` poll. Pacing uses that same slack (no delay while behind). A paced reader
(`playback_rate > 0`) also WARNs at most once per second while behind by
0.2 s or more, and stops once behind is back to
0.05 s. The WARN prints `target` (paced transmit time) and wall so behind is
`wall − target`. Unpaced `playback_rate: 0` does not warn. Per-batch
collect/wall/slack and per-callback duration are DEBUG
(`HOLOSCAN_LOG_LEVEL=DEBUG`). Apps put the reader and backprojection in
separate Graph partitions so formation cannot steal the playback clock.

The CPHD PVP fields `TxTime`, `TxPos`, `RcvPos`, `SRPPos`, `SC0`, and `SCSS`
are required. The antenna phase centre is `(TxPos + RcvPos) / 2`; the
reference position is `SRPPos`. `sample_axis[i] = SC0 + i * SCSS` when that
output is connected. `pulse_times` remains float64 even for a `float` reader.
`velocities` emits only if both transmit and receive velocity fields exist.
The optional coordinate-frame output carries the configured ECEF declaration.
All tensors are device tensors; each template instance fixes sample precision
with `T` and geometry precision with `TGeom`, which may be wider. CF8 collections read stored bytes into reused pinned
scratch, H2D 8 bytes/sample, and byte-swap / widen / apply AmpSF on the
device; integer formats still decode on the host through `read_signal_into`.

`stream_boundary` is emitted on **every** batch at the batch's capture time:
`0` means more pulses in the collection, `1` closes a collection followed by
another file or loop iteration, and `2` closes the final collection. Connect
it to `ApertureManagerOp.stream_boundary` with the same batch's profiles and
geometry. If an app splits a batch, put the original boundary on its last
slice and `0` on earlier slices. After the last batch the reader stops
producing after final pacing and posts no further notifications; it does not
emit a separate empty EOS tick. HSDK `request_stop` does not drain queued
samples, so the application owns downstream D22 `EmitAndReset` drain.
The SAR driver waits for the closing image at or after the last reader
capture stamp to reach reporting, including the final slice of a batch. Finite (non-loop)
SAR apps drain the closing image and apply the configured interactive
`app.visualization.final_image_hold_s`: zero finishes, a positive value holds
for that duration, and a negative value waits for closure or interruption.
Headless and visualization-disabled runs do not hold.

## Validation and failure cases

The configured frame must be ECEF. The reader rejects missing paths, an empty
file selection, invalid channel or pulse bounds, missing required PVP fields,
a frequency step exceeding `1e-5` relative to the batch's first `SC0` or
`SCSS` value, malformed CPHD metadata, and sample or pulse extents beyond its
`MaxTensorExtents`. Smaller recorded-grid ramps are accepted; `sample_axis`
uses the first pulse's values for that batch. It warns once per file
when non-finite phase-centre coordinates pass through. Optional outputs are latched: an unwired first emit is absorbed, then
subsequent work for that output is skipped.

## Use and verification

A SAR app config supplies the operator block directly; for example:

```yaml
cphd_reader:
  coordinate_frame: ecef
  pulses_per_tick: 1024
  pulse_range: [0, 4096]
```

The application owns `cphd.path` and passes it to the reader. For a small
offline file, run `ctest --test-dir build -R '^Sar_.*_smoke$' --output-on-failure`
**inside a development container** after configuring the test build. This
uses the C++ fixture generator. The CPHD reader C++ tests cover decoding,
selection, boundaries, and malformed inputs. Real-collection validation is
tracked in the [qualification notes](#qualification-and-remaining-questions); see
[SAR data preparation](../../../applications/sar/tools/README.md).

## Ingestion hardening measurements

On 2026-11-19, compared the hardened host parser with `e1ae6390` on GB10
(aarch64, local NVMe/ext4, SDK-image g++ 13.3, `-O3`). Each case used seven
alternating baseline/hardened process pairs after warmup, with 16 passes over
a warm-cache prefix of at least 1 GiB per timed process. Both variants decoded
the six geometry/axis PVP fields and read the same CF8 signal bytes.
These measurements used the 64 MiB default before exposing `io_chunk_bytes`.

| Case | Median paired elapsed-time change |
| --- | --- |
| Kourou, 100 / 1024 / 3181 pulses per batch | +0.5% / -1.6% / -2.2% |
| Atlanta, 100 / 1024 / 3181 pulses per batch | -0.2% / +0.8% / +2.8% |
| Houston, 1024 pulses per batch | -1.0% |
| Kourou, one pulse per batch (stress case) | +39.6% |

Positive means slower. Ordinary-batch changes are small and variable; these
results do not establish a universal throughput improvement or regression.
The one-pulse case adds roughly 3 microseconds per tick and exposes the cost
of repeated file-size queries. This measures host ingestion only: output
allocation, GPU upload/decode, and downstream Graph work are excluded. No
cold-cache or storage-limited throughput claim is made. Python preparation
measurements and their write-side tradeoff are recorded in the data-tool guide.

## Scheduling and prefetch measurements

On GB10 with the GA HSDK 5 CUDA 13 image, a Release spotlight run using the
Atlanta preset's 11,500 selected pulses and 100-pulse batches, a 32×32 image,
unmetered playback, no visualization/dump, and warm filesystem cache produced
the following medians of three runs per implementation. The scheduling-only
baseline is commit `e4232c22`; the second column adds one-batch prefetch:

| Measurement | Scheduling only | With prefetch |
| --- | --- | --- |
| End-to-end elapsed time | 1.257 s | 1.312 s |
| End-to-end throughput | 9,148 pulses/s | 8,764 pulses/s |
| Reader callback mean / p95 | 5.34 / 6.64 ms | 5.37 / 5.89 ms |
| Process CPU time | 2.87 s | 3.10 s |
| Process CPU utilization | 223% | 238% |
| Peak host RSS | 248.8 MiB | 306.0 MiB |

End-to-end timing includes process startup and final downstream drain. CPU time
is user plus system time; utilization divides that by elapsed time (100%
is one CPU core). RSS is the process peak, not GPU allocation size.
Callback duration is measured by the reader's DEBUG timer. This SDK image
requires `holoscan::set_log_level()` to initialize the environment log-level
override; the measurement used an external preload calling that function.
These are diagnostic measurements of this workload, not performance thresholds.

This small warm-cache comparison did not demonstrate a throughput improvement.
The observed callback p95 was lower, while CPU time and RSS increased. Prefetch
provides host I/O overlap with one extra staging slot; it does not add GPU
compute capacity. In this Atlanta configuration the extra fixed pinned slot is
about 56.9 MiB, consistent with the RSS increase. Synchronous I/O on the shared
worker can delay a due notification; release deadlines are gates, not hard
real-time guarantees.

## Qualification and remaining questions

Positions and velocities use the Tx/Rcv midpoint. This is a monostatic approximation to the physical two-leg bistatic path; real CPHD ephemerides differ even on nominally monostatic moving platforms. A focus comparison against separate Tx/Rcv paths on a real scene remains open. `SC0`/`SCSS` constancy is checked within each batch to relative tolerance `1e-5`, using the first pulse's axis; a step exactly between batches is not a collection-wide validation. NaN ephemerides pass through with a warning rather than dropping pulses.

The historical 231-file parser survey predates this HSDK 5 binary. Requalify channel selection, SGN=+1, prefixed XML, CI2/CI4/CF8 scaling/AmpSF, FX/TOA, and malformed collections on the built reader. Generated fixtures cover many mechanics but do not replace real TOA or bistatic evidence. The historical survey and source-byte comparisons can be recovered at Git revision `6c261de7c153daa0c8a6be9d6829b149cfbdf41c`, path `operators/io/cphd_reader_op/OPEN_ITEMS.md`. This is provenance, not a claim of current full-format qualification.
