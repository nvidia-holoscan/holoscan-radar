# Adaptive AoA

See [shared preset inheritance and launch modes](../README.md).

Selective angular super-resolution on a single-waveform FMCW MIMO-TDM
stream. The application keeps conventional Beamscan on every peak-CFAR cell,
uses a rank-one residual as a cheap routing screen, and runs one configured
high-resolution estimator only for cells likely to contain multiple
scatterers. MUSIC is the default; Root-MUSIC, ESPRIT, and MVDR are selectable
at startup.

```mermaid
flowchart LR
    Source[TDM ADC source] --> Deinterleave[MIMO deinterleave] --> Range[Range processor] --> Clutter[Clutter filter] --> Doppler[Doppler processor]
    Doppler --> CFAR[TX/RX-folded peak CFAR]
    Doppler --> Comp[TDM sparse compensation]
    CFAR --> Comp
    Comp --> Beam[Multi-look Beamscan]
    Comp --> Screen[Rank-one residual screen]
    Beam --> Screen
    Screen --> Estimator[Selected MUSIC / Root-MUSIC / ESPRIT / MVDR]
    CFAR --> Expand[Expand and merge 1..N angles]
    Beam --> Expand
    Screen --> Expand
    Estimator --> Expand
    Expand --> Features[Feature assembly] --> Report[Raw report]
    Expand --> Report
    Range --> Report
    Doppler --> Report
    CFAR --> Dashboard[Raw dashboard]
    Expand --> Dashboard
    Features --> Dashboard
    Range --> Dashboard
    Doppler --> Dashboard
    Dashboard --> Image[RgbaImageBridgeOp] -->|Same GPU| Frame[FrameComposerOp] -->|Native| Replay[CompletedFrameReplayOp] --> Holoviz[NativeImagePresenterOp]
    Image -.->|Different GPUs| InputDownload[ImageDownloadOp]
    InputDownload -.-> InputUpload[ImageUploadOp] -.-> Frame
    Replay -.->|Different GPUs| Download[ImageDownloadOp]
    Download -.-> Upload[ImageUploadOp] -.-> Holoviz
    Frame -->|X11| X11Download[ImageDownloadOp] --> X11Window[X11ImagePresenterOp]
    Dashboard -->|Native text| Frame
    Frame -->|Headless| Sink[CompletedFrameSinkOp]
```

There is deliberately no clustering or detection reduction. CFAR emits one
row per range-Doppler peak after non-coherent TX/RX integration. An unselected
row keeps its Beamscan angle. A selected row expands to the estimator's
confirmed source count; if the estimator confirms fewer than two sources, it
also falls back to Beamscan. Repeated range-Doppler indices therefore
intentionally gather the same range, velocity, and score for each resolved
angle.

The [shared dashboard](../../common/radar_app/viz/README.md) uses native SDK text,
a relative-power legend, and frame-driven presentation capped by
`visualization.display_rate_hz`.

## Run the C++ app from the host

From the repository root, the CLI builds the app and runs it in a container:

```bash
./holoscan-radar run adaptive_aoa smoke --language cpp
```

This runs the two-frame headless smoke preset. Run
`./holoscan-radar run adaptive_aoa --language cpp` on a host with a display
for the normal preset. The CLI selects Python if `--language` is omitted.

The smoke preset demonstrates a close target pair.

Set `app.aoa_algorithm` to exactly one of `music`, `root_music`, `esprit`, or
`mvdr`. Selection is fixed for the process lifetime, and only that estimator
is instantiated. MUSIC and MVDR use their own fine fixed scan grids;
Root-MUSIC and ESPRIT are gridless. The dashboard always uses the coarser
Beamscan bounds for a stable presentation axis and labels the selected
algorithm.

## Array and snapshot design

Two transmitters separated by two wavelengths and a 4 by 4 half-wavelength
receive URA form a filled 8 by 4 virtual URA. `overlap_policy: dedup` is
required for that layout. The TDM compensation window `[1, 1]` gathers a 3 by
3 range-Doppler neighborhood, producing nine validity-aware looks for
Beamscan and the selected covariance estimator. All covariance estimators use
`spatial_smoothing: [2, 1]` with forward-backward processing.

The physical source PRI is the on-wire interval between interleaved TX slots.
The range, Doppler, and compensation descriptors use the effective per-TX
PRI, equal to `num_tx` times the physical interval. The loader derives the TX
schedule, virtual geometry, CFAR fold count, and tensor-pool bounds; those
values must not be duplicated in operator YAML blocks.

## Demonstration scene and limitations

The normal scene places two targets in one range-Doppler cell at azimuths near
`-0.10` and `+0.10` rad with common elevation, plus an isolated target in
another cell. Their angular separation is below the conventional 8 by 4 array
beamwidth. The pair approaches at 2 m/s and remains about 30 m away at the
end of the 25 s run. The normal preset enables relative monostatic free-space
range loss with a 100 m reference. The smoke preset starts its close pair at
22 m and intentionally uses the constant-amplitude analytic mode.

The screen's `0.03` residual threshold is tuned for this demonstration. It is
neither a calibrated multiplicity probability nor a production source-count
classifier: low SNR, calibration mismatch, multipath, and extended targets
can also produce a large residual. MUSIC, Root-MUSIC, and ESPRIT use EFT
automatic model order. MVDR reports the number of distinct Capon peaks it can
extract. The selected estimator, not the screen, is authoritative for the
resolved source count.

Simulator-backed sources default `app.scene_visibility` to
`front_half_space`, with radar-local `+x` as boresight. Select `frustum` with
explicit horizontal and vertical FOVs in radians, or `all` to restore
isotropic target synthesis. This binary coverage gate is separate from
relative range loss and does not model antenna gain.

## Python Graph

The HSDK 5 Python provider uses the same C++ YAML loader, operator ports,
device bindings, report sink, and optional dashboard as this C++ application.
From the repository root, the host CLI builds and runs the colocated
`python/` graph with the pinned development image:

```bash
./holoscan-radar run adaptive_aoa smoke --language python
```

After building and installing the Python wheel from source, call the graph
directly:

```python
from holoscan.radar.applications.adaptive_aoa import build_graph

workflow = build_graph("applications/fmcw/adaptive_aoa/config/adaptive_aoa_smoke.yaml")
workflow.run()
```

`build_graph()` returns a `BuiltGraph`; call `.run()` to stop the Graph after
the configured report frame count. The canonical import path is
`holoscan_radar.applications.adaptive_aoa`.
