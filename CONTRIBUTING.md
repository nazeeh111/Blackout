# Developing Blackout

The application is static HTML, CSS and JavaScript. The solver and independent checkers run on Python 3.10 or newer, with no packages to install. Use Node 22 or newer for the JavaScript tests. Run commands in the extracted project directory.

## Local checks

~~~sh
make test
make verify
make portable
~~~

Opening `web/index.html` loads the unbundled game. To preview over HTTP on a machine that permits local listeners, `node tools/serve.cjs` prints a loopback-only URL. It serves only the asset manifest. No listener is started by the game.

The JavaScript tests and the cross-language checker exercise 197 exported game and dispatch proofs, including very small strict improvements. The JavaScript tests drive the actual interaction handlers through a small DOM adapter, including the campaign, bonus clock puzzle and nightly resource budget. They do not test CSS, real pointer delivery or assistive devices. The Mac build also evaluates the signed bundle's scientific modules under JavaScriptCore. Check a real graphical session on your target OS before redistributing. A visual inspection should include a narrow phone, a laptop and a wide display, plus keyboard-only input and reduced motion.

## Reproduce the data

`make research` regenerates the named experiment files, examples and bundled data in place. Run it on a fresh copy if you want to preserve local changes. The full run may take several minutes or longer on a slow CPU. The two prepared Azure aggregates and their chronological partner files, the IBM derived setting counts and the Zurich table are already present. Reingestion instructions and digests for the original inputs are in [data/README.md](data/README.md). Reingestion requires a RAR5 reader for Functions.

The program learners use seeded exploration. The exact proof checker is deterministic for each saved witness. Floating-point search can select different candidates or equivalent rotations on another platform. Compare verified bounds rather than assuming decimal-identical parameters. The C++17 search for the dense matrix is a separate optional [discovery run](docs/all-signals.md#reproduction). The normal research target audits the published candidate on any CPU.

## Build releases

- `make portable` produces a standalone HTML file with embedded fonts, images, data and script integrity hashes. It also puts the identical page in a one-file ZIP for download.
- `make mac` uses Swift, AppKit, WebKit and local ad hoc signing on macOS. Build on the intended architecture. The unsigned-by-a-publisher status must remain clear when sharing this build.
- `make formal` checks the [Lean statements](formal/README.md) with Lean 4.36.0 and its standard library. The rest of the project does not depend on Lean.
- `make paper` requires ReportLab. It typesets the fourteen-page note from the results, source artwork and embedded numerical tables.
- `python3 -m pip wheel --no-deps . -w dist` builds the optional command-line package. The supplied scripts need no wheel.
- `python3 -B -m tools.wheel` uses Python 3.11+ to make a dependency-free wheel without installing a build backend.
- `make source` builds a local redistributable source archive. Nothing is published automatically. The archive includes only [listed files](tools/source-files.txt). Add new distributable sources explicitly and keep the list sorted. Never include private workloads or processor job details.

The [1.0.0 downloads](https://github.com/nazeeh111/Blackout/tree/files-1.0.0) live on a separate files tag in this repository. The source tag is [v1.0.0](https://github.com/nazeeh111/Blackout/tree/v1.0.0). The files tag contains only the final user downloads and checksums. The source archive should have the same files and contents as the source tag. After building the portable game, Apple silicon app, wheel, paper and source archive, run `python3 -B -m tools.check_release` to compare them and generate `dist/SHA256SUMS`. To check a downloaded file independently, compute its SHA-256 digest and compare it with the [published list](https://github.com/nazeeh111/Blackout/blob/files-1.0.0/SHA256SUMS).

## Add a world

1. Use an integer matrix. Preserve all nonzero weights and their signs. The desktop editor accepts magnitudes through 99. The Python API accepts up to 12 signals per side and magnitudes through one billion.
2. Freeze the information supplied at every local decision. Publish the generation seed, how you selected the world, and negative results. A world chosen after looking at outcomes is a discovery case, not a fresh test.
3. Save the optimal local plan and the explicit quantum strategy with the upper certificate. Confirm all three in an independent checker. Test input permutations, a separable control, noise and a delayed-message comparator.
4. Extend the existing tests. Keep hardware, synthetic trials and hypothetical cost calculations distinct. Do not add a remote call or telemetry to an offline play path.

The scientific programs and stage have separate implementations. Python owns exact research witnesses and the command line. The browser recomputes its own edited-world proofs and trace heuristics. Any disagreement in the mathematical limits needs investigation.
