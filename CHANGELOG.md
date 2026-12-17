# Changelog

Notable user-facing changes are recorded here.

## [Unreleased]

### Changed

- Updated GGML to v1.3.0; enabled fused FastConformer attention and runtime
  x86 CPU dispatch, and reduced encoder graph-metadata reservation.
- Standardized Windows builds, installation, and timestamped build logs.
- Updated model tools to use separate local storage for source checkpoints and GGUF files.
- Updated project licensing and documentation.

### Added

- Added Windows CPU build and test workflow.
- Added native, exact-source Nemotron RNNT `.nemo` to Q8_0 GGUF conversion.

### Fixed

- Corrected the model-storage defaults used by download and conversion tools.
