# Software requirements specification

## Boundary

A single trusted researcher operates a local browser, a Python server and optional training tools. Participants control whether their voice enters the research corpus. There is no multi-user authentication. The portable HTML demonstration has a smaller scope.

| ID | Requirement and acceptance condition | Verification |
|---|---|---|
| F01 | Record or import a clip, pause, resume, remove and play it. A denied microphone must leave upload available. | Manual browser test |
| F02 | Validate size and duration. Invalid WAV or silent data must produce an error. | Core tests |
| F03 | Identify the selected method. Reject unavailable weights, return a job ID otherwise and expose progress or failure. | Service tests plus full API test |
| F04 | Export the generated WAV and support A/B playback with independent speed. | Manual browser test |
| F05 | Plot input and output features derived from waveform samples. Mark uncertain pitch. | Synthetic pitch test plus visual inspection |
| F06 | Require consent before collection and block duplicate pairs and clipping. | Core tests |
| F07 | Export a ZIP with two files per pair and one metadata row. Support CSV and JSON metadata. | Core tests |
| F08 | Keep history off by default. Deletion removes metadata and files. | Core tests |
| F09 | Compare three trainable mappings using the same split, enable checkpoints and resume. | Full dependency tests and supervised experiment |
| F10 | Offer Hindi regeneration separately. Never replace a missing model with another. | Test installed models with consented audio |
| F11 | Display device, model availability and recorded metrics. Missing results stay unevaluated. | Manual review |
| F12 | Permit Hindi and English navigation and a light or dark display. | Manual desktop and mobile checks |

## Quality constraints

Keep inference off the HTTP event loop. Bound the waiting queue and input size. Treat model and corpus files as sensitive local data. Use random identifiers, server-generated paths and a trusted loopback host. Persist history only on explicit opt-in. Ensure an error cannot create a partial pair during normal exception handling. Clinical use, hostile multi-user access, adversarial file analysis and a real-time latency guarantee are out of scope.

## Release checks

A research release requires documented model versions, consenting speakers, a frozen split and reproducible held-out measurements. A public product would additionally require authenticated per-user access, rights review, abuse prevention and retention enforcement. See PROJECT_STATUS.md for the actual verification state.
