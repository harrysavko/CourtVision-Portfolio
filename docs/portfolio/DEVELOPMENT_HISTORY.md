# CourtVision — Detailed Development History

**Historical development record | Through December 9, 2026**

**Purpose:** Document CourtVision's technical development, experimental decisions, unsuccessful approaches and recoverable implementation history. Historical outcomes are preserved with their original evidence limitations.

## Reading this log

- Complete means the cited historical handoff or terminal record reports completion; user accepted means functional review was reported by the user. It does not imply independent scientific validation.
- A grouped phase is retained as originally documented when individual descendant descriptions cannot be established. Proposed, deferred, failed and unknown entries are not completed features. Revisions and aliases may refer to the same work.
- Early conversations used multiple numbering schemes (including a separate assignment roadmap naming Docker as Phase 14, and another ball-reconstruction roadmap restarting at Phase 1). This log follows the later consolidated research/dashboard roadmap used in the current handoff. Those early labels are not silently merged into it.
- Research coverage is availability, not correctness. Diagnostic benchmark results are not independent generalization. All test counts below are historical and scoped to the named suite.

## Historical dashboard checkpoint — December 9, 2026

| Component | Status / evidence |
|---|---|
| Private application | User accepted eight datasets across five match groups; six private research rallies have unified replay. |
| Real-footage scale | Six rallies, 2,822 active frames; 2,678 raw ball observations (94.9% availability, not accuracy). |
| Regression | 89 dashboard tests passed in 5.75s after iframe migration; 8 earlier Docker ETL tests passed. |
| Preservation | 48 passed, 0 failed, 3 documented limits; 6 original replay hashes, embedded tracking JSON and 31 historically pinned research source files matched. |
| Private launcher | Loopback-only dashboard/replay services, HTTP 206 range and health checks, clean shutdown reported. |
| Public launcher | Successful retry and shutdown recorded after initial port refusal; 7 isolated pages smoke-tested earlier, not full public browser acceptance. Secondary. |
| Research | Experimental ball detection only; independent validation incomplete; 90 clipped near positions in original Wimbledon intentionally missing; no promoted recovery. |
| Vienna | Preserved ETL baseline and separate video/chart modes; alignment not established. |
| Release | No new publication authorized; media and checkpoint distribution rights unresolved; historical audit scope limited. |

## 1. Original ETL and early ball tracking

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `1–12` | Historical complete; numbering gap | Original CPU ETL, extraction of tracking records, cleaning, court projection, movement and event-derived statistics, persistent CSV/JSON output and tests. Individual numbered descriptions not recovered. |
| `13.1` | Complete | Repository investigation; searched for previously proposed background suppression, which lacked implementation evidence. |
| `13.2` | Complete | Checked compatibility of the isolated temporal detector environment. |
| `13.3` | Complete | Implemented isolated WASB adapter and runner, keeping ETL untouched. |
| `13.4` | Complete | Controlled synthetic smoke tests for WASB integration. |
| `13.4O` | Historical complete | Real-footage inference and evaluation workflow; exact lettered descendants not individually recovered here. |
| `13.5` | Complete | WASB and TrackNetV2 comparison on annotated development/diagnostic data. |
| `13.5C` | Complete | TrackNetV2 integration. |
| `13.5D` | Complete | Combined detector benchmark. |
| `13.5D.2` | Complete | Final combined benchmark; pool of 408 frames, 390 visible; results diagnostic, not independent validation. |
| `13.6` | Complete | Complementarity and failure analysis; found limited useful complementary TrackNetV2 detections; deferred fusion. |
| `13.7A` | Complete experiment | Cached candidate recovery with temporal anchors, short-gap and ambiguity gates; 5 added predictions. |
| `13.7B` | Rejected | Scored recovery: 2 correct, 2 false, 1 uncertain; 50% incremental confirmed precision. |
| `13.7C` | Complete diagnostic | Investigated localization residuals; simple neighbor thresholds also flagged correct predictions, so deferred filtering on that evidence alone. |
| `13.7D` | Complete diagnostic | Inspected heatmap responses; 38/45 unresolved visible frames had local peak at most 0.05; motivated overlap rather than blindly lowering thresholds. |
| `13.7E` | Complete | Evaluated overlapping three-frame windows and context aggregation. |
| `13.7E.4` | Complete | Full overlapping inference runner verified; preserved original frozen source and staged changes. |
| `13.7E.5` | Complete | Combined 1,212 context maps across 408 diagnostic frames; froze combined predictions and candidates. |
| `13.7E.6` | Complete | Scored context aggregation alternatives, including maximum, mean, consensus, middle and original. |
| `13.7F` | Experimental selection | Selected maximum decoding at 0.50 (96.71% confirmed precision, 82.82% recall, 4.49 px RMSE); no production promotion. |
| `13.8` | Complete experiment | Accuracy-first outlier filtering and guarded reconstruction; strict per-rally and pooled promotion criteria not satisfied; preserved raw baseline. |
| `13.8I` | Complete with limitation | Portable runner and Windows migration; CUDA smoke passed; strict historical Mac/Windows parity failed. |
| `13.8J` | Historical handoff | Prepared Phase 13.9 export and migration handoff (earlier conversation record). |

## 2. Fresh footage / parallel Windows research

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `13.9A` | Complete | Exported historical research context, source and artifacts; 17 historical pins and 9 payload hashes verified. |
| `13.9B.1` | Complete | Frozen prospective validation protocol. |
| `13.9C` | Complete | Acquired six clips across three matches and surfaces for research. |
| `13.9D.1` | Complete | Codec/frame audit on Windows CPU and GPU environments. |
| `13.9D.2` | Complete with limitation | Prediction-blind sampling provenance recorded; rights and some provenance unresolved. |
| `13.9D.3` | Complete | Immutable candidate registry, separate from inference authorization. |
| `13.9D.4` | Complete | Marked active rally boundaries in corrected preview; not yet persisted at that checkpoint. |
| `13.9D.5A` | Historical reference | Boundary persistence/freeze work referenced in later handoff; exact substep evidence incomplete. |
| `13.9.1–9` | Complete, grouped | Migration, export, prospective protocol, footage acquisition, audit and boundary selection under later numbering. |
| `13.9.10` | Complete | Froze selected active boundaries: 4,017 total source frames, 2,822 active. |
| `13.9.11` | Complete | Separate fresh-challenge execution registry. |
| `13.9.12` | Complete record | Documented research usage/authorization; not blanket redistribution permission. |
| `13.9.13` | Complete | First Windows CUDA capture. |
| `13.9.14` | Complete | All six Windows CUDA captures. |
| `13.9.15` | Complete | First clip Windows CPU control. |
| `13.9.16` | Complete | Prediction integrity and paired Windows CPU/CUDA parity passed; does not reverse historical cross-platform mismatch. |
| `13.9.17` | Complete | Frozen outlier filtering: 18 tracks, 12,051 rows; 12 raw positions rejected, none added. |
| `13.9.18` | Complete experiment | Guarded reconstruction: 203 gaps evaluated, 10 accepted, 17 added positions; accuracy unscored. |
| `13.9.19.1` | Partial/superseded | Collected 420 first-clip draft labels before revising sample design. |
| `13.9.19.2` | Paused | Revised random sampling; five-clip Mac plan frozen; full Windows plan not confirmed. |
| `13.9.19.3` | Partial | 200 Mac draft annotations collected and structurally checked; desktop import and last 30 nominal samples pending. |
| `13.9.19.4–5` | Not confirmed | Planned freeze of random truth and separate targeted audit; not required for accepted Mac dashboard. |
| `13.9.20` | Deferred | Weighted accuracy evaluation not started in recovered checkpoint. |
| `13.9.21` | Deferred | Final independent research selection; no strict promotion. |
| `13.10` | Not confirmed | Proposed justified integration and final tests; original ETL default retained. |

## 3. Synthetic dashboard foundation

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `14.1` | Complete | Match overview, player comparison, shot table and quality timeline; build/visual review and 2 tests. |
| `14.2` | Complete | Spatial analytics, player filters, frame sliders, raw position rendering, heatmaps and CSV export; 8 tests. |
| `14.2.2.2.2` | Unresolved identifier | Explicitly requested example of deep numbering; exact historical task and status not found in recovered records. Do not infer from parent phase. |
| `14.3` | Complete | Synthetic PTS-aligned video playback, player/ball overlays, stepping and candidate-shot seek; 214 decoded PTS, 17 tests. |
| `14.4` | Complete | Advanced movement and shot analytics, gap-aware trajectories, interval selection and linked playback; user confirmed three interactions. |
| `14.5` | Complete historically | Quality audit for observed/reconstructed/rejected/missing states and provenance; earlier package had 26 Python tests and 3 JS scripts in assistant environment; later handoff confirms acceptance, exact Mac count not recovered. |

## 4. Real footage playback, court calibration and player analytics

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `14.6.1–3` | Complete, grouped | ETL preflight and controlled ball adapter; no real-ball validation. |
| `14.6.4` | Complete (r3) | Private real footage playback; verified source/proxy timeline and decoded-frame callback behavior. |
| `14.6.5.1–2` | Complete, grouped | Player/court audit and manual court landmark calibration. |
| `14.6.5.3.1–4.2` | Complete, grouped | Detection and association; provisional player tracks, not independently validated identity. |
| `14.6.5.3.4.3` | Complete | Structural and visual continuity review. |
| `14.6.5.3.4.3.1` | Complete | 888/888 detection joins, 444 assignments per side; 90 near edge-clipped observations identified. |
| `14.6.5.3.4.4.1–6` | Complete, grouped | Sample references, comparison, amendments, consecutive camera and court error checks; precise allocation among six steps not recovered. |
| `14.6.5.3.5` | Frozen | Experimental player configuration frozen; detector-box bottom centers are proxy feet. |
| `14.6.5.4.1–5` | Complete, grouped | Movement diagnostics, smoothing comparison, sensitivity, freeze and analytics dataset. |
| `14.6.5.5.1` | Complete | Built player overlay, preserved authoritative movement payload. |
| `14.6.5.5.2` | Complete | Active-interval browser review. |
| `14.6.5.6.1-r3` | Complete | Versioned court view and position-frequency overlays; accepted screenshot and later evidence capture. |
| `14.6.5.6.2` | User accepted | User confirmed functionality; individual early checklist details not independently recorded. |
| `14.6.5.7.1.1` | Complete | Read-only revision-3 evidence and clipping inventory. |
| `14.6.5.7.1.2` | Complete | Visual review of clipped-player cases. |
| `14.6.5.7.2.1` | Complete | Controlled artificial truncation of fully visible detector boxes. |
| `14.6.5.7.3.1` | Complete experiment | Geometry-based box/foot recovery comparison. |
| `14.6.5.7.3.2` | Complete experiment | Temporal recovery comparison. |
| `14.6.5.7.3.3` | Complete experiment | Fixed-boundary recovery comparison. |
| `14.6.5.7.3.4` | Complete investigation | Evaluate candidate recovery in existing court-coordinate system. |
| `14.6.5.7.3.4.1` | Complete | Verified all 11 frozen calibration/config pins. |
| `14.6.5.7.3.4.2` | Complete | 354/354 development projection parity; 10 unused court landmarks RMSE 0.0823 m (not player physical accuracy). |
| `14.6.5.7.3.4.3` | Failed then corrected | Reporting consumed a generator twice; no first output. r1 corrected report, passed 3 checks and historical metric parity. Anchor-height linear development proxy RMSE 0.111829 m vs boundary 0.155823 m; no held-out or physical truth claim. |
| `14.6.5.7.3.4.4` | Complete diagnostic | Actual clipped frames had insufficient development-support overlap; 0/90 met all descriptive checks. No recovery accepted. |
| `14.6.5.7.3.5` | Closed/rejected | Rejected clipped-box recovery without promotion. 90 near positions remain missing, 798/888 eligible positions; preserve gaps. |
| `14.6.5.7.4` | Not implemented | Conditional actual clipped-frame estimation was not justified. |
| `14.6.5.7.5` | Not implemented | Conditional inferred-position analytics layer not justified. |

## 5. Synthetic interoperability and Mac ball recovery

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `14.6.6.1` | Complete | Located prior synthetic sources and dashboard archives. |
| `14.6.6.2` | Complete | Verified six legacy source files; inventoried 56 legacy tests without rerun. |
| `14.6.6.3` | Complete | Ball export contract; 37 cumulative new tests. |
| `14.6.6.4` | Complete | CSV adapter; 72 cumulative new tests. |
| `14.6.6.5` | Complete | Player-position contract; 117 cumulative new tests. |
| `14.6.6.6` | Complete | Movement payload preservation; 147 cumulative new tests. |
| `14.6.6.7` | Complete | Unified timeline contract; 167 cumulative new tests. |
| `14.6.6.8-r1` | Complete | Synthetic interoperability package verified from clean archive; 167 tests; real ingestion explicitly disabled. |
| `14.6.7.1` | Complete | Mac inventory: eight pins, four prediction CSVs, 13 manifests; no reusable shared-clip predictions. |
| `14.6.7.2` | Complete | Frozen Mac protocol: 40 sample frames and gates before label access. |
| `14.6.7.3.1` | Complete | Source audit: 10 source pins, two config pins, 13 manifests. |
| `14.6.7.3.2` | Complete | OpenCV/FFmpeg/annotation decoded identity and exact PTS across 607 frames. |
| `14.6.7.3.3-r1` | Complete | Mac CPU capture, 605 passes, 1,815 context maps, 203 original windows, 3 tests; isolated compressed map cache. |
| `14.6.7.3.4` | Complete | Froze three raw and three filtered tracks; 1,821 rows in each group, 1,568 candidate rows, 5 tests. |
| `14.6.7.4` | Complete evaluation; failed gates | 40 verified annotations, 240 comparisons, 36 metric records, 6 tests; all six variants failed overall accuracy gates. |
| `14.6.7.5.1` | Complete | Real Mac ball adapter: 12 tests, 1,821 frame records and 1,568 candidates; ordinary ball display disabled pending experimental layer. |
| `14.6.7.5.2` | Failed safely | Malformed historical SHA literal caused preflight failure before player export. |
| `14.6.7.5.2-r1` | Failed safely | Corrected digest; 34 pins and 888 joins passed; identity literal assumption failed. |
| `14.6.7.5.2-r2` | Complete | Real player adapter/export, 13 tests; prior failures preserved. |
| `14.6.7.5.3.1` | Complete | Read-only inventory of six pinned exports, common timeline and differing decoder provenance. |
| `14.6.7.5.3.2` | Complete | Unified real timeline: 17 pins, 17 tests, 607 joins, 1,821 ball and 888 player records. |
| `14.6.7.6.1` | Complete | Inspected five pinned dashboard/timeline artifacts, two archives, seven court sources and actual renderer hooks. |
| `14.6.7.6.2` | Complete | Integrated timeline with accepted player/video view; 15 pins, 11 Python tests, 12 JS assertions. Ball coordinates not yet embedded. |
| `14.6.7.6.3` | User accepted | All nine browser checks passed; synchronized diagnostic card visible at frame 481. |
| `14.6.7.6.4` | User review | Private visual review; user reported functionality, persisted files later verified by 6.5. |
| `14.6.7.6.5` | Complete | Experimental native-image ball overlay; 9 new Python tests, JS syntax and preserved original executable JS; user reported working. |
| `14.6.7.6.6.1` | Complete | Top-down geometry diagnostic: 15 frozen pins, 798 player proxy comparisons, 444 active ball projections. |
| `14.6.7.6.6.2` | Complete | Versioned optional ground-ray layer: 13 pins, 10 Python tests, 19 JS assertions. 281/444 displayable rays; no true airborne XY claim. |
| `14.6.7.6.6.3` | User accepted | All nine browser checks passed: independent overlays, seek, pause, missing/outside cases and active boundaries. |

## 6. Professional real-footage interface and six-rally integration

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `14.7.1` | Historical work | Professional layout and controls contract; exact independent acceptance evidence not recovered for this substep. |
| `14.7.2` | Complete | Professional Wimbledon renderer, frozen and reused as original reference. |
| `14.7.3` | Complete historically | Browser acceptance of professional renderer, per current handoff. |
| `14.8.1–14.8.2.2` | Historical complete, grouped | Extended frozen playback/detector artifacts to five additional rallies, including multi-ball playback proxies; precise earlier subdivision not recovered. |
| `14.8.3.3` | Complete | Camera registration for 2,378 new active frames: 1,313 fixed and 1,065 compensated; exact decoder/PTS checks. |
| `14.8.3 association (r1/r2)` | Failed then corrected | Initial association stopped at Roland Garros seed gate; corrected reversed near/far labels in separate r2; 4,755/4,756 assignments, one ambiguous, 75 clipped feet; exact association subphase ID not established in recovered handoff. |
| `14.8.3.4` | Complete | Multi-clip analytics: centered ±0.12 s smoothing within supported segments, sample-count heatmaps, no gap bridging, experimental ray. |
| `14.8.4` | Complete | Unified six-rally HTML dashboard; preserved original Wimbledon renderer and per-clip payloads; separate ball controls and real proxy PTS. |
| `14.8.5` | User accepted | Integrity passed, all six rallies integrated, original Wimbledon and Git preserved; visual review accepted. |

## 7. Containerized ETL submission and portfolio separation

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `15.1` | Complete audit | Reviewed staged inventory, Dockerfile, public sample, tests, credits, history and private-file exclusions. |
| `15.2–15.2.2` | Complete, grouped | Rancher Desktop/Moby environment and Docker build context reviewed; CPU-only public ETL dependencies. |
| `15.3` | Complete | Built staged-only ARM64 Docker snapshot. |
| `15.4` | Complete | Offline Docker sample run; five persisted outputs byte-matched expected files. 214 synthetic frames, 428 player records, 5 candidate events, 649 CSV records; observed ETL time 0.027 s. |
| `15.5` | Complete | 8 Docker ETL tests passed in 0.21 s on tested image. |
| `15.6` | Complete | README, credits, commands, output descriptions and repository review. |
| `15.7` | Complete | Revised release architecture diagram to show public synthetic input, container boundary and host persistence. |
| `15.7.1` | Complete | Approved revised SVG and README in isolated release snapshot. |
| `15.7.2` | Complete historically | Documentation and diagram review complete; precise separate action not recovered. |
| `15.8` | Complete scoped audit | 28 intended files, deterministic synthetic generator, no private assets detected in reviewed inventory; heuristic credential screen only. |
| `15.9` | Complete | Clean ARM64 build and pip check; no broken requirements; AMD64 not tested at checkpoint. |
| `15.10` | Complete preparation | Compared dependency freezes, staged 28 audited files in separate publication clone; whitespace issue found. |
| `15.10.1` | Complete | Removed extra trailing LF from generator; staged whitespace check passed. |
| `15.10.2` | Historical blocker | Repository rename command blocked because gh unavailable. Later evidence establishes separate portfolio clone and submission tag; precise intermediate rename/commit steps not recovered. |
| `15 later / 16–17` | Numbering gap | Later conversation summaries describe submission, AWS execution and separate portfolio clone as completed. Exact phase mapping, cloud metrics, package details and grade not certified by recovered primary evidence. |
| `18 (portfolio setup)` | Complete foundation | Portfolio branch separate from submitted ETL, private Vienna data/replay import, original and synthetic data-layer routing, architecture and research pages. Exact pre-18.2.1 child numbering not recovered. |

## 8. Current unified Streamlit dashboard

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `18.2.1` | Complete | Central registry: 8 rally datasets, 5 match groups; private research and ETL datasets separated. |
| `18.2.2` | Complete | Global match/rally selection and registry-driven replay. |
| `18.2.2.4` | Complete after correction | Installed selectors: 8 focused tests pass; full suite initially 53 pass/1 fail due outdated public selector expectation. Updated test; 54 pass. |
| `18.2.3.1` | Complete | Research movement summary analytics; 9 focused tests, 63 dashboard tests pass. |
| `18.2.3.2` | Complete | Detailed player paths, heatmaps and cumulative distance; 9 focused tests, 72 dashboard tests pass; all five newer movement chart generations passed. |
| `18.2.3.3.1` | Complete | Read-only context collection, pre-install source and schema inventory. |
| `18.2.3.3 (first attempt)` | Failed safely | Assumed all replay HTMLs used cvBallReviewData; five newer schemas failed preflight, no writes. |
| `18.2.3.3.2–7` | Complete as integrated delivery | Historical proposed sequence: adapter, coverage, recorded-event availability, trajectory/timeline, integration/tests, visual review. Delivered by corrected r1; no claim of independently executed substeps. |
| `18.2.3.3-r1` | Complete | Dual-format adapter supports legacy cvBallReviewData and newer data.rows[].ball.raw_xy; all six pinned inputs verified; 85 dashboard tests pass in 5.27s. Raw ball coverage only; unsupported shot metrics N/A. |
| `18.2.4.1` | Complete | Inspected actual legacy and newer renderer PTS/frame hooks read-only. |
| `18.2.4.2` | Complete | Six private derivatives with confirmed-frame analytics and availability cursor; frozen originals retained. |
| `18.2.4.3` | User evidence | Representative screenshots show matching confirmed Wimbledon frame 138 and US Open frame 179 across court and analytics. |
| `18.2.4.3.1` | User evidence | Substep reference in current handoff; still-image synchronization review, not separate playback recording. |
| `18.2.4.4` | Complete | Streamlit routing selects derivative with original fallback; 89 tests in 5.61s. |
| `18.2.4.5` | User accepted provisionally | User reported integration working; later full eight-dataset acceptance explicit. |
| `18.3.1` | Complete | Moved live metrics strip above video. |
| `18.3.1.1` | User evidence | Screenshot shows matching frame 153 and compact live strip. |
| `18.3.2` | Complete | Registry competitor names in overlays, cards and controls. |
| `18.3.2.1` | User evidence | Court legend still Far/Near in screenshot, later corrected. |
| `18.3.3` | Complete | Shared chart/metric styling, controlled fixture preserved traces, geometry and gaps. |
| `18.3.3.1` | User evidence | Overview, player and ball analytics screenshot review. |
| `18.3.4` | Complete with test limitation | Wider layout, named court legend, standalone replay link, taller iframe; controlled Chromium timeout, subsequent real browser evidence accepted. |
| `18.3.5` | Complete | Final interface review and 89 tests in 5.25s (also 5.22s recorded). |
| `18.4.1` | Complete | Installed unified local launcher; initially refused occupied port without killing unrelated processes. |
| `18.4.2` | Complete | Private launcher startup: HTTP 206 byte range, dashboard health; old iframe deprecation warning noted. |
| `18.4.3` | Complete | Control+C stopped owned processes and removed temporary mounts; both ports released in lsof output. |
| `18.5.1` | Complete | Migrated deprecated iframe to st.iframe; 89 tests in 5.75s. |
| `18.5.2` | User accepted | All 8 rally datasets accepted for playback, seeking, switching and applicable analytics; synthetic charts only, Vienna modes separate. |
| `18.5.3` | Complete scoped audit | 48 checks passed, 0 failed, 3 limitations. Six frozen original HTML hashes and embedded tracking JSON preserved; 31 pinned research files match; 29 protected submission paths match, .gitignore documented exception. |
| `18.5.4` | Complete scoped screen | 7/7 isolated synthetic pages passed. Local heuristic scan raised one block/two reviews; no broad release authorization. |
| `18.5.4.1` | Complete review | Identified synthetic fixture marker and historical architecture image findings. |
| `18.5.4.2` | Complete review | Fixture fingerprint matched known artificial data; first zsh historical blob command failed. |
| `18.5.4.2.1` | Complete correction | Corrected historical image extraction and reviewed image, no visible sensitive material; rights still separate. |
| `18.5.4.3` | Complete | Installed isolated public mode; sole historical image blob matched reviewed filename; private path preserved. |
| `18.5.4.4` | Initial failure then successful retry | Public launch first refused port 8502; later transcript shows empty listener check, successful public startup, isolated private roots and clean shutdown. Private startup then passed again. Public browser acceptance not established. |
| `18.5.5` | Complete documentation | Private acceptance record created; no new execution; subsequent transcript correction supersedes outdated port status. |

## 9. Final project documentation and dashboard closeout

| Phase | Status | Brief implementation / outcome |
|---|---|---|
| `19.1` | Draft complete | Research-first README separate from original repository; not installed. |
| `19.2` | Complete artifact | Full-system architecture diagram PNG and SVG downloaded by user; original ETL diagram untouched. |
| `19.3` | Complete artifact | Historical research methodology, metrics, rejection rationale, attribution, limitations and launcher status correction. |
| `19.4` | Complete artifact | Private screenshot evidence pack and walkthrough. User subsequently deprioritized speaking/interview materials; do not pursue further. |
| `19.5` | Complete within recoverable scope | Reconstructed development log, deepest recovered phases and evidence; explicit historical gaps; no runtime changes. |
| `19.6` | Deferred by user | Prior résumé/interview step no longer a priority; skip unless explicitly requested. |
| `19.7` | Next, proposed narrowed scope | Dashboard-only final closeout: reconcile application documentation and existing System Architecture/Research pages with completed project; targeted read-only inspection only where needed; no new publication or model work. |

## Historical gaps and reconciliation rules

- Exact subphase descriptions for Phases 1–12, portions of 13.4/13.5/13.8, most 14.1–14.5 descendants (including 14.2.2.2.2), earlier 14.8 steps, submission follow-on numbering, and pre-18.2 portfolio steps remain incomplete. Older handoff names can guide targeted retrieval later, but an absent identifier must not be filled with a fabricated task.
- Historical records were reconstructed from available documentation and execution evidence. This log does not certify exhaustive recovery of every development phase.
- In particular, 13.9.19–21 Windows work remains optional research; its incompleteness is not a dashboard blocker. The current project is not a validated real-time detector service.
- The later terminal transcript establishes public launcher startup/shutdown after the earlier port refusal. It supersedes the older handoff's unresolved startup status; no fresh test is warranted for private-dashboard completion.
- Historical submission preservation was verified locally. No course grade or current remote repository state is inferred from that evidence.

## Final hosted application and portfolio release

Following the historical development stages above, CourtVision
was deployed as an authenticated Azure-hosted application.

The final application completed hosted visual acceptance,
media security verification and runtime resource verification.

Final release preparation preserved:

- 120 passing ETL and research tests.
- 88 passing dashboard tests.
- 6 passing media-service tests.
- 214 passing tests in total.
- 3 expected skips and 23 passing subtests.
- Six aggregate research tables containing 202 records.
- All seven approved research fingerprints.
- Verified Docker packaging and deployment non-root execution.

The public repository provides the original engineering work,
experimental research implementation, aggregate research results,
documentation and reproducible ETL fixtures.

The flagship hosted application is:

https://courtvision.northcentralus.cloudapp.azure.com/

Broadcast footage, restricted replay payloads, private research
assets and unapproved pretrained checkpoints are not distributed
through this repository.

For the final release summary, see
[Development log](DEVELOPMENT_LOG.md) and
[Release verification](RELEASE_VERIFICATION.md).

Historical private source records are retained separately.
Deployment does not establish independent detector accuracy
or resolve previously unsuccessful research validation gates.
