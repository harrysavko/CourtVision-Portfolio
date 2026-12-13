# Release Candidate Verification

Verification date: December 13, 2026.

| Check | Result |
| --- | --- |
| Fresh ETL Docker build | Passed |
| ETL and research tests | 120 passed |
| Synthetic pipeline execution | Passed |
| Five-file output parity | Passed |
| Fresh application Docker build | Passed |
| Application execution | Non-root UID/GID 10001 |
| Dashboard server health check | Passed |
| Dashboard tests | 84 passed |
| Expected dashboard skips | 3 |
| Dashboard subtests | 23 passed |
| Media service tests | 6 passed |
| Total passing tests | 210 |
| Public research tables | 6 |
| Aggregate records | 202 |
| Research fingerprints | 7/7 matched |

The test suites were executed separately.

The total of 210 passing tests excludes the expected skips
and separately reported subtests.

## Approved research fingerprints

| File | SHA-256 |
| --- | --- |
| development_methods.csv | aa39f3a58ea17d04fb1583db5d997d9d13696585a9c2503b46fd26c24e6adf80 |
| phase13_8_acceptance.csv | d8c39adb64a584da27047cb56b149402aad0deadc1d13d6b4b04ea47cef70e3a |
| phase13_8_decisions.csv | 8ceb0ba6dc60ee7faee9288c36d633a01606ef98be377296ee4b148a2dc237d3 |
| phase13_8_metrics.csv | 340164186a1cdc98d3341df3a341ef44bcfbda0541568d496886b51a4c954f4a |
| pool_methods.csv | 1e316aab555a418a12311d72d950313aa59e1b5d9bb5d60dab9e3f762b0ba024 |
| reconstruction.csv | 3c32969cacb135eb5a141b87565fbf4bfd4187b38481d864dc5c890910103f02 |
| research_manifest.json | bbba89b5c5c9c01241425f1332c2f58f561ecc502686d29a3971aca7b75bcc8d |


## Scope

The verification establishes tested software behavior and
artifact integrity.

The dashboard health check is not full browser-level acceptance.

Automated testing does not establish independent model accuracy,
commercial scalability or real-time performance.

## Release isolation

The release candidate was verified in an isolated workspace.

The original workspaces and live Azure deployment were unchanged.

GitHub publication requires separate explicit authorization.

## Public replay upgrade — December 13, 2026

Phase 20.4.10.6 extended the public application with synchronized
browser-side schematic replay.

The post-upgrade regression results were:

| Suite | Passed |
| --- | ---: |
| ETL and research | 120 |
| Dashboard | 88 |
| Media service | 6 |
| Total | 214 |

Three expected skips and 23 passing subtests remained unchanged.

Four additional dashboard tests covered public replay behavior.

The updated application image passed construction, non-root
execution, research fingerprint verification and server startup.

The public showcase container had zero runtime mounts.

The original 210-test results above are retained as the
pre-upgrade baseline.

Full browser interaction verification is separate from these
automated results. No independent tracking-accuracy claim is made.
