# Azure Deployment

## Overview

CourtVision was deployed to Microsoft Azure as a separately
controlled application environment.

The hosted system combined interactive analytics, experimental
research presentation and synchronized media replay.

The public repository is independent of this deployment and
does not require access to its infrastructure or private data.

## Infrastructure

The historical hosted configuration used:

| Component | Configuration |
| --- | --- |
| Cloud provider | Microsoft Azure |
| Compute | Standard B2pts v2 virtual machine |
| Architecture | ARM64 |
| CPU | 2 virtual CPUs |
| Memory | 1 GiB RAM |
| Operating system | Ubuntu 24.04 |
| Container runtime | Docker and Docker Compose |
| Service count | Four |

This configuration was selected as a resource-conscious
environment for a student engineering demonstration.

No commercial-scale workload or throughput claim is made.

## Service architecture

    Authenticated browser
             |
           HTTPS
             |
           Caddy
             |
       Nginx gateway
          /     |
         /      |
    Dashboard   Replay service
         |      |
    Analytics   Controlled media

| Service | Responsibility |
| --- | --- |
| Caddy | HTTPS termination and authentication |
| Nginx gateway | Internal application and media routing |
| Streamlit dashboard | Interactive analytical application |
| Replay service | Controlled delivery of permitted media |

The reverse proxy was the externally exposed application
entry point. Backend application services remained internal.

## Container deployment

The dashboard and replay components used a separately
maintained deployment image.

Application packaging included explicit build-context
allowlists and non-root runtime execution.

Restricted analytical and media artifacts were supplied
through controlled runtime mounts rather than distributed
with the public demonstration.

## Runtime resource management

The deployment was operated on a VM with 1 GiB RAM.

A historical post-activation memory snapshot reported
approximately 394 MiB of available memory and no swap.

That observation describes one measured runtime state.
It does not establish peak workload capacity, concurrent
user capacity or sustained playback performance.

## Deployment verification

Historical deployment acceptance included application health,
browser presentation, media security and runtime resource
verification.

The public release candidate separately passed its local
Docker builds, application startup and regression tests.

The hosted and public release environments are not
represented as identical configurations.

## Public reproduction

Use the Docker instructions in the [README](../../README.md)
to reproduce the public synthetic demonstration.

The hosted infrastructure is not required.

This document intentionally omits deployment credentials,
addresses, private endpoints, infrastructure identifiers
and restricted media paths.

See [Security and Release Isolation](SECURITY.md).
