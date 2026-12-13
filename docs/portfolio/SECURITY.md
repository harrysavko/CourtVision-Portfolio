# Security and Release Isolation

## Security boundaries

CourtVision separates the public demonstration from the
restricted research and hosted media environments.

The public repository is intended to contain original
application code, synthetic data, approved aggregate research
and appropriately reviewed documentation.

Authentication is not a substitute for permission to
redistribute third-party media.

## Historical hosted controls

The hosted architecture included:

- HTTPS termination through Caddy.
- HTTP-to-HTTPS redirection.
- Password-based authentication using bcrypt password hashes.
- Let's Encrypt certificate management.
- Removal of the Authorization header before upstream proxying.
- Internal-only dashboard and replay service routing.
- Read-only restricted asset mounts.
- Non-root application-image execution.
- Response headers addressing caching, content-type sniffing
  and referrer behavior.

These controls describe the historical deployment architecture,
not a guarantee against every possible security vulnerability.

## Media access

The replay service was designed to deliver permitted media
through controlled routes.

The implementation supported HTTP byte-range requests
needed for browser-based video playback and seeking.

Unlisted media was not intended to be publicly accessible.

Historical local verification included byte-range delivery
and rejection of an unlisted private file.

Hosted media security acceptance was subsequently reported.
Detailed hosted request traces are not reproduced here.

The public release excludes the underlying restricted media.

## Container build security

Dedicated Docker ignore files restrict each build context.

The root Docker ignore policy denies files by default.

The public deployment image contains the approved aggregate
research files and synthetic demonstration data.

The verified public application container runs with
UID and GID 10001.

## Public release exclusions

The release excludes credentials, private environment
configuration, restricted footage, frame-level annotations,
model checkpoints and cached research predictions.

Repository publication requires a separate content and
attribution review.

## Verification limitations

The release checks provide evidence for the specific
behaviors exercised during testing.

They do not constitute a comprehensive penetration test,
formal security certification or production security audit.

Future deployments require their own credential management,
security updates, infrastructure configuration and verification.
