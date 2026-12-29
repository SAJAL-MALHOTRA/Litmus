# ADR-0004: Minimal Protocol Adapters & Entry-Point Plugin Boundaries

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Supporting every agent framework, MCP capability, A2A transport feature, and domain-specific research metric inside core quickly bloats maintenance surface and degrades reliability.

## Decision

1. Pipeline integrations use minimal, documented HTTP/JSON-RPC contracts (`raw`, `echo`, `retrieval`, `rag`, `agent`, plus intentionally scoped Streamable HTTP `mcp` and blocking text `a2a`).
2. Domain-specific scorers extend Touchstone via standard Python `touchstone.scorers` entry points rather than modifying core runner code.
3. All known protocol omissions and proxy boundaries (such as `touchstone.embodied` offline frame-matching proxies vs. Habitat HL-SR) are explicitly declared in `CONTEXT.md` and output metadata.

## Consequences

- **Positive:** Keeps core contracts stable and auditable; lets adopters wrap Touchstone behind a thin CI adapter allowlisting only mature targets/scorers.
- **Trade-off:** Full MCP session resumption/resources and async A2A task polling remain outside core until justified by production demand.
