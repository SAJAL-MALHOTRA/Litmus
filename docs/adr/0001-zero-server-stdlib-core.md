# ADR-0001: Zero-Server, Single-Dependency Core

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Many LLM evaluation frameworks ship a web server, database stack (Postgres/ClickHouse), provider SDK wrappers, and heavy scientific dependency trees. Teams adopting an eval tool in CI frequently abandon heavy platforms due to self-hosting friction, dependency conflicts, and vendor lock-in.

## Decision

Touchstone keeps `pydantic>=2.6,<3` as its **only runtime dependency**. All HTTP transport, JSONL/SQLite persistence, concurrency, statistical inference (`statistics.NormalDist`, `math.comb`), and static HTML report generation are implemented in Python's standard library.

## Consequences

- **Positive:** Trivial installation in isolated CI runners (`< 2s`), minimal supply-chain and license risk (MIT), easy internal forking/mirroring, and zero server maintenance.
- **Trade-off:** Interactive multi-user team dashboards and live production log ingestion are explicitly out of scope; Touchstone outputs portable Markdown, JSONL, SQLite, and single-file HTML artifacts instead.
