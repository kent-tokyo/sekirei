# Release records

- [Archived release manifests](manifests/README.md): verified publication
  metadata and artifact hashes for earlier releases.
- [Historical USI smoke transcripts](transcripts/README.md): captured sessions
  from older releases. The one transcript used by current CI remains in
  `scripts/fixtures/`.
- [WASM npm distribution](npm_wasm.md): release package and current
  verification contract.
- MCP Bundle: after the GitHub Release exists, run the `MCP bundle` workflow
  with `release_tag=vX.Y.Z`; it attaches `sekirei-X.Y.Z.mcpb` and its
  `.sha256` to that release and lists it in the official MCP Registry
  ([MCP server](../mcp.md)).
