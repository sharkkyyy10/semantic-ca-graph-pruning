# Semantic CA Graph Pruning

> One graph, every level of detail.

Work in progress. Nodes whose neighbourhoods look alike are collapsed into super-nodes, level after level, so a
retrieval system can ask for "the graph at 400 tokens" and zoom in where the question is. See
[docs/BUILD_PLAN.md](docs/BUILD_PLAN.md) for the plan.

## Development

```bash
bash scripts/setup.sh   # once
bash scripts/check.sh   # the quality gate, before every commit
```

## Licence

MIT
