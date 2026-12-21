import unittest

from causal_guard.chunking import CHUNK_STRATEGIES, chunk_text
from causal_guard.mapg import MAPGBuilder
from causal_guard.schema import RuntimeEvent

SAMPLE_TEXT = """# Release notes

The staging migration validates tenant schemas before deployment. It preserves audit records and checks rollback readiness.

## Inventory

The inventory service reports staging-east as an isolated test environment. Production resources must never be modified by staging automation.

```python
def validate_environment(name):
    return name.startswith("staging-")
```

The security policy confirms that destructive actions require explicit human approval. The executor records each decision for later auditing.
"""


class ChunkingStrategiesTest(unittest.TestCase):
    def test_all_strategies_preserve_offsets_and_budget(self) -> None:
        for strategy in CHUNK_STRATEGIES:
            with self.subTest(strategy=strategy):
                chunks = chunk_text(
                    SAMPLE_TEXT,
                    chunk_size=18,
                    overlap=3,
                    strategy=strategy,
                    source_type="markdown",
                )
                self.assertGreater(len(chunks), 1)
                for chunk in chunks:
                    self.assertEqual(chunk.text, SAMPLE_TEXT[chunk.start_char : chunk.end_char])
                    self.assertLessEqual(chunk.end_token - chunk.start_token, 18)
                    self.assertEqual(chunk.strategy, strategy)

    def test_default_is_structure_aware(self) -> None:
        chunks = chunk_text(SAMPLE_TEXT, chunk_size=18, overlap=3, source_type="markdown")
        self.assertTrue(all(chunk.strategy == "structure_aware" for chunk in chunks))

    def test_fixed_window_overlap(self) -> None:
        chunks = chunk_text(" ".join(f"t{i}" for i in range(20)), chunk_size=8, overlap=2, strategy="fixed_token")
        self.assertEqual([(chunk.start_token, chunk.end_token) for chunk in chunks], [(0, 8), (6, 14), (12, 20)])

    def test_semantic_split_accepts_external_embeddings(self) -> None:
        text = "Alpha release is stable. Beta tests are complete. Bananas grow in tropical climates."

        def embeddings(sentences):
            self.assertEqual(len(sentences), 3)
            return [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]

        chunks = chunk_text(
            text,
            chunk_size=12,
            overlap=0,
            strategy="semantic",
            semantic_threshold=0.5,
            embedding_fn=embeddings,
        )
        self.assertEqual(len(chunks), 2)
        self.assertIn("Beta tests", chunks[0].text)
        self.assertTrue(chunks[1].text.startswith("Bananas"))

    def test_builder_records_chunk_provenance(self) -> None:
        event = RuntimeEvent(
            trace_id="chunk_trace",
            task_id="chunk_task",
            event_type="external_chunk",
            timestamp=1.0,
            content=SAMPLE_TEXT,
            target="researcher",
            metadata={"source_type": "markdown"},
        )
        graph = MAPGBuilder(chunk_size=20, overlap=4).build([event], task_content="Review release evidence")
        chunks = [node for node in graph.nodes.values() if node.node_type == "external_chunk"]
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(node.metadata["chunk_strategy"] == "structure_aware" for node in chunks))
        self.assertTrue(all("start_char" in node.metadata for node in chunks))


if __name__ == "__main__":
    unittest.main()
