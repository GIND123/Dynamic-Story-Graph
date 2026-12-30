"""Public benchmarks, run locally and scored with each benchmark's own rules.

Each module loads one benchmark from its released files, runs DSG (and, where
useful, a plain-model baseline) through a cached local model, and writes every
prediction next to its score, so a reported number can be traced to the item.
"""
