"""FIRS extraction: TransformerLens forward passes -> residual-stream activations.

See ARCHITECTURE.md sections 5 and 7. The capture point is ``resid_post`` at the
final token position, every layer (decided in Checkpoint 2).
"""
