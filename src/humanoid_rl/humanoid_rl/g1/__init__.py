"""A walking controller designed for the Unitree G1.

This package deliberately shares nothing with the simplified humanoid's
reference-gait pipeline. G1 balances on four contact spheres spanning +-3 cm,
so it needs a gait learned against its own dynamics rather than a positional
reference tuned for a robot with flat 0.28 x 0.11 m feet.
"""
