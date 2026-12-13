# 7 · Theorem 1 · Programs

The four stages follow the [verification sequence](../verify.py). The [chapter](../README.md) lists the corresponding propositions.

- `lattice` checks the [octagon](verify_lattice_geometry.py), [Johnson module](verify_johnson.py), [Fano relations](verify_fano.py) and [local orbits](d4_mark_orbits.py).
- `quotient` checks [membership](verify_membership.py), [transport squares](verify_fillings.py) and [the marked representation](audit_full_q7_certificate.py).
- `paths` checks the [radial meridians](certify_generic_chart.py) and reconstructs the collision braids and the degree drop.
- `fillings` tracks the [six points](certify_marking.py), [vanishing pairs](certify_f1_marking.py) and [filling paths](certify_fillings.py), and verifies the [polynomial identities](verify_polynomial_data.py).

[Inputs](../data/README.md)
