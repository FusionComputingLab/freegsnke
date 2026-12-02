`critical_patch_switch.npz` contains two captured total-flux fields on the same
65-by-65 grid. They differ at roundoff level, but the upper X-point's candidate
grid index switches from `(28, 49)` to `(29, 49)` after deterministic tie-breaking.

With tied candidates retained, the original quadratic fits give a 1.82 mm position jump and a
1.48e-5 Wb/(2 pi) flux jump. Local 7-by-7 cubic refinement reduces these to
1.96 micrometres and 6.93e-9 Wb/(2 pi). A finite patch-switch jump remains.

The tests isolate candidate selection and refinement. The fixture does not
depend on the study's other geometry changes, machine files, or pulse replay.

The inverse-solver current reference is refreshed for the refined critical
points. Its largest current change is 0.24 A; the flux-map change is 2.27e-5 of
the original flux range. The existing regression tolerances are unchanged.
