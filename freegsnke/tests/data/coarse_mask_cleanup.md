`coarse_mask_cleanup.npz` is a numeric-only frozen regression fixture from the
NT 54114 simulation's failed equilibrium calculation at about 0.346 s.

It contains the original 65-by-65 grid coordinates, total flux, fitted critical
points, limiter contour, and the Boolean mask immediately before connectivity
cleanup. The mask includes the X-point-box restoration proposed in PR #158 and
the existing geometric cuts. Critical points are held fixed; this fixture does
not test their selection or require finer-grid calculations.

Two restored private-flux cells, `(27, 14)` and `(28, 14)`, are disconnected from
the magnetic-axis region. With the unchanged bilinear limiter sampler, those
cells falsely select a limiter boundary of 0.0274685970 Wb/(2 pi). Removing only
the detached component retains the diverted boundary, 0.0235272183 Wb/(2 pi).

The regression supplies this recorded intermediate mask to `inside_mask` so it
tests cleanup independently of PR #158. Separate analytic tests exercise the
complete native-grid mask construction and geometric-cut path.
