# Vertical response at a diagonal

Registered supplement to 7406c42 and 3892ce8. Does the tilt of a straight rail on the Cartesian grid reduce the observed excess wavelength motion? Compare the lower bus with the 45° tangent of positive normal (−1,1)/√2 at radius 3.1 µm and ring centre (+0.5,0) cells. Repeat the latter after a half-step translation in j−i. Keep both crops, both vertical placements, both parent group indices, native clocks, geometry, indices and wavelength from ring-grid-z at 24 and 28 cells/µm.

Use p=j on axis and p=j−i on the diagonal. Periodic half widths 1.45 and 1.65 µm round out to whole samples. Average exact dual areas and staggered heights. Reduce the reciprocal four-link constrained jump fit to one translational period in double precision. Apply the forward Yee curl C with Bloch phase βhi or βh(i+j)/√2 for grid spacing h, axial propagation constant β and integer indices i,j. Solve C M C† H = Ω² H for inverse dielectric M, Ω from leapfrog dispersion. Start at index 1.93, Rayleigh slope at ±0.0001 rad/µm, seven iterations maximum. Require one guided TE-like candidate of three near 0.975 Ω², transverse fraction >0.65, index >1.4441, positive slope, successive magnetic overlap >0.95 and residuals ≤10⁻⁸.

Require homogeneous dispersion, Hermiticity and direct stencils within 10⁻¹⁰, pair margin ≥−2×10⁻⁷, scaled projected gradient ≤2×10⁻⁶. Axial permittivity must match native within 2×10⁻⁵ and index change within 0.0005 of the frozen axial prediction. Index changes across crops must agree within 0.0008. Check one root per mesh independently.

Compute shifts as parent wavelength times (n_zero−n_half) divided by group index. Require all predictions within 0.30 nm. Separately test if every diagonal change from axial moves toward the observed shift, and whether each explains ≥50% without reversal. Test the hull of all sampled shifts against the allowed interval. No fitted weights. These tangents omit curvature, coupling and other angles. Retain every prior failure.

Full local plan SHA-256 eff5b7aa9ebf74af58a943855474e908d90f2cfcbcf5b7c5bf54d6605ce97238.
