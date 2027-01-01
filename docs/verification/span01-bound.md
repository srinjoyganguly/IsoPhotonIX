# Can the extra illumination explain the 1500 nm difference?

Repeat the [two-field calculation](launch-pair01.md) on the [larger matched domain](span01.md). The fixed result and earlier narrower-domain comparison are known. Register before the wide device completes. Use only the two complete fresh spectra and linked fields. Require the clocks, stationary incident fields, target, phase and all input checks from both protocols. Use both pitches, both padding choices and both normalisations. Compare every projection residual with the corresponding beam check to 10⁻⁹. Preserve every interval, including the 2 percentage point and ±0.08 dB tests.

Predict that the 1500 nm power for an ideal beam on this finite plane must still exceed the top of the reading interval, even with **0.005 absolute complex error on each signed transmission**. This is a sensitivity test, not a measured error bar. Test separately whether this lower limit exceeds the reading plus 0.02. Require each exclusion at all eight choices. No transfer of a response between domains or change of qualification.

For unit target t, incident columns A, measured transmissions b and a passive linear response h of norm at most one, any complex weights a give

    |ht| ≥ |ba| − ‖t − Aa‖₂ − ε ‖a‖₁

when each entry of hA differs from b by at most ε. This follows by applying the triangle inequality to h(t − Aa). Use a compact singular value decomposition of A. Let P be its pseudoinverse, u = bP, c = ut, d = ‖t − APt‖₂. Take a = P(t + phase(c) d u† / √(1 − ‖u‖²)). This choice makes the zero-error lower limit sharp. Check both zero-error endpoints against QR and the Gram calculation to 10⁻⁸, including a zero lower endpoint when the disk contains the origin. Reject nonfinite, dependent or saturated calibrations. Check invariance to input phases and a known signed perturbation. Report weights, conditioning, unfitted complex centres, slopes and power floors. Failure to exclude by this bound does not show attainability with perturbed data. Unknown input shapes and out-of-plane radiation are outside this calculation.
