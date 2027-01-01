# Does the measured return survive a change of illumination basis?

Use the known [fixed and wide results](span01-result.json.gz) at all five wavelengths, full last E/H samples, original quadrature, common gauge, guide and aperture. Register this additional diagnostic before computing any cross terms. A near cancellation of the incident beams can amplify errors invisible in the two separate runs.

Write F(a,b) for the integral of (Eₐ × Hᵦ)·z over the measured plane, without conjugation. Divide each incident i and its scattered s = device − incident by the same √P times the complex incident gauge. Use

    Gᵢⱼ = −[F(iⱼ,iᵢ*) + F(iᵢ*,iⱼ)]/4
    Rᵢⱼ =  [F(iᵢ,sⱼ) − F(sⱼ,iᵢ)]/4

where * conjugates the entire field. Check diagonals against unit incident power and the existing signed return. For G = LL† set Q = L⁻†. The coherent incident basis has unit flux, the reciprocal return is QᵀRQ and the guide row is bQ for measured b. Check both matrices against explicit field superposition and compare singular values with an independent Hermitian inverse square root, all to 10⁻⁸. Reject nonfinite data and condition numbers of G above 10⁶. Reverse the source order and change both phases as controls.

Require |R₁₂ − R₂₁| ≤ 0.005 separately before and after orthogonalisation. Require squared largest singular value of the stacked orthonormal return and guide rows ≤1.000001. Apply each gate at every wavelength. Also report the maximum signed outward flux of the difference fields plus guide power. Treat that as a finite-plane diagnostic because the plane excludes other faces and need not carry purely outgoing modes. No symmetrisation or fitted phases. This checks consistency of simulated channels, leaving the original power and phase tests unchanged.
