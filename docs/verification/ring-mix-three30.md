# Can the third tangent rescue a common mixture?

Retrospective after 5a3d62b. Test every fixed convex mixture of axis, diagonal and 2:1 shifts. Require ≤0.30 nm error for both meshes, all matched crops and group indices and every phase combination. Test registered shifts, then final fine extrema, then all nine fine window pairs. Eliminate diagonal weight pairwise between its lower and upper bounds. Report the remaining 2:1 interval per mesh and jointly. No weight selection or change to any earlier score.

`python -m scripts.ring_mix30 datasets` on one SciPy CPU thread. Reversed bounds mean empty.
