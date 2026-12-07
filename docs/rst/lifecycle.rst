Development Lifecycle
=====================

Every public behavior change should follow this lifecycle:

#. Add or update a focused regression test.
#. Implement the behavior behind a vendor-neutral interface.
#. Verify native and Python implementations agree where both exist.
#. Update reStructuredText API or architecture documentation.
#. Run unit, integration, packaging, and wheel smoke tests.
#. Build source and wheel distributions.
#. Inspect and test the wheel in a clean environment.
#. Publish only after release metadata and documentation are complete.

Boundary rules
--------------

* Vendor SDK types must not escape frontend or virtualizer boundaries.
* Native modules must remain optional accelerations or have portable fallbacks.
* Public return types should be documented with PEP 287 field and directive syntax.
* Native rewrites must preserve the observable quantum operation semantics.
* Hardware execution tests must be hermetic unless physical hardware is explicitly requested.
