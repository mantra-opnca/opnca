# validation/randomized/

Randomized differential testing between the `tensor` engine and the independently
implemented `reference` engine (spec §14.1 Layer 2, §11.5). This is the internal
oracle: same input, same policy, both engines, results must agree within documented
floating-point tolerance regardless of what analytical fixtures happen to cover.
