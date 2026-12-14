LU = factor(K_H)
for times in active_windows(W):
    entry = committed_state
    q, seeds = predictor(times), None
    AA.clear()
    fallback = None
    for k in range(max_sweeps):
        u, e, s = global_batch(LU, q, times)
        local = replay(entry, s + H(e), seeds)
        eta = merit(e, s, local)
        if reject(local, eta, fallback):
            q, seeds = fallback.q, fallback.roots
            fallback = None
            AA.clear()
            continue
        require(local.admissible)
        if eta <= tol:
            commit(times, local.history)
            break
        seeds = local.roots
        dq = omega * (local.s-H(local.e)-q)
        base, cand = AA.propose(q, dq)
        fallback = None
        q = base
        if cand is not None:
            fallback = Saved(base, seeds, eta)
            q = cand
    else:
        fail("sweep cap")
