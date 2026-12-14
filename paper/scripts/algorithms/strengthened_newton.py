for n in active_increments:
    entry = committed_state
    u, seeds = predictor(n), None
    refresh = not can_carry(LU)
    trial = material(u, entry, seeds)
    for k in range(max_correctors):
        R = equilibrium(trial.stress, n)
        if converged(R):
            commit(n, u, trial.state)
            update_carry_status(LU, refresh)
            break
        if refresh:
            LU = refactor(tangent(u, entry))
        step = backtrack(u, LU.solve(-R),
                         entry, trial.roots)
        if step.failed and not refresh:
            LU = refactor(tangent(u, entry))
            step = backtrack(u, LU.solve(-R),
                             entry, trial.roots)
        require(step.success)
        u, trial = step.u, step.trial
        refresh = refresh_needed(step, R, LU)
    else:
        fail("corrector cap")
