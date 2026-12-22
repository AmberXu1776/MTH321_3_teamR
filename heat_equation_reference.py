"""Tested reference for 1D heat-equation FTCS, BTCS, and Crank--Nicolson.

Two oracles are used and they answer different questions:

* ``exact(x, t)`` --- the continuous solution.  Comparing a fully discrete
  run against it measures space AND time error together.
* ``semidiscrete_exact(x, t, h)`` --- the exact-in-time solution of the
  space-discretised system.  Comparing a fully discrete run against it, on
  the same grid, cancels the spatial error and isolates the temporal one;
  comparing it against ``exact`` isolates the spatial one.

Temporal-order tables built on ``exact`` at a fixed n are therefore
*combined* orders, and the reference below no longer reports them as
temporal.
"""
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized


def exact(x, t):
    return np.exp(-np.pi**2*t) * np.sin(np.pi*x)


def semidiscrete_exact(x, t, h):
    """Exact solution of the space-discretised system (time left continuous).

    With homogeneous Dirichlet data and u0_j = sin(pi x_j), sin(pi x_j) is
    an eigenvector of L_h with eigenvalue -4 sin^2(pi h/2)/h^2, so the
    semidiscrete solution is exp(-4 sin^2(pi h/2) t / h^2) sin(pi x_j).
    """
    lam = -(4.0/h**2)*np.sin(np.pi*h/2.0)**2
    return np.exp(lam*t)*np.sin(np.pi*x)


def _check_time_args(dt, final_time, name):
    """Fail promptly on configuration errors instead of looping forever.

    A zero or negative dt makes ``step = min(dt, ...)`` non-positive, so the
    time loop never advances (or moves backwards); an infinite final_time
    never terminates.  Raise before iterating.
    """
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"{name}: dt must be finite and positive, got dt={dt!r}")
    if not np.isfinite(final_time) or final_time < 0.0:
        raise ValueError(
            f"{name}: final_time must be finite and nonnegative, "
            f"got final_time={final_time!r}")


def _end_tolerance(final_time):
    """How close to ``final_time`` counts as having arrived.

    Eight rounding units of the interval, not of 1.0.  A fixed absolute
    cutoff (the former ``10*np.finfo(float).eps`` ~ 2.2e-15) treats any
    interval shorter than that as already finished, so T=1e-15 returns
    t=0; eight ulps of 1e-15 is 1.8e-30 and the loop runs.
    """
    return 8.0*np.finfo(float).eps*max(abs(final_time), np.finfo(float).tiny)


def _next_step(t, dt, final_time):
    """Size of the next step, or ``None`` once ``final_time`` is reached.

    The final step is shortened to land on ``final_time``.  A positive
    remainder is never dropped silently: it must exceed
    ``_end_tolerance(final_time)`` to be stepped over.
    """
    remaining = final_time - t
    if remaining <= _end_tolerance(final_time):
        return None
    return min(dt, remaining)


def _advance_time(t, step):
    """Advance the clock, refusing a step that does not move ``t``."""
    t_new = t + step
    if t_new <= t:
        raise RuntimeError(
            f"time advancement stalled at t={t!r} with step={step!r}: the "
            f"step is below the resolution of the clock at this time scale")
    return t_new


def setup(n):
    h = 1.0/(n+1); x = np.arange(1, n+1)*h
    L = diags((np.ones(n-1), -2*np.ones(n), np.ones(n-1)), (-1,0,1), format="csc")/h**2
    return x, h, L


def ftcs(n, dt, final_time):
    _check_time_args(dt, final_time, "ftcs")
    x, h, L = setup(n); u = np.sin(np.pi*x); t = 0.0
    while True:
        step = _next_step(t, dt, final_time)
        if step is None:
            break
        if step/h**2 > 0.5 + 1e-14:
            raise ValueError("FTCS stability restriction violated")
        u = u + step*(L@u); t = _advance_time(t, step)
    return x, u, t


def crank_nicolson(n, dt, final_time):
    _check_time_args(dt, final_time, "crank_nicolson")
    x, _, L = setup(n); u = np.sin(np.pi*x); t = 0.0; I = eye(n, format="csc")
    cached_step = None; solve = None; right = None
    while True:
        step = _next_step(t, dt, final_time)
        if step is None:
            break
        if cached_step != step:
            solve = factorized(I-0.5*step*L); right = I+0.5*step*L; cached_step = step
        u = solve(right@u); t = _advance_time(t, step)
    return x, u, t


def backward_euler(n, dt, final_time):
    _check_time_args(dt, final_time, "backward_euler")
    x, _, L = setup(n); u = np.sin(np.pi*x); t = 0.0; I = eye(n, format="csc")
    cached_step = None; solve = None
    while True:
        step = _next_step(t, dt, final_time)
        if step is None:
            break
        if cached_step != step:
            solve = factorized(I-step*L); cached_step = step
        u = solve(u); t = _advance_time(t, step)
    return x, u, t


def _validated(method, n, dt, final_time, tol):
    """Run ``method`` and validate everything the error needs.

    A solver that stops early measures the wrong physical endpoint and
    would invalidate a refinement table, so the returned time must be
    finite and agree with ``final_time`` within ``tol``; grid and solution
    arrays must be finite and of shape ``(n,)``, and the grid must BE the
    declared interior nodes ``x_j = j/(n+1)`` --- an inclusive-endpoint
    grid of the same length would silently receive the wrong quadrature
    weights.  ``final_time`` is checked BEFORE the call: ``abs(t - nan) >
    tol`` is False, so a NaN request would otherwise pass the endpoint
    test and return NaN instead of raising.  Violations raise ValueError.
    """
    if not np.isfinite(final_time) or final_time < 0.0:
        raise ValueError(f"final_time must be finite and nonnegative, "
                         f"got final_time={final_time!r}")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got dt={dt!r}")
    if tol is None:
        n_steps = int(np.ceil(final_time/dt)) + 1
        tol = max(1e-12*final_time,
                  8.0*np.finfo(float).eps*final_time*n_steps)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and nonnegative, got tol={tol!r}")
    x, u, t = method(n, dt, final_time)
    if not np.isfinite(t) or abs(t - final_time) > tol:
        raise ValueError(
            f"solver returned t={t!r}, not the requested final_time={final_time} "
            f"within tol={tol}; shorten the final step so the time loop "
            f"reaches final_time exactly")
    u = np.asarray(u); x = np.asarray(x)
    if u.shape != (n,) or not np.isfinite(u).all():
        raise ValueError(f"solver returned u of shape {u.shape}, expected ({n},), "
                         f"with finite entries")
    x_grid = np.arange(1, n + 1) / (n + 1)
    if x.shape != (n,) or not np.isfinite(x).all() \
            or not np.allclose(x, x_grid, rtol=1e-10, atol=1e-12):
        raise ValueError(f"solver returned x of shape {x.shape}, expected ({n},) "
                         f"finite entries on the declared interior grid "
                         f"x_j = j/(n+1), j = 1..n")
    return x, u, t


def l2_error(method, n, dt, final_time=0.1, tol=None):
    """Discrete L2 error against the CONTINUOUS solution at ``final_time``.

    Combined space-plus-time error: use it for a spatial study only when
    the temporal contribution is shown to be negligible, and never label
    its rates "temporal orders".  For those, use
    :func:`temporal_l2_error`.
    """
    x, u, _ = _validated(method, n, dt, final_time, tol)
    err = np.sqrt(np.sum((u-exact(x, final_time))**2)/(n+1))
    if not np.isfinite(err):
        raise ValueError(f"computed error is not finite ({err!r}) at n={n}")
    return err


def temporal_l2_error(method, n, dt, final_time=0.1, tol=None):
    """Discrete L2 error against the SEMIDISCRETE solution on the same grid.

    The oracle solves the space-discretised system exactly in time, so its
    spatial error coincides with the stepper's and cancels: what remains is
    the temporal error, measured without being forced to a fine grid for
    fear of spatial contamination.  Do not read these numbers as spatial
    errors --- at fixed dt this quantity plateaus as h shrinks.
    """
    x, u, _ = _validated(method, n, dt, final_time, tol)
    h = 1.0/(n+1)
    err = np.sqrt(np.sum((u-semidiscrete_exact(x, final_time, h))**2)/(n+1))
    if not np.isfinite(err):
        raise ValueError(f"computed error is not finite ({err!r}) at n={n}")
    return err


def spatial_error(n, final_time=0.1):
    """Pure spatial discretisation error: semidiscrete minus continuous.

    No time stepper is involved, so no temporal contamination enters.
    """
    h = 1.0/(n+1); x = np.arange(1, n+1)*h
    return np.sqrt(np.sum((semidiscrete_exact(x, final_time, h)
                           - exact(x, final_time))**2)/(n+1))


def _orders(errs):
    errs = np.asarray(errs)
    return np.log(errs[:-1]/errs[1:])/np.log(2)


if __name__ == "__main__":
    # ---- spatial order: semidiscrete versus continuous (no stepper) ----
    ns = (15, 31, 63, 127)
    errs = [spatial_error(n) for n in ns]
    print("spatial (semidiscrete vs continuous)", [f"{e:.3e}" for e in errs])
    print("  orders", np.round(_orders(errs), 4))
    assert min(_orders(errs)[-2:]) > 1.8

    # ---- the same statement from a fully discrete run, with the temporal
    # contribution measured rather than assumed ----
    disc, temp = [], []
    for n in ns:
        h = 1.0/(n+1); dt = 0.05*h**2
        disc.append(l2_error(crank_nicolson, n, dt))
        temp.append(temporal_l2_error(crank_nicolson, n, dt))
    print("CN fully discrete vs continuous", [f"{e:.3e}" for e in disc],
          "orders", np.round(_orders(disc), 4))
    print("CN temporal-only (semidiscrete)  ", [f"{e:.3e}" for e in temp])
    print("  temporal share of the combined error",
          [f"{t/d:.1e}" for t, d in zip(temp, disc)])
    assert min(_orders(disc)[-2:]) > 1.8          # dt = O(h^2) keeps it 2nd order
    assert all(t < 0.1*d for t, d in zip(temp, disc))   # and provably negligible

    # ---- temporal order: same-grid semidiscrete oracle ----
    dts = np.array([0.02, 0.01, 0.005, 0.0025]); n = 511
    for method, expected in ((backward_euler, 1.0), (crank_nicolson, 2.0)):
        errs = np.array([temporal_l2_error(method, n, dt, 0.1) for dt in dts])
        p = _orders(errs)
        print(f"{method.__name__}: temporal orders {p} (semidiscrete oracle)")
        assert abs(p[-1] - expected) < 0.05, (method.__name__, p)
        # The same table against the CONTINUOUS solution mixes in the fixed
        # spatial error: the last rate is biased, which is why it is not the
        # protocol to report.
        combined = np.array([l2_error(method, n, dt, 0.1) for dt in dts])
        print("    {} for comparison, vs continuous: {} (combined)".format(
            method.__name__, np.round(_orders(combined), 4)))

    # ---- endpoint handling ----
    # noninteger endpoint: T/dt is not an integer
    x, u, t = crank_nicolson(31, 0.007, 0.103)
    assert np.isfinite(u).all() and abs(t - 0.103) < 1e-15, t
    # very small time scale: the interval must not be dismissed as reached
    for method in (ftcs, backward_euler, crank_nicolson):
        _, u, t = method(15, 1e-16, 1e-15)
        assert np.isfinite(u).all() and t > 0.0, (method.__name__, t)
        assert abs(t - 1e-15) <= 1e-27, (method.__name__, t)
    print("endpoint: T=0.103/dt=0.007 and T=1e-15/dt=1e-16 both reached", t)

    # ---- validation ----
    def _mock(n, dt, final_time):          # finite everything, wrong endpoint
        return np.arange(1, n+1)/(n+1), np.zeros(n), 0.0

    for bad in (np.nan, -0.1, np.inf):
        try:
            l2_error(_mock, 15, 1e-3, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"l2_error accepted final_time={bad!r}")
    try:
        l2_error(_mock, 15, 1e-3, 0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("l2_error accepted a solver that returned t=0")
    assert abs(_advance_time(0.0, 1e-3) - 1e-3) < 1e-18
    try:
        _advance_time(1.0, 0.0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a zero step was not reported as a stall")
    print("validation: NaN/negative/infinite final_time and stalls rejected")
