"""Boundary handling shared by training and evaluation."""

# Fabian | TestingFabian/solver/loss.py, extracted from evaluate_solution and total_loss
def apply_boundary(f_x, f_0, boundary, bound_mode, weight=1.0):
    """Return the solution and boundary penalty. f_0 is always evaluated at x=0."""
    if bound_mode == "floating":
        f_x = f_x - f_0 + boundary
        return f_x, 0.0
    if bound_mode == "pinned":
        bnd_loss = (f_0 - boundary)**2
        return f_x, weight * bnd_loss
    raise ValueError("Choose floating or pinned")
