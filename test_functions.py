# -*- coding: utf-8 -*-

import sympy as sp
import matplotlib.pyplot as plt
import numpy as np
from compactFD import CompactFD

def test_function_elip(x, lam, usol_expr):
    """
    Return (usol, f) such that u - lam*u'' = f.
    Parameters
    ----------
    x : ndarray
        Grid
    lam : float
        Parameter lambda
    usol_expr : str or sympy expression
        User-provided solution. f is computed symbolically.
    Returns
    -------
    usol : ndarray
    f : ndarray
    """
    xsym = sp.Symbol('x')

    if isinstance(usol_expr, str):
        expr = sp.sympify(usol_expr)
    else:
        expr = usol_expr

    d2expr = sp.diff(expr, xsym, 2)
    rhs    = expr - lam * d2expr

    usol_f = sp.lambdify(xsym, expr,  'numpy')
    f_f    = sp.lambdify(xsym, rhs,   'numpy')

    return usol_f(x), f_f(x)


def test_function(x, case="sin1", usol_expr=None):
    """
    Return (usol, f) such that -u'' = f.
    Parameters
    ----------
    x : ndarray
        Grid
    case : str
        Test function identifier. Ignored if usol_expr is provided.
    usol_expr : str or sympy expression, optional
        User-provided solution. f is computed symbolically.
        Example: "exp(-x**2)" or sp.sin(xsym)*sp.cos(2*xsym)
    Returns
    -------
    usol : ndarray
    f : ndarray
    """
    xsym = sp.Symbol('x')

    if usol_expr is not None:
        if isinstance(usol_expr, str):
            expr = sp.sympify(usol_expr)
        else:
            expr = usol_expr
        d2expr = sp.diff(expr, xsym, 2)
        usol_f = sp.lambdify(xsym, expr,    'numpy')
        f_f    = sp.lambdify(xsym, -d2expr, 'numpy')
        return usol_f(x), f_f(x)

    # predefined cases
    match case:
        case "sin1":
            expr = sp.sin(xsym)
        case "sin5":
            expr = sp.sin(5*xsym)
        case "sin10":
            expr = sp.sin(10*xsym)
        case "poly4":
            expr = xsym**4
        case "mixed":
            expr = xsym**2 * sp.sin(3*xsym)
        case "multisine":
            expr = sp.sin(xsym) + sp.Rational(1,2)*sp.sin(3*xsym) + sp.Rational(1,4)*sp.sin(5*xsym)
        case "exp":
            expr = sp.exp(xsym)
        case _:
            raise ValueError(f"Unknown test function: {case}")

    d2expr = sp.diff(expr, xsym, 2)
    usol_f = sp.lambdify(xsym, expr,    'numpy')
    f_f    = sp.lambdify(xsym, -d2expr, 'numpy')
    return usol_f(x), f_f(x)

def plot_solution(x, usol, u, title=""):
    """
    Plot solution comparison, pointwise, absolute and relative errors.

    Parameters
    ----------
    x     : ndarray   grid
    usol  : ndarray   exact solution
    u     : ndarray   numerical solution
    title : str       optional suptitle
    """
    error     = u - usol
    abs_error = np.abs(error)
    rel_error = abs_error / np.maximum(np.abs(usol), 1e-14)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    #if title:
        #fig.suptitle(title, fontsize=13, fontweight='bold')
    labels = ['(a)', '(b)', '(c)', '(d)']

    axs[0,0].plot(x, usol, label="exact")
    axs[0,0].plot(x, u, '--', label="numerical")
    #axs[0,0].set_title("Solution comparison")
    axs[0,0].set_xlabel("x"); axs[0,0].set_ylabel("u(x)")
    axs[0,0].legend(); axs[0,0].grid()
    axs[0,0].text(0.02, 0.95, labels[0], transform=axs[0,0].transAxes,
                  fontsize=12, fontweight='bold', va='top')

    axs[0,1].plot(x, error)
    #axs[0,1].set_title("Pointwise error")
    axs[0,1].set_xlabel("x"); axs[0,1].set_ylabel("error")
    axs[0,1].grid()
    axs[0,1].text(0.02, 0.95, labels[1], transform=axs[0,1].transAxes,
                  fontsize=12, fontweight='bold', va='top')

    axs[1,0].semilogy(x, abs_error)
    #axs[1,0].set_title("Absolute error")
    axs[1,0].set_xlabel("x"); axs[1,0].set_ylabel("|error|")
    axs[1,0].grid()
    axs[1,0].text(0.02, 0.95, labels[2], transform=axs[1,0].transAxes,
                  fontsize=12, fontweight='bold', va='top')

    axs[1,1].semilogy(x, rel_error)
    axs[1,1].set_title("Relative error")
    axs[1,1].set_xlabel("x"); axs[1,1].set_ylabel("relative error")
    axs[1,1].grid()
    axs[1,1].text(0.02, 0.95, labels[3], transform=axs[1,1].transAxes,
                  fontsize=12, fontweight='bold', va='top')

    plt.tight_layout()
    plt.show()


def test_poisson(n=80, a=-1, b=1, mesh="tanh",
                 u1d=3, du1d=3, u2d=5, du2d=5,
                 case="mixed", usol_expr=None):
    """
    Single-point test for the Poisson solver -u'' = f.

    Parameters
    ----------
    n          : int    number of grid points
    a, b       : float  domain limits
    mesh       : str    mesh type
    u1d, du1d  : int    stencil orders for first derivative
    u2d, du2d  : int    stencil orders for second derivative
    case       : str    test function case (ignored if usol_expr given)
    usol_expr  : str or sympy expression, optional

    Returns
    -------
    L2 : float   L2 error
    """
    fd = CompactFD(n=n, a=a, b=b, mesh=mesh,
                   u1d=u1d, du1d=du1d, u2d=u2d, du2d=du2d)
    fd.build_second_derivative()

    x = fd.x
    usol, f = test_function(x, case=case, usol_expr=usol_expr)
    CC1 = usol[0]
    CC2 = usol[-1]

    u  = fd.solve_dirichlet(f, CC1, CC2)
    L2 = np.sqrt(np.mean((u - usol)**2))

    title = f"Poisson  n={n}  mesh={mesh}  L2={L2:.2e}"
    plot_solution(x, usol, u, title=title)

    return L2


def convergence_test(solver_func, n_values, p_ref=8,
                     a=-1, b=1, mesh="tanh",
                     u1d=3, du1d=3, u2d=5, du2d=5,
                     title="Convergence of compact scheme"):
    """
    Generic convergence test for any solver.

    Parameters
    ----------
    solver_func : callable
        Function with signature solver_func(fd, x) -> (usol, f, u)
        where fd is a CompactFD instance and x is the grid.
    n_values    : list   grid sizes to test
    p_ref       : int    theoretical order for reference line
    a, b        : float  domain limits
    mesh        : str    mesh type
    u1d, du1d   : int    stencil orders for first derivative
    u2d, du2d   : int    stencil orders for second derivative
    title       : str    plot title

    Returns
    -------
    h_vals  : ndarray
    L2_vals : ndarray
    p_obs   : float     observed order
    """
    L2_vals = []
    h_vals  = []

    for n in n_values:
        fd = CompactFD(n=n, a=a, b=b, mesh=mesh,
                       u1d=u1d, du1d=du1d, u2d=u2d, du2d=du2d)
        fd.build_second_derivative()
        x = fd.x

        usol, f, u = solver_func(fd, x)

        L2 = np.sqrt(np.mean((u - usol)**2))
        L2_vals.append(L2)
        h_vals.append(1.0 / (n - 1))

    L2_vals = np.array(L2_vals)
    h_vals  = np.array(h_vals)

    # observed order
    coef  = np.polyfit(np.log(h_vals), np.log(L2_vals), 1)
    p_obs = coef[0]
    print(f"Observed order: {p_obs:.2f}")

    # reference line
    ref = L2_vals[0] * (h_vals / h_vals[0])**p_ref

    plt.figure(figsize=(6, 5))
    plt.loglog(h_vals, L2_vals, 'o-', label="numerical")
    plt.loglog(h_vals, ref, '--', label=rf"$h^{{{p_ref}}}$")
    plt.gca().invert_xaxis()
    plt.xlabel("h"); plt.ylabel("L2 error")
    plt.title(title)
    plt.grid(True, which="both")
    plt.legend()
    plt.show()
    print("L2 values:", L2_vals)

    return h_vals, L2_vals, p_obs


def helmholtz_solver(fd, x, lam, usol_expr):
    usol, f = test_function_elip(x, lam=lam, usol_expr=usol_expr)
    u = fd.solve_helmholtz(f, lam, usol[0], usol[-1])
    return usol, f, u

h, L2, p = convergence_test(
    solver_func = lambda fd, x: helmholtz_solver(fd, x, lam=0.1, usol_expr="sin(3*x)"),
    n_values    = [40, 80, 120, 160, 200, 300],
    mesh        = "tanh"
)

def test_helmholtz(n=80, a=-1, b=1, mesh="tanh",
                   u1d=3, du1d=3, u2d=5, du2d=5,
                   lam=0.1, usol_expr="sin(3*x)"):
    """
    Single-point test for the Helmholtz solver u - lam*u'' = f.

    Parameters
    ----------
    n          : int    number of grid points
    a, b       : float  domain limits
    mesh       : str    mesh type
    u1d, du1d  : int    stencil orders for first derivative
    u2d, du2d  : int    stencil orders for second derivative
    lam        : float  lambda parameter
    usol_expr  : str or sympy expression

    Returns
    -------
    L2 : float   L2 error
    """
    fd = CompactFD(n=n, a=a, b=b, mesh=mesh,
                   u1d=u1d, du1d=du1d, u2d=u2d, du2d=du2d)
    fd.build_second_derivative()

    x = fd.x
    usol, f = test_function_elip(x, lam=lam, usol_expr=usol_expr)
    u  = fd.solve_helmholtz(f, lam, usol[0], usol[-1])
    L2 = np.sqrt(np.mean((u - usol)**2))

    title = f"Helmholtz  n={n}  λ={lam}  mesh={mesh}  L2={L2:.2e}"
    plot_solution(x, usol, u, title=title)

    return L2

def test_helmholtz_neumann(n=80, a=-1, b=1, mesh="tanh",
                            u1d=3, du1d=3, u2d=5, du2d=5,
                            lam=0.1, usol_expr="sin(3*x)"):
    xsym  = sp.Symbol('x')
    expr  = sp.sympify(usol_expr) if isinstance(usol_expr, str) else usol_expr
    dexpr = sp.diff(expr, xsym)

    fd = CompactFD(n=n, a=a, b=b, mesh=mesh,
                   u1d=u1d, du1d=du1d, u2d=u2d, du2d=du2d)
    fd.build_second_derivative()  # ← asegura que Axx y Bxx están construidas
    fd.build_first_derivative()   # ← asegura que Ax y Bx están construidas

    x       = fd.x
    usol, f = test_function_elip(x, lam=lam, usol_expr=expr)

    dusol_f = sp.lambdify(xsym, dexpr, 'numpy')
    alpha   = float(dusol_f(x[0]))
    beta    = float(dusol_f(x[-1]))

    u  = fd.solve_helmholtz_neumann(f, lam, alpha, beta)
    L2 = np.sqrt(np.mean((u - usol)**2))

    title = f"Helmholtz Neumann  n={n}  λ={lam}  u1d={u1d}  mesh={mesh}  L2={L2:.2e}"
    plot_solution(x, usol, u, title=title)

    return L2


def neumann_solver(fd, x, lam=0.1, usol_expr="sin(3*x)",u1d=3, du1d=3):
    xsym    = sp.Symbol('x')
    expr    = sp.sympify(usol_expr) if isinstance(usol_expr, str) else usol_expr
    dexpr   = sp.diff(expr, xsym)
    usol, f = test_function_elip(x, lam=lam, usol_expr=expr)
    dusol_f = sp.lambdify(xsym, dexpr, 'numpy')
    alpha   = float(dusol_f(x[0]))
    beta    = float(dusol_f(x[-1]))
        # rebuild first derivative with requested order
    fd.u1d  = u1d
    fd.du1d = du1d
    fd.Ax   = None  # force rebuild
    fd.Bx   = None
    u       = fd.solve_helmholtz_neumann(f, lam, alpha, beta)
    return usol, f, u


def test_helmholtz_2d(nx=40, ny=40, lam=0.1,
                      ax=-1, bx=1, ay=-1, by=1,
                      mesh_x="cosine", mesh_y="cosine",
                      u2d=5, du2d=5,
                      usol_expr="sin(pi*x)*sin(pi*y)"):
    """
    Single-point test for 2D Helmholtz solver.
    """
    import sympy as sp
    xsym, ysym = sp.symbols('x y')

    expr   = sp.sympify(usol_expr)
    d2x    = sp.diff(expr, xsym, 2)
    d2y    = sp.diff(expr, ysym, 2)
    f_expr = expr - lam * (d2x + d2y)

    usol_f = sp.lambdify((xsym, ysym), expr,   'numpy')
    f_f    = sp.lambdify((xsym, ysym), f_expr, 'numpy')

    fdx = CompactFD(n=nx, a=ax, b=bx, mesh=mesh_x, u2d=u2d, du2d=du2d)
    fdy = CompactFD(n=ny, a=ay, b=by, mesh=mesh_y, u2d=u2d, du2d=du2d)
    fdx.build_second_derivative()
    fdy.build_second_derivative()

    X, Y = np.meshgrid(fdx.x, fdy.x, indexing='ij')
    Usol = usol_f(X, Y)
    F    = f_f(X, Y)

    # exact BCs
    BC = {
        'left'  : Usol[0,  :],
        'right' : Usol[-1, :],
        'bottom': Usol[:,  0],
        'top'   : Usol[:, -1]
    }

    U  = fdx.solve_helmholtz_2d(fdy, F, lam, BC)
    L2 = np.sqrt(np.mean((U - Usol)**2))

    print(f"L2 error: {L2:.2e}")

    # plot
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"2D Helmholtz  nx={nx}  ny={ny}  λ={lam}  L2={L2:.2e}")

    im0 = axs[0].contourf(X, Y, Usol, levels=50)
    axs[0].set_title("Exact"); plt.colorbar(im0, ax=axs[0])

    im1 = axs[1].contourf(X, Y, U, levels=50)
    axs[1].set_title("Numerical"); plt.colorbar(im1, ax=axs[1])

    im2 = axs[2].contourf(X, Y, np.abs(U - Usol), levels=50)
    axs[2].set_title("Absolute error"); plt.colorbar(im2, ax=axs[2])

    plt.tight_layout()
    plt.show()

    return L2

def convergence_test_2d(solver_func, n_values, p_ref=8,
                         ax=-1, bx=1, ay=-1, by=1,
                         mesh_x="cosine", mesh_y="cosine",
                         u2d=5, du2d=5,
                         title="Convergence 2D"):
    """
    Generic convergence test for any 2D solver.

    Parameters
    ----------
    solver_func : callable
        Function with signature solver_func(fdx, fdy, X, Y) -> (Usol, F, U)
    n_values    : list   grid sizes to test (same nx and ny)
    p_ref       : int    theoretical order for reference line
    ax, bx      : float  x domain limits
    ay, by      : float  y domain limits
    mesh_x      : str    mesh type in x
    mesh_y      : str    mesh type in y
    u2d, du2d   : int    stencil orders for second derivative
    title       : str    plot title

    Returns
    -------
    h_vals  : ndarray
    L2_vals : ndarray
    p_obs   : float
    """
    L2_vals = []
    h_vals  = []

    for n in n_values:
        fdx = CompactFD(n=n, a=ax, b=bx, mesh=mesh_x, u2d=u2d, du2d=du2d)
        fdy = CompactFD(n=n, a=ay, b=by, mesh=mesh_y, u2d=u2d, du2d=du2d)
        fdx.build_second_derivative()
        fdy.build_second_derivative()

        X, Y = np.meshgrid(fdx.x, fdy.x, indexing='ij')

        Usol, F, U = solver_func(fdx, fdy, X, Y)

        L2 = np.sqrt(np.mean((U - Usol)**2))
        L2_vals.append(L2)
        h_vals.append(1.0 / (n - 1))

    L2_vals = np.array(L2_vals)
    h_vals  = np.array(h_vals)

    # observed order
    coef  = np.polyfit(np.log(h_vals), np.log(L2_vals), 1)
    p_obs = coef[0]
    print(f"Observed order: {p_obs:.2f}")

    # reference line
    ref = L2_vals[0] * (h_vals / h_vals[0])**p_ref

    plt.figure(figsize=(6, 5))
    plt.loglog(h_vals, L2_vals, 'o-', label="numerical")
    plt.loglog(h_vals, ref, '--', label=rf"$h^{{{p_ref}}}$")
    plt.gca().invert_xaxis()
    plt.xlabel("h"); plt.ylabel("L2 error")
    plt.title(title)
    plt.grid(True, which="both")
    plt.legend()
    plt.show()
    print("L2 values:", L2_vals)

    return h_vals, L2_vals, p_obs

def helmholtz_2d_solver(fdx, fdy, X, Y, lam=0.1,
                         usol_expr="sin(pi*x)*sin(pi*y)"):
    xsym, ysym = sp.symbols('x y')
    expr   = sp.sympify(usol_expr)
    d2x    = sp.diff(expr, xsym, 2)
    d2y    = sp.diff(expr, ysym, 2)
    f_expr = expr - lam*(d2x + d2y)

    usol_f = sp.lambdify((xsym, ysym), expr,   'numpy')
    f_f    = sp.lambdify((xsym, ysym), f_expr, 'numpy')

    Usol = usol_f(X, Y)
    F    = f_f(X, Y)

    BC = {
        'left'  : Usol[0,  :],
        'right' : Usol[-1, :],
        'bottom': Usol[:,  0],
        'top'   : Usol[:, -1]
    }

    U = fdx.solve_helmholtz_2d(fdy, F, lam, BC)
    return Usol, F, U


def test_helmholtz_mixed(n=80, a=-1, b=1, mesh="tanh",
                          u1d=3, du1d=3, u2d=5, du2d=5,
                          lam=0.1, usol_expr="sin(3*x)"):
    """
    Single-point test for Helmholtz with mixed BCs.
    u(a) = CC1  (Dirichlet)
    u'(b) = beta (Neumann)
    """
    xsym  = sp.Symbol('x')
    expr  = sp.sympify(usol_expr) if isinstance(usol_expr, str) else usol_expr
    dexpr = sp.diff(expr, xsym)

    fd = CompactFD(n=n, a=a, b=b, mesh=mesh,
                   u1d=u1d, du1d=du1d, u2d=u2d, du2d=du2d)
    fd.build_second_derivative()
    fd.build_first_derivative()

    x       = fd.x
    usol, f = test_function_elip(x, lam=lam, usol_expr=expr)

    # exact boundary values
    CC1     = float(sp.lambdify(xsym, expr,   'numpy')(x[0]))
    dusol_f = sp.lambdify(xsym, dexpr, 'numpy')
    beta    = float(dusol_f(x[-1]))

    u  = fd.solve_helmholtz_mixed(f, lam, CC1, beta)
    L2 = np.sqrt(np.mean((u - usol)**2))

    title = f"Helmholtz Mixed  n={n}  lam={lam}  mesh={mesh}  L2={L2:.2e}"
    plot_solution(x, usol, u, title=title)

    return L2