import math
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import mpmath as mp

class Para:
    def __init__(self, alpha=0.3, T=1.0, p_norm=2, Nx=200, Nt=200, epochs_adam=8000, lr=1e-3, lambda_ic=1, M_modes=80, Nx_coeff=200, in_dim=2, hidden_dim=50, depth=4, out_dim=1):
        self.alpha = alpha            # fractional order in (0,1)
        self.T = T                # final time
        self.p_norm = p_norm          # L^p in time
        self.Nx = Nx               # spatial quadrature points for PINN / norms
        self.Nt = Nt                # number of time steps for L1 scheme
        self.epochs_adam = epochs_adam
        self.lr = lr
        self.lambda_ic = lambda_ic       # weight of initial condition loss
        self.M_modes = M_modes           # number of sine modes
        self.Nx_coeff = Nx_coeff         # number of points for computing sine coefficients
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.out_dim = out_dim
        self.x_grid = torch.linspace(0.0, 1.0, self.Nx, device=self.device).view(-1, 1)
        self.x_np = self.x_grid.detach().cpu().numpy().flatten()
        self.t_grid = torch.linspace(0.0, T, self.Nt + 1, device=self.device)
        self.t_np = self.t_grid.detach().cpu().numpy().flatten()
        self.l1_prefactor = 1.0 / (math.gamma(2.0 - self.alpha) * ( (self.T / self.Nt) ** self.alpha ))
        self.b = torch.tensor(
            [(k + 1) ** (1.0 - self.alpha) - k ** (1.0 - self.alpha) for k in range(self.Nt)],
            dtype=torch.float32,
            device=self.device
        )
        self.dx = 1.0 / (self.Nx - 1)
        self.dt = self.T / self.Nt
        w_x = torch.ones(self.Nx, device=self.device)
        w_x[0] = 0.5
        w_x[-1] = 0.5
        w_x = w_x * self.dx
        self.w_x = w_x


        w_t = torch.ones(self.Nt, device=self.device)
        w_t[0] = 0.5
        w_t[-1] = 0.5
        w_t = w_t * self.dt
        self.w_t = w_t

        self.w_x_np = w_x.detach().cpu().numpy()
        self.w_t_np = w_t.detach().cpu().numpy()

def u0_fn_torch(x):
    return x * (1.0 - x) / torch.abs(x - 0.5)**0.45

def u0_fn_np(x):
    return x * (1.0 - x) / np.abs(x - 0.5)**0.45

def mittag_leffler_alpha(alpha, x, dps=16):
    """
    Stable real-integral evaluation of E_{alpha,1}(-x), 0<alpha<1, x>=0.

    Uses the contour-derived real integral
        E_alpha(-x) =
        [sin(pi alpha)/(pi alpha)] *
        \int_0^\infty exp(-x^(1/alpha) * t^(1/alpha)) /
        (t^2 + 2 t cos(pi alpha) + 1) dt
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must satisfy 0 < alpha < 1")
    if x < 0.0:
        raise ValueError("x must satisfy x >= 0")

    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        alpha = mp.mpf(alpha)
        x = mp.mpf(x)

        if x == 0:
            return 1.0

        pref = mp.sin(mp.pi * alpha) / (mp.pi * alpha)
        c = mp.cos(mp.pi * alpha)
        lam = x ** (1 / alpha)

        def integrand(t):
            den = t*t + 2*t*c + 1
            return pref * mp.e**(-lam * (t ** (1 / alpha))) / den

        val = mp.quad(integrand, [0, 1, mp.inf])
        return float(val)

    finally:
        mp.mp.dps = old_dps

def exact_time_factor_mode(lam, t, alpha):
    """
    E_alpha(-lam * t^alpha)
    t can be scalar
    """
    return mittag_leffler_alpha(alpha, lam * (t ** alpha))

class MLP(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=128, depth=4, out_dim=1):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers += [nn.Linear(hidden_dim, out_dim)]
        self.net = nn.Sequential(*layers)
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        xt = torch.cat([x, t], dim=1)
        return self.net(xt)
    
class PINNSubdiffusion(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, t):
        # exact homogeneous Dirichlet BC in x
        return x * (1.0 - x) * self.net(x, t)
    
def second_derivative_x(model, x, t):
    x_req = x.clone().detach().requires_grad_(True)
    t_req = t.clone().detach()

    u = model(x_req, t_req)
    ux = torch.autograd.grad(
        u, x_req,
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
    )[0]
    uxx = torch.autograd.grad(
        ux, x_req,
        grad_outputs=torch.ones_like(ux),
        retain_graph=True,
        create_graph=True
    )[0]
    uxxx = torch.autograd.grad(
        uxx, x_req,
        grad_outputs=torch.ones_like(uxx),
        retain_graph=True,
        create_graph=True
    )[0]
    return uxx, uxxx


def first_derivative_x(model, x, t):
    x_req = x.clone().detach().requires_grad_(True)
    t_req = t.clone().detach()

    u = model(x_req, t_req)
    ux = torch.autograd.grad(
        u, x_req,
        grad_outputs=torch.ones_like(u),
        retain_graph=True,
        create_graph=True
    )[0]
    return ux

def compute_all_u(model, P):
    Nt = P.Nt
    U_list = []
    for n in range(Nt + 1):
        tn = torch.full_like(P.x_grid, P.t_grid[n])
        un = model(P.x_grid, tn).squeeze(1)
        U_list.append(un)
    return torch.stack(U_list, dim=0)  # [Nt+1, Nx]

def compute_all_ux(model, P):
    Nt = P.Nt
    Ux_list = []
    for n in range(Nt + 1):
        tn = torch.full_like(P.x_grid, P.t_grid[n])
        ux_n = first_derivative_x(model, P.x_grid, tn).squeeze(1)
        Ux_list.append(ux_n)
    return torch.stack(Ux_list, dim=0)  # [Nt+1, Nx]

def compute_l1_caputo(U, P):
    Nt = P.Nt
    D = torch.zeros_like(U)
    for n in range(1, Nt + 1):
        acc = 0.0
        for k in range(n):
            acc = acc + P.b[k] * (U[n - k, :] - U[n - k - 1, :])
        D[n, :] = P.l1_prefactor * acc
    return D

def residual_lp_L2_power(model, P):
    """
    Computes a discrete version of
      int_0^T ||R(.,t)||_{L^2}^p dt
    where
      R = D_t^alpha u - u_xx
    """
    U = compute_all_u(model, P)
    D_alpha_U = compute_l1_caputo(U, P)
    D_alpha_Ux = compute_all_ux(model, P)

    time_vals = []
    time_vals_W1 = []
    for n in range(1, P.Nt + 1):
        tn = torch.full_like(P.x_grid, P.t_grid[n])
        uxx_n, uxxx_n = second_derivative_x(model, P.x_grid, tn)
        uxx_n.squeeze_(1)
        uxxx_n.squeeze_(1)
        res_n = D_alpha_U[n, :] - uxx_n
        res_nx = D_alpha_Ux[n, :] - uxxx_n

        l2_sq = torch.sum(P.w_x * res_n**2)
        h1_sq = torch.sum(P.w_x * res_n**2 + P.w_x * res_nx**2)
        h1_norm = torch.sqrt(h1_sq + 1e-14)
        l2_norm = torch.sqrt(l2_sq + 1e-14)
        time_vals.append(l2_norm ** P.p_norm)
        time_vals_W1.append( ((P.Nt - n + 1)*P.dt)**P_alpha(P.alpha) * h1_norm )

    time_vals = torch.stack(time_vals)   # [Nt]
    time_vals_W1 = torch.stack(time_vals_W1)   # [Nt]
    return torch.sum(P.w_t * time_vals) + torch.sum(P.w_t * time_vals_W1)

def P_alpha(alpha):
    if alpha < 0.5:
        return alpha/2 - 1
    elif alpha == 0.5:
        return -0.8
    else:
        return - (alpha + 1)/2
    


def terminal_H2_loss(model, P, u_trueT, uxx_trueT):
    """
    ||u_theta(.,T) - uT||_{H^2}^2
    """
    tT = torch.full_like(P.x_grid, P.T)
    u_predT = model(P.x_grid, tT).squeeze(1)
    uxx_predT = second_derivative_x(model, P.x_grid, tT)[0].squeeze(1)
    #print(torch.mean((u_predT - u_trueT)**2))
    return torch.sum(P.w_x * ((u_predT - u_trueT)**2 + (uxx_predT - uxx_trueT)**2))

def total_loss(model, P, u_trueT, uxx_trueT):
    loss_res = residual_lp_L2_power(model, P)
    loss_ic = terminal_H2_loss(model, P, u_trueT, uxx_trueT)
    #loss_W1 = residual_H1_power(model, P)
    loss = loss_res + P.lambda_ic * loss_ic #+ loss_W1
    return loss, loss_res, loss_ic

def compute_sine_coefficients(u0_np_func, M, Nxq=2000):
    """
    Compute coefficients c_m = 2 int_0^1 u0(x) sin(m pi x) dx
    by trapezoidal rule on a fine grid.
    """
    xq = np.linspace(0.0, 1.0, Nxq)
    dxq = 1.0 / (Nxq - 1)
    wq = np.ones(Nxq)
    wq[0] = 0.5
    wq[-1] = 0.5
    wq *= dxq

    u0_vals = u0_np_func(xq)
    coeffs = np.zeros(M, dtype=np.float64)

    for m in range(1, M + 1):
        basis = np.sin(m * np.pi * xq)
        coeffs[m - 1] = 2.0 * np.sum(wq * u0_vals * basis)

    return coeffs

def build_reference_solution_general_u0(x_array, t_array, alpha, coeffs):
    """
    Returns:
      U_exact  shape [Nt+1, Nx]
      Ux_exact shape [Nt+1, Nx]
    """
    Nt1 = len(t_array)
    Nx1 = len(x_array)
    M = len(coeffs)

    U_exact = np.zeros((Nt1, Nx1), dtype=np.float64)
    Ux_exact = np.zeros((Nt1, Nx1), dtype=np.float64)

    # Precompute spatial basis
    sin_basis = np.zeros((M, Nx1), dtype=np.float64)
    cos_basis = np.zeros((M, Nx1), dtype=np.float64)
    lambdas = np.zeros(M, dtype=np.float64)

    for m in range(1, M + 1):
        sin_basis[m - 1, :] = np.sin(m * np.pi * x_array)
        cos_basis[m - 1, :] = np.cos(m * np.pi * x_array)
        lambdas[m - 1] = (m * np.pi) ** 2

    for n, tn in enumerate(t_array):
        for m in range(M):
            Em = exact_time_factor_mode(lambdas[m], tn, alpha)
            U_exact[n, :] += coeffs[m] * Em * sin_basis[m, :]
            Ux_exact[n, :] += coeffs[m] * Em * ((m + 1) * np.pi) * cos_basis[m, :]

    return U_exact, Ux_exact

def uT_fn_torch(x, alpha, coeffs, T):
    """
    Returns u(x,T) and u_xx(x,T) for the general initial condition case.
    """
    M = len(coeffs)
    x_col = x.view(-1, 1) if x.dim() == 1 else x
    uT_exact = torch.zeros_like(x_col)
    uxxT_exact = torch.zeros_like(x_col)

    for m in range(1, M + 1):
        lam = (m * np.pi) ** 2
        Em = exact_time_factor_mode(lam, T, alpha)
        basis = torch.sin(m * np.pi * x_col)
        uT_exact += coeffs[m - 1] * Em * basis
        uxxT_exact -= coeffs[m - 1] * Em * lam * basis
    return uT_exact, uxxT_exact


def train(P):
    net = MLP(in_dim=P.in_dim, hidden_dim=P.hidden_dim, depth=P.depth, out_dim=P.out_dim).to(P.device)
    model = PINNSubdiffusion(net).to(P.device)

    print("Computing sine coefficients for general u0 ...")
    coeffs = compute_sine_coefficients(u0_fn_np, P.M_modes, Nxq=P.Nx_coeff)
    u_trueT, uxx_trueT = uT_fn_torch(P.x_grid, P.alpha, coeffs, P.T)
    u_trueT = u_trueT.squeeze(1)
    uxx_trueT = uxx_trueT.squeeze(1)

    optimizer = torch.optim.Adam(model.parameters(), lr=P.lr)
    start_time = time.time()
    loss_hist = []
    loss_res_hist = []
    loss_ic_hist = []
    loss_W1_hist = []
    for epoch in range(1, P.epochs_adam + 1):
        optimizer.zero_grad()
        loss, loss_res, loss_ic = total_loss(model, P, u_trueT, uxx_trueT)
        loss.backward()
        optimizer.step()
        loss_hist.append(loss.item())
        loss_res_hist.append(loss_res.item())
        loss_ic_hist.append(loss_ic.item())
        #loss_W1_hist.append(loss_W1.item())

        if epoch % 200 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:5d} | "
                f"Total = {loss.item():.6e} | "
                f"Residual = {loss_res.item():.6e} | "
                f"Terminal = {loss_ic.item():.6e} | "
                #f"W1 = {loss_W1.item():.6e}"
            )
    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed:.2f} seconds.")


    print("Building reference exact solution from sine expansion ...")
    U_exact, Ux_exact = build_reference_solution_general_u0(P.x_np, P.t_np, P.alpha, coeffs)
    model.eval()
    with torch.no_grad():
        U_pred = compute_all_u(model, P).detach().cpu().numpy()

    Ux_pred = []
    for n in range(P.Nt + 1):
        tn = torch.full_like(P.x_grid, P.t_grid[n])
        ux_n = first_derivative_x(model, P.x_grid, tn).detach().cpu().numpy().flatten()
        Ux_pred.append(ux_n)
    Ux_pred = np.array(Ux_pred)
# ============================================================
# Error in L^p(0,T;H^1)
# ============================================================

    h1_err_powers = []
    for n in range(1, P.Nt + 1):
        eu = U_pred[n, :] - U_exact[n, :]
        eux = Ux_pred[n, :] - Ux_exact[n, :]

        h1_sq = np.sum(P.w_x_np * (eu**2 + eux**2))
        h1_norm = math.sqrt(h1_sq)
        h1_err_powers.append(h1_norm ** P.p_norm)
    Lp_H1_error = (np.sum(P.w_t_np * np.array(h1_err_powers))) ** (1.0 / P.p_norm)
    print(f"\nDiscrete L^{P.p_norm}(0,T;H^1) error = {Lp_H1_error:.6e}")
# Initial error
    e0 = U_pred[0, :] - u0_fn_np(P.x_np)
    ic_error = math.sqrt(np.sum(P.w_x_np * e0**2))
    print(f"Initial L^2 error = {ic_error:.6e}")

# Also optional L^inf_t L^2_x error
    l2_errors = []
    for n in range(P.Nt + 1):
        eu = U_pred[n, :] - U_exact[n, :]
        l2_sq = np.sum(P.w_x_np * eu**2)
        l2_errors.append(math.sqrt(l2_sq))
    print(f"Discrete L^inf(0,T;L^2) error = {max(l2_errors):.6e}")

    plt.figure(figsize=(7, 4))
    plt.plot(P.x_np, u0_fn_np(P.x_np), 'k-', lw=2, label='u0(x)')
    plt.plot(P.x_np, U_pred[0, :], 'r--', lw=2, label='PINN at t=0')
    plt.xlabel("x")
    plt.ylabel("u(x,0)")
    plt.title("Initial condition fit")
    plt.legend()
    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(7, 4))
    plt.plot(P.x_np, U_exact[-1, :], 'k-', lw=2, label='Reference exact')
    plt.plot(P.x_np, U_pred[-1, :], 'r--', lw=2, label='PINN')
    plt.xlabel("x")
    plt.ylabel("u(x,T)")
    plt.title(f"Solution at T={P.T}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.semilogy(loss_hist, label='Total')
    plt.semilogy(loss_res_hist, label='Residual')
    plt.semilogy(loss_ic_hist, label='Initial')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training history")
    plt.legend()
    plt.tight_layout()
    plt.show()
    h1_errs = []
    for n in range(P.Nt + 1):
        eu = U_pred[n, :] - U_exact[n, :]
        eux = Ux_pred[n, :] - Ux_exact[n, :]
        h1_sq = np.sum(P.w_x_np * (eu**2 + eux**2))
        h1_errs.append(math.sqrt(h1_sq))
    plt.figure(figsize=(7, 4))
    plt.plot(P.t_np, h1_errs, 'b-o', ms=3)
    plt.xlabel("t")
    plt.ylabel("H1 error")
    plt.title("Pointwise H1 error")
    plt.tight_layout()
    plt.show()