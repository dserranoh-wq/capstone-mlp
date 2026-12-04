"""Reproduce todas las cifras del informe: perceptron multicapa (MLP) visto
como un problema de algebra lineal numerica.
  E1  verificacion de la retropropagacion con derivada de paso complejo
  E2  error de las diferencias finitas frente al paso epsilon
  E3  coste: retropropagacion frente a diferencias finitas
  E4  frontera de estabilidad del gradiente descendente (problema cuadratico)
  E5  condicionamiento: iteraciones frente a kappa y estandarizacion
  E6  desvanecimiento del gradiente con la profundidad
  E7  MLP no lineal: Hessiano en el minimo y estabilidad local
Uso: python mlp.py   ->  escribe resultados.json   (unos 20 segundos)"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')   # tiempos en un solo nucleo
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json, time
import numpy as np
from scipy.optimize import minimize

U = np.finfo(float).eps / 2                         # unidad de redondeo, 1.11e-16


# ---------------------------------------------------------------------------
#  El MLP: Z_l = W_l A_{l-1} + b_l 1^T,  A_l = sigma(Z_l) (l < L),  A_L = Z_L
#  Perdida: J = 1/(2m) ||A_L - Y||_F^2.  Todo funciona tambien con numeros
#  complejos (necesario para la derivada de paso complejo).
# ---------------------------------------------------------------------------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# (sigma, sigma') con sigma' expresada con Z y A = sigma(Z) para no recalcular
ACT = {'tanh':    (np.tanh, lambda z, a: 1.0 - a * a),
       'sigmoid': (sigmoid, lambda z, a: a * (1.0 - a)),
       'relu':    (lambda z: np.maximum(z, 0.0), lambda z, a: (z > 0) * 1.0)}


def init(sizes, rng, gain=1.0, bias=0.0):
    """W_l ~ N(0, gain/n_{l-1}); b_l ~ N(0, bias^2)."""
    return [(rng.standard_normal((n, k)) * np.sqrt(gain / k), bias * rng.standard_normal((n, 1)))
            for k, n in zip(sizes[:-1], sizes[1:])]


def forward(params, X, act):
    s, _ = ACT[act]
    A = [X]; Z = []
    for l, (W, b) in enumerate(params):
        Z.append(W @ A[-1] + b)
        A.append(s(Z[-1]) if l < len(params) - 1 else Z[-1])
    return Z, A


def loss(params, X, Y, act):
    _, A = forward(params, X, act)
    R = A[-1] - Y
    return np.sum(R * R) / (2 * X.shape[1])          # sin conjugar: analitica


def backprop(params, X, Y, act, deltas=False):
    """Gradiente exacto por retropropagacion (Algoritmo 1 del informe)."""
    _, ds = ACT[act]
    Z, A = forward(params, X, act)
    D = (A[-1] - Y) / X.shape[1]                       # Delta_L
    grads = [None] * len(params); Ds = [None] * len(params)
    for l in range(len(params) - 1, -1, -1):
        W, _ = params[l]
        Ds[l] = D
        grads[l] = (D @ A[l].T, D.sum(axis=1, keepdims=True))
        if l > 0:
            D = (W.T @ D) * ds(Z[l - 1], A[l])         # Delta_{l-1}
    return (grads, Ds) if deltas else grads


def flat(params):
    return np.concatenate([np.r_[W.ravel(), b.ravel()] for W, b in params])


def unflat(theta, sizes):
    out, i = [], 0
    for k, n in zip(sizes[:-1], sizes[1:]):
        W = theta[i:i + n * k].reshape(n, k); i += n * k
        b = theta[i:i + n].reshape(n, 1); i += n
        out.append((W, b))
    return out


def nparams(sizes):
    return sum(n * (k + 1) for k, n in zip(sizes[:-1], sizes[1:]))


def J(theta, sizes, X, Y, act):
    return loss(unflat(theta, sizes), X, Y, act)


def gradJ(theta, sizes, X, Y, act):
    return flat(backprop(unflat(theta, sizes), X, Y, act))


def grad_complex_step(theta, sizes, X, Y, act, h=1e-30):
    g = np.zeros(theta.size)
    for j in range(theta.size):
        t = theta.astype(complex); t[j] += 1j * h
        g[j] = J(t, sizes, X, Y, act).imag / h
    return g


def grad_central(theta, sizes, X, Y, act, eps):
    g = np.zeros(theta.size)
    for j in range(theta.size):
        tp = theta.copy(); tp[j] += eps
        tm = theta.copy(); tm[j] -= eps
        g[j] = (J(tp, sizes, X, Y, act) - J(tm, sizes, X, Y, act)) / (2 * eps)
    return g


def hessian_complex_step(theta, sizes, X, Y, act, h=1e-30):
    """Columnas H e_j = Im grad(theta + i h e_j) / h (exactas al redondeo)."""
    P = theta.size; H = np.zeros((P, P))
    for j in range(P):
        t = theta.astype(complex); t[j] += 1j * h
        H[:, j] = flat(backprop(unflat(t, sizes), X, Y, act)).imag / h
    return 0.5 * (H + H.T)


def timeit(f, rep):
    ts = []
    for _ in range(rep):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


res = {'u': U}

# ---------------------------------------------------------------------------
# E1: retropropagacion frente a paso complejo (h = 1e-30) y a dif. centrada
# ---------------------------------------------------------------------------
rng = np.random.default_rng(1)
res['E1'] = []
for sizes, act in [([1, 10, 1], 'tanh'), ([3, 8, 8, 2], 'sigmoid'),
                   ([5, 16, 16, 16, 3], 'tanh'), ([10, 32, 32, 1], 'sigmoid')]:
    m = 32
    X = rng.standard_normal((sizes[0], m)); Y = rng.standard_normal((sizes[-1], m))
    th = flat(init(sizes, rng, bias=0.5))
    g = gradJ(th, sizes, X, Y, act)
    gc = grad_complex_step(th, sizes, X, Y, act)
    gd = grad_central(th, sizes, X, Y, act, U**(1 / 3))
    nrm = np.linalg.norm(gc, np.inf)
    res['E1'].append(dict(sizes=sizes, act=act, P=int(th.size), m=m,
                          err_cs=float(np.linalg.norm(g - gc, np.inf) / nrm),
                          err_dc=float(np.linalg.norm(g - gd, np.inf) / nrm)))

# ---------------------------------------------------------------------------
# E2: derivada direccional por diferencias finitas en funcion de epsilon
# ---------------------------------------------------------------------------
sizes, act, m = [3, 8, 8, 2], 'tanh', 64
rng = np.random.default_rng(2)
X = rng.standard_normal((3, m)); Y = rng.standard_normal((2, m))
th = flat(init(sizes, rng, bias=0.5))
v = rng.standard_normal(th.size); v /= np.linalg.norm(v)
f = lambda t: J(t, sizes, X, Y, act)
D = gradJ(th, sizes, X, Y, act) @ v                  # derivada exacta (BP)
Dcs = f(th + 1e-30j * v).imag / 1e-30
H = hessian_complex_step(th, sizes, X, Y, act)
M2 = float(v @ H @ v)                                 # f'' en la direccion v
h3 = 1e-3                                             # f''' por dif. centrada de g'v
g3 = lambda t: float(gradJ(t, sizes, X, Y, act) @ v)
M3 = (g3(th + h3 * v) - 2 * g3(th) + g3(th - h3 * v)) / h3**2
f0 = f(th)
rows = []
for k in range(1, 15):
    e = 10.0**(-k)
    fwd = (f(th + e * v) - f0) / e
    cen = (f(th + e * v) - f(th - e * v)) / (2 * e)
    cs = f(th + 1j * e * v).imag / e
    rows.append(dict(eps=e, fwd=abs(fwd - D) / abs(D), cen=abs(cen - D) / abs(D),
                     cs=abs(cs - D) / abs(D)))
ef = U * abs(f0)
res['E2'] = dict(D=float(D), Dcs_relerr=float(abs(Dcs - D) / abs(D)), f0=float(f0),
                 M2=M2, M3=float(M3), rows=rows,
                 eps_opt_fwd=float(2 * np.sqrt(ef / abs(M2))),
                 eps_opt_cen=float((3 * ef / abs(M3))**(1 / 3)),
                 err_opt_fwd=float(2 * np.sqrt(ef * abs(M2)) / abs(D)),
                 err_opt_cen=float(1.5 * (ef**2 * abs(M3) / 3)**(1 / 3) / abs(D)))

# ---------------------------------------------------------------------------
# E3: coste.  Red [8, n, n, 1], m = 128, tanh.  Medianas de varios tiempos.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(3); res['E3'] = []
for n in [4, 8, 16, 32, 64, 128]:
    sizes = [8, n, n, 1]; m = 128
    X = rng.standard_normal((8, m)); Y = rng.standard_normal((1, m))
    params = init(sizes, rng); th = flat(params); P = th.size
    tf = timeit(lambda: loss(params, X, Y, 'tanh'), 501)
    tb = timeit(lambda: backprop(params, X, Y, 'tanh'), 501)
    td = timeit(lambda: grad_central(th, sizes, X, Y, 'tanh', 1e-5), 3 if P < 5000 else 1)
    S = sum(a * b for a, b in zip(sizes[:-1], sizes[1:])); S2 = S - sizes[0] * sizes[1]
    res['E3'].append(dict(n=n, P=int(P), flops_f=2 * m * S, ratio_pred=(2 * S + S2) / S,
                          t_fwd=tf, t_bp=tb, t_dc=td))

# ---------------------------------------------------------------------------
# E4: solo la capa de salida (rasgos tanh fijos): problema cuadratico
#     J(w) = 1/(2m)||Phi^T w - y||^2,  H = Phi Phi^T / m
# ---------------------------------------------------------------------------
rng = np.random.default_rng(4)
m, nh = 100, 5
x = np.linspace(-1, 1, m)[None, :]; y = np.sin(np.pi * x)
W1 = 2.0 * rng.standard_normal((nh, 1)); b1 = rng.standard_normal((nh, 1))
Phi = np.vstack([np.tanh(W1 @ x + b1), np.ones((1, m))])      # (nh+1) x m
H = Phi @ Phi.T / m; lam, V = np.linalg.eigh(H)
wstar = np.linalg.lstsq(Phi.T, y.ravel(), rcond=None)[0]
Jstar = float(np.sum((Phi.T @ wstar - y.ravel())**2) / (2 * m))
res['E4'] = dict(lmax=float(lam[-1]), lmin=float(lam[0]), kappa=float(lam[-1] / lam[0]),
                 Jstar=Jstar, runs={})
K = 300
for c in [0.5, 0.98, 1.02]:
    eta = c * 2 / lam[-1]; w = np.zeros(nh + 1); Js = []; Jpred = []
    e0 = V.T @ (np.zeros(nh + 1) - wstar)              # coordenadas espectrales
    for k in range(K + 1):
        Js.append(float(np.sum((Phi.T @ w - y.ravel())**2) / (2 * m)))
        Jpred.append(Jstar + 0.5 * float(np.sum(lam * (e0 * (1 - eta * lam)**k)**2)))
        w = w - eta * (Phi @ (Phi.T @ w - y.ravel()) / m)
    Js, Jpred = np.array(Js), np.array(Jpred)
    res['E4']['runs'][str(c)] = dict(eta=float(eta), rho=float(np.max(np.abs(1 - eta * lam))),
        J=Js.tolist(), maxrel=float(np.max(np.abs(Js - Jpred) / Jpred)),
        growth=float(np.sqrt((Js[K] - Jstar) / (Js[K - 100] - Jstar))**(1 / 100)))

# ---------------------------------------------------------------------------
# E5a: iteraciones frente a kappa(H) (regresion lineal sintetica, d = 20)
# E5b: estandarizacion de entradas con escalas distintas
# ---------------------------------------------------------------------------
def gd_iters(Xa, y, eta, tol, kmax=10**7):
    """GD sobre J(w) = 1/(2m)||Xa^T w - y||^2 hasta ||w - w*|| <= tol ||w0 - w*||."""
    m = Xa.shape[1]; ws = np.linalg.lstsq(Xa.T, y, rcond=None)[0]
    G = Xa @ Xa.T / m; c = Xa @ y / m
    w = np.zeros(Xa.shape[0]); e0 = np.linalg.norm(w - ws)
    for k in range(kmax):
        if np.linalg.norm(w - ws) <= tol * e0:
            return k
        w = w - eta * (G @ w - c)
    return kmax

rng = np.random.default_rng(5); d, m, tol = 20, 200, 1e-6
Q1, _ = np.linalg.qr(rng.standard_normal((d, d))); Q2, _ = np.linalg.qr(rng.standard_normal((m, d)))
res['E5a'] = []
for kap in [10, 30, 100, 300, 1000, 3000]:
    s = np.sqrt(m) * np.logspace(0, -0.5 * np.log10(kap), d)   # kappa(H) = kap
    Xa = Q1 @ np.diag(s) @ Q2.T; y = rng.standard_normal(m)
    lam = np.linalg.eigvalsh(Xa @ Xa.T / m)
    out = dict(kappa=float(lam[-1] / lam[0]))
    for name, eta in [('inv', 1 / lam[-1]), ('opt', 2 / (lam[-1] + lam[0]))]:
        rho = max(abs(1 - eta * lam[0]), abs(1 - eta * lam[-1]))
        out[name] = dict(obs=gd_iters(Xa, y, eta, tol), pred=float(np.log(tol) / np.log(rho)))
    res['E5a'].append(out)

rng = np.random.default_rng(6); m = 200
raw = np.vstack([rng.uniform(0, 1, m), rng.uniform(0, 100, m), rng.uniform(1000, 2000, m)])
ytrue = 2 * raw[0] - 0.03 * raw[1] + 0.002 * raw[2] + 0.1 * rng.standard_normal(m)
res['E5b'] = {}
for name, Xf in [('crudo', raw),
                 ('estandarizado', (raw - raw.mean(1, keepdims=True)) / raw.std(1, keepdims=True))]:
    Xa = np.vstack([Xf, np.ones(m)]); lam = np.linalg.eigvalsh(Xa @ Xa.T / m)
    eta = 1 / lam[-1]; rho = 1 - lam[0] / lam[-1]
    res['E5b'][name] = dict(lmax=float(lam[-1]), lmin=float(lam[0]), kappa=float(lam[-1] / lam[0]),
                            pred=float(np.log(tol) / np.log(rho)),
                            obs=gd_iters(Xa, ytrue, eta, tol, kmax=200000))

# ---------------------------------------------------------------------------
# E6: senal de error ||Delta_l||_F por capa en la inicializacion
#     red [64, 64 x D, 1], m = 256; cota: prod_{l} s ||W_l||_2
# ---------------------------------------------------------------------------
rng = np.random.default_rng(7); res['E6'] = {}
m, n, Dmax = 256, 64, 20
X = rng.standard_normal((n, m)); Y = rng.standard_normal((1, m))
for act, gain, s in [('sigmoid', 1.0, 0.25), ('tanh', 1.0, 1.0), ('relu', 2.0, 1.0)]:
    sizes = [n] + [n] * Dmax + [1]
    params = init(sizes, np.random.default_rng(70), gain=gain)
    _, Ds = backprop(params, X, Y, act, deltas=True)
    Zs, As = forward(params, X, act)
    rms = [float(np.sqrt(np.mean(ACT[act][1](Zs[l], As[l + 1])**2))) for l in range(len(params) - 1)]
    dn = [float(np.linalg.norm(Dl)) for Dl in Ds]          # l = 1..L (indice 0..L-1)
    Wn = [float(np.linalg.norm(W, 2)) for W, _ in params]
    # cota de ||Delta_l|| / ||Delta_L||: prod_{j=l+1}^{L} s ||W_j||_2
    L = len(params)
    bound = [float(np.prod([s * Wn[j] for j in range(l + 1, L)])) for l in range(L)]
    # estimacion tipica (campo medio): prod_{j=l}^{L-1} sqrt(gain) * rms(sigma'(Z_j))
    typ = [float(np.prod([np.sqrt(gain) * rms[j] for j in range(l, L - 1)])) for l in range(L)]
    res['E6'][act] = dict(delta=dn, Wnorm=Wn, bound_ratio=bound, typ_ratio=typ, rms=rms,
                          ratio=[d_ / dn[-1] for d_ in dn])

# ---------------------------------------------------------------------------
# E7: MLP [1, 10, 1] tanh ajustando sin(2 pi x) en [0, 1], m = 64
# ---------------------------------------------------------------------------
rng = np.random.default_rng(8)
sizes, act, m = [1, 10, 1], 'tanh', 64
x = np.linspace(0, 1, m)[None, :]; y = np.sin(2 * np.pi * x)
th0 = flat(init(sizes, rng, gain=1.0, bias=1.0)) ; th0[:10] *= 6.0     # pendientes ~ escala de x
fJ = lambda t: J(t, sizes, x, y, act); fg = lambda t: gradJ(t, sizes, x, y, act)
opt = minimize(fJ, th0, jac=fg, method='L-BFGS-B',
               options=dict(maxiter=50000, maxfun=100000, gtol=1e-13, ftol=1e-16))
ths = opt.x
H = hessian_complex_step(ths, sizes, x, y, act); lam, V = np.linalg.eigh(H)
vmax = V[:, -1]
res['E7'] = dict(P=int(ths.size), J=float(fJ(ths)), gnorm=float(np.linalg.norm(fg(ths))),
                 nit=int(opt.nit), lam=lam.tolist(),
                 xs=x.ravel().tolist(), fit=forward(unflat(ths, sizes), x, act)[1][-1].ravel().tolist())
res['E7']['local'] = {}
# perturbacion delta * v_max; se mide respecto a la trayectoria sin perturbar
# (asi se elimina la deriva que causa el gradiente residual en theta*)
for c in [0.8, 0.95, 1.05, 1.2]:
    eta = c * 2 / lam[-1]; t = ths + 1e-6 * vmax; tr = ths.copy(); p = []; Js = []
    for k in range(301):
        p.append(float(vmax @ (t - tr))); Js.append(float(fJ(t)))
        t = t - eta * fg(t); tr = tr - eta * fg(tr)
    pr = np.abs(np.array(p[1:21]) / np.array(p[:20]))
    res['E7']['local'][str(c)] = dict(eta=float(eta), pred=float(abs(1 - eta * lam[-1])),
        obs=float(np.median(pr)), p=p, J=Js)
# entrenamiento global por GD desde la misma inicializacion, eta = 1/lambda_max(H*)
eta = 1.0 / lam[-1]; t = th0.copy(); hist = []; viol = 0; Kgd = 200000
rec = set(np.unique(np.round(np.logspace(0, np.log10(Kgd), 60)).astype(int)).tolist()) | {0}
Jt = fJ(t); J0 = Jt; gmin = np.inf
for k in range(Kgd + 1):
    g = fg(t); gn2 = float(g @ g)
    if k < Kgd:
        gmin = min(gmin, gn2)
    if k in rec:
        hist.append((k, float(Jt), float(np.sqrt(gn2))))
    if k == Kgd:
        break
    t = t - eta * g; Jn = fJ(t)
    viol += Jn > Jt - 0.5 * eta * gn2 + 1e-15     # descenso suficiente, ec. (8) del informe
    Jt = Jn
res['E7']['gd'] = dict(eta=float(eta), K=Kgd, hist=hist, final_J=float(Jt), viol=int(viol),
                       gmin=float(np.sqrt(gmin)), bound=float(np.sqrt(2 * (J0 - Jt) / (eta * Kgd))),
                       dist_to_lbfgs=float(np.linalg.norm(t - ths)),
                       fit=forward(unflat(t, sizes), x, act)[1][-1].ravel().tolist())

json.dump(res, open('resultados.json', 'w'), indent=1)
print('Listo: resultados.json')
