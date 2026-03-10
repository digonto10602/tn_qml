# dmrg_tfim_gpu_dense.py
# Dense two-site DMRG baseline that RUNS on your tn-qml stack.
# Uses the same env contraction convention as your working expectation code.

import cupy as cp
from cuquantum import tensornet as tn

DT = cp.complex128
RT = cp.float64

# Pauli matrices
I2 = cp.eye(2, dtype=DT)
X  = cp.array([[0, 1],[1, 0]], dtype=DT)
Z  = cp.array([[1, 0],[0,-1]], dtype=DT)

# -----------------------
# TFIM MPO (open chain)
# H = -J sum Z_i Z_{i+1} - h sum X_i
# W[i] shape (wL, wR, s_in, s_out), bond dim = 3
# -----------------------
def tfim_mpo(L, J=1.0, h=1.0, dtype=DT):
    J = RT(J); h = RT(h)
    W = []

    W_bulk = cp.zeros((3, 3, 2, 2), dtype=dtype)
    W_bulk[0,0] = I2
    W_bulk[2,2] = I2
    W_bulk[0,1] = Z
    W_bulk[1,2] = (-J) * Z
    W_bulk[0,2] = (-h) * X

    W_left = cp.zeros((1, 3, 2, 2), dtype=dtype)
    W_left[0,0] = I2
    W_left[0,1] = Z
    W_left[0,2] = (-h) * X

    W_right = cp.zeros((3, 1, 2, 2), dtype=dtype)
    W_right[0,0] = I2
    W_right[1,0] = (-J) * Z
    W_right[2,0] = I2

    for i in range(L):
        if i == 0:
            W.append(W_left)
        elif i == L - 1:
            W.append(W_right)
        else:
            W.append(W_bulk)
    return W

# -----------------------
# MPS utilities
# A[i] shape (Dl, s, Dr)
# -----------------------
def random_mps(L, d=2, chi=16, dtype=DT):
    A = []
    for i in range(L):
        cl = 1 if i == 0 else chi
        cr = 1 if i == L - 1 else chi
        xr = cp.random.randn(cl, d, cr).astype(RT)
        xi = cp.random.randn(cl, d, cr).astype(RT)
        A.append((xr + 1j*xi).astype(dtype))
    return A

def left_canonicalize(A):
    L = len(A)
    for i in range(L - 1):
        cl, d, cr = A[i].shape
        Q, R = cp.linalg.qr(A[i].reshape(cl*d, cr))
        new_cr = Q.shape[1]
        A[i] = Q.reshape(cl, d, new_cr)
        A[i + 1] = cp.tensordot(R, A[i + 1], axes=(1, 0))
    return A

def normalize_left_canonical(A):
    # after left-canonicalization, norm is in last tensor
    norm2 = tn.contract("lsa,lsb->ab", cp.conjugate(A[-1]), A[-1]).reshape(())
    A[-1] /= cp.sqrt(norm2)
    return A

# -----------------------
# Environment updates (YOUR working convention)
# Lenv: (aL, wL, aL')
# Renv: (aR, wR, aR')
# -----------------------
def update_left_env(Lenv, Ai, Wi):
    Aic = cp.conjugate(Ai)
    return tn.contract("lmr,lsa,mnst,rtd->and", Lenv, Ai, Wi, Aic)

def update_right_env(Rnext, Ai, Wi):
    Aic = cp.conjugate(Ai)
    return tn.contract("lsa,mnst,rtc,anc->lmr", Ai, Wi, Aic, Rnext)

def build_left_envs(A, W):
    L = len(A)
    Ls = [None] * (L + 1)
    Ls[0] = cp.ones((1, 1, 1), dtype=DT)
    for i in range(L):
        Ls[i + 1] = update_left_env(Ls[i], A[i], W[i])
    return Ls

def build_right_envs(A, W):
    L = len(A)
    Rs = [None] * (L + 1)
    Rs[L] = cp.ones((1, 1, 1), dtype=DT)
    for i in range(L - 1, -1, -1):
        Rs[i] = update_right_env(Rs[i + 1], A[i], W[i])
    return Rs

def mps_mpo_mps_expectation(A, W):
    E = cp.ones((1, 1, 1), dtype=DT)
    for Ai, Wi in zip(A, W):
        E = update_left_env(E, Ai, Wi)
    return E.reshape(())

# -----------------------
# Correct two-site Heff apply (consistent indices)
#
# Lenv: (al, wl, al')
# Renv: (ar, wr, ar')
# W1: (wl, wm, s, u)
# W2: (wm, wr, t, v)
# theta: (al', s, t, ar)   NOTE: left "bra" index is al' to match Lenv third index,
#                           right "ket" index is ar to match Renv first index.
#
# out: (al, u, v, ar')
# -----------------------
def heff_apply(theta, Lenv, W1, W2, Renv):
    return tn.contract("alx,xmyu,mp tv,rtz,ast r->luvz",
                       Lenv, W1, W2, Renv, theta)

# The above string still contains spaces; TensorNet forbids spaces.
# Let's write it properly with single-letter labels:

def heff_apply(theta, Lenv, W1, W2, Renv):
    # Lenv: a b c
    # W1:   b d s u
    # W2:   d e t v
    # Renv: r e z
    # theta:c s t r
    # out:  a u v z
    return tn.contract("abc,bdsu,detv,rez,cstr->auvz", Lenv, W1, W2, Renv, theta)

# -----------------------
# Two-site dense update
# -----------------------
def two_site_update_dense(A, W, Ls, Rs, i, chi_max=64):
    A1, A2 = A[i], A[i + 1]
    W1, W2 = W[i], W[i + 1]

    theta0 = tn.contract("lsb,btr->lstr", A1, A2)  # (al, s, t, ar)
    al, s, t, ar = theta0.shape
    N = al * s * t * ar

    Lenv = Ls[i]      # (al_out, wl, al_in) but here al_out==al_in for expectation-style envs
    Renv = Rs[i + 2]  # (ar_in, wr, ar_out)

    # Build dense Heff by applying to basis vectors
    eye = cp.eye(N, dtype=DT)
    H = cp.empty((N, N), dtype=DT)

    for j in range(N):
        th = eye[:, j].reshape(al, s, t, ar)
        out = heff_apply(th, Lenv, W1, W2, Renv)   # (al, s, t, ar) -> actually (al, u, v, ar_out)
        H[:, j] = out.reshape(N)

    # Hermitize for numerical safety
    H = (H + H.conjugate().T) * RT(0.5)

    evals, evecs = cp.linalg.eigh(H)
    gs = evecs[:, 0].reshape(al, s, t, ar)

    # SVD split + truncate
    M = gs.reshape(al * s, t * ar)
    U, Svals, Vh = cp.linalg.svd(M, full_matrices=False)

    chi_new = int(min(chi_max, Svals.shape[0]))
    U = U[:, :chi_new]
    Svals = Svals[:chi_new]
    Vh = Vh[:chi_new, :]

    A[i]     = U.reshape(al, s, chi_new)
    A[i + 1] = (Svals[:, None] * Vh).reshape(chi_new, t, ar)

    return evals[0]

def dmrg_sweep_dense(A, W, chi_max=64):
    L = len(A)

    # Left -> Right
    for i in range(L - 1):
        Ls = build_left_envs(A, W)
        Rs = build_right_envs(A, W)
        two_site_update_dense(A, W, Ls, Rs, i, chi_max=chi_max)
    A = normalize_left_canonical(left_canonicalize(A))

    # Right -> Left
    for i in range(L - 2, -1, -1):
        Ls = build_left_envs(A, W)
        Rs = build_right_envs(A, W)
        two_site_update_dense(A, W, Ls, Rs, i, chi_max=chi_max)
    A = normalize_left_canonical(left_canonicalize(A))

    return A

if __name__ == "__main__":
    cp.random.seed(0)

    # Keep small: dense local solve scales as N^3
    L = 8
    chi_init = 6
    chi_max  = 10
    J, h = 1.0, 0.8

    W = tfim_mpo(L, J=J, h=h)
    A = normalize_left_canonical(left_canonicalize(random_mps(L, chi=chi_init)))

    for sweep in range(1, 6):
        A = dmrg_sweep_dense(A, W, chi_max=chi_max)
        E = mps_mpo_mps_expectation(A, W)
        cp.cuda.Stream.null.synchronize()
        print(f"sweep {sweep:02d}  E = {float(E.real.get()): .12f}  imag={float(E.imag.get()): .3e}")