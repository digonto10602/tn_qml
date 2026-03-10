import cupy as cp
from cuquantum import tensornet as tn

cp.random.seed(0)

I2 = cp.eye(2, dtype=cp.complex64)
X  = cp.array([[0, 1],[1, 0]], dtype=cp.complex64)
Z  = cp.array([[1, 0],[0,-1]], dtype=cp.complex64)

def random_mps(L, d=2, chi=16, dtype=cp.complex64):
    A = []
    for i in range(L):
        cl = 1 if i == 0 else chi
        cr = 1 if i == L - 1 else chi
        x = cp.random.randn(cl, d, cr) + 1j * cp.random.randn(cl, d, cr)
        A.append(x.astype(dtype))
    return A

def left_canonicalize_and_normalize(A):
    L = len(A)
    for i in range(L - 1):
        cl, d, cr = A[i].shape
        Q, R = cp.linalg.qr(A[i].reshape(cl * d, cr))
        new_cr = Q.shape[1]
        A[i] = Q.reshape(cl, d, new_cr)
        A[i + 1] = cp.tensordot(R, A[i + 1], axes=(1, 0))
    norm2 = tn.contract("lsa,lsb->ab", cp.conjugate(A[-1]), A[-1])
    n = cp.sqrt(norm2.reshape(()))
    A[-1] /= n
    return A

def tfim_mpo(L, J=1.0, h=1.0, dtype=cp.complex64):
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

def mps_mpo_mps_expectation(A, W):
    E = cp.ones((1, 1, 1), dtype=cp.complex64)
    for Ai, Wi in zip(A, W):
        Aic = cp.conjugate(Ai)
        E = tn.contract("lmr,lsa,mnst,rtd->and", E, Ai, Wi, Aic)
    return E.reshape(())

if __name__ == "__main__":
    L, chi = 16, 32
    J, h = 1.0, 0.8
    A = left_canonicalize_and_normalize(random_mps(L, chi=chi))
    H = tfim_mpo(L, J=J, h=h)
    E = mps_mpo_mps_expectation(A, H)
    cp.cuda.Stream.null.synchronize()
    print("TFIM energy <psi|H|psi> =", complex(E.get()))
