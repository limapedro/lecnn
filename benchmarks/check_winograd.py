import numpy as np

rng = np.random.default_rng(0)
x = rng.standard_normal((1, 2, 6, 6)).astype(np.float64)
w = rng.standard_normal((3, 2, 3, 3)).astype(np.float64)
b = rng.standard_normal(3)

# direct conv pad1 stride1
xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
out_ref = np.zeros((1, 3, 6, 6))
for oc in range(3):
    acc = np.full((6, 6), b[oc])
    for ic in range(2):
        for ky in range(3):
            for kx in range(3):
                acc += xp[0, ic, ky:ky + 6, kx:kx + 6] * w[oc, ic, ky, kx]
    out_ref[0, oc] = acc

G = np.array([[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]], float)
Bt = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], float)
At = np.array([[1, 1, 1, 0], [0, 1, -1, 1]], float)

U = np.einsum('ai,ocik,bk->oabc', G, w[0:1].transpose(0, 1, 2, 3)[0:1], G) if False else None
# U per (oc,ic): G w G^T  -> [4,4]
U = np.zeros((3, 2, 4, 4))
for oc in range(3):
    for ic in range(2):
        U[oc, ic] = G @ w[oc, ic] @ G.T

th = tw = 3
D = np.zeros((2, 4, 4, th, tw))
for ic in range(2):
    for ty in range(th):
        for tx in range(tw):
            patch = xp[0, ic, ty * 2:ty * 2 + 4, tx * 2:tx * 2 + 4]
            D[ic] += 0  # noop
            D[ic, :, :, ty, tx] = Bt @ patch @ Bt.T

M = np.einsum('ocab,icab->o', U[0], D[0]) if False else np.zeros((3, 4, 4, th, tw))
# M[oc,a,b,ty,tx] = sum_ic U[oc,ic,a,b]*D[ic,a,b,ty,tx]
M = np.einsum('ocij,cijxy->oijxy', U, D)

out = np.zeros_like(out_ref)
for oc in range(3):
    for ty in range(th):
        for tx in range(tw):
            m = M[oc, :, :, ty, tx]
            o = At @ m @ At.T + b[oc]
            out[0, oc, ty * 2:ty * 2 + 2, tx * 2:tx * 2 + 2] = o

print('max diff:', np.abs(out - out_ref).max())
