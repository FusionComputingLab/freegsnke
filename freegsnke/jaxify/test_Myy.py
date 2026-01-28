import jax
import jax.numpy as jnp
import equinox as eqx
from jax.numpy.fft import rfft, irfft

from .GSstaticsolver import Greens


class Myy_handler(eqx.Module):
    """
    Option B with caching.
    Fast and correct Toeplitz-FFT Myy operator for JAX on CPU/GPU.

    Caches:
      - FFT(gg) at construction time (expensive)
    """

    gg_fft: jax.Array        # (nR, nR, nZ) cached Fourier-domain kernels

    def __init__(self, limiter_handler):

        eqR = limiter_handler.eqR
        eqZ = limiter_handler.eqZ

        nR = eqR.shape[0]
        nZ = eqZ.shape[1]
        
        dz = eqZ[0, 1] - eqZ[0, 0]
        Z = dz * jnp.arange(nZ)
        R = eqR[:, 0]


        # Linear convolution length: L = 2*nZ - 1
        L = 2 * nZ - 1
        L_fft = L // 2 + 1  # rFFT length

        # 1) Build h[i,j,k] = 2π * Greens(R_i, Z_k, R_j, 0) for k=0..nZ-1 (nonnegative ΔZ)
        def build_row(i):
            def build_col(j):
                h = 2.0 * jnp.pi * Greens(R[i], Z, R[j], 0.0)  # shape (nZ,)
                return h
            return jax.vmap(build_col)(jnp.arange(nR))         # (nR, nZ)

        h_full = jax.vmap(build_row)(jnp.arange(nR))            # (nR, nR, nZ)

        # 2) Build symmetric kernel g of length L for *linear* Toeplitz convolution:
        #    g[..., 0]   = h[..., 0]
        #    g[..., k]   = h[..., k]       for k=1..nZ-1
        #    g[..., L-k] = h[..., k]       for k=1..nZ-1
        g = jnp.zeros((nR, nR, L), dtype=h_full.dtype)
        g = g.at[:, :, 0].set(h_full[:, :, 0])
        k = jnp.arange(1, nZ)
        g = g.at[:, :, k].set(h_full[:, :, k])
        g = g.at[:, :, L - k].set(h_full[:, :, k])

        # 3) Cache rFFT of g along Z
        self.gg_fft = rfft(g, axis=2)  # (nR, nR, L_fft)

    # ---------------------------------------------------------
    # Apply Myy to a vector
    # ---------------------------------------------------------

    def __call__(self, vec):
        """
        vec: shape (nR,nZ) or flattened
        Output: Myy @ vec (same shape)
        """

        nR, nZ = self.gg_fft.shape[1],self.gg_fft.shape[2]
        vec = vec.reshape(nR, nZ)

        # 1) Zero-pad vec along Z to length L
        L = 2 * nZ - 1
        pad_width = L - nZ   # equals nZ - 1
        vec_padded = jnp.pad(vec, ((0, 0), (0, pad_width)))   # (nR, L)

        # 2) rFFT of padded vec
        vec_fft = rfft(vec_padded, axis=1)                    # (nR, L_fft)

        # 3) Multiply in Fourier domain and sum over j
        def apply_row(i):
            # Broadcast gg_fft[i] (nR, L_fft) against vec_fft (nR, L_fft)
            conv_fft = jnp.sum(self.gg_fft[i] * vec_fft, axis=0)   # (L_fft,)
            # 4) irFFT back to length L and take first nZ samples (linear conv "valid" segment at the left)
            y_full = irfft(conv_fft, n=L, axis=0)             # (L,)
            return y_full[:nZ]                                 # (nZ,)

        return jax.vmap(apply_row)(jnp.arange(nR)).reshape(-1)             # (nR, nZ)

# import jax
# import jax.numpy as jnp
# import equinox as eqx
# from jax.numpy.fft import fft, ifft

# from .GSstaticsolver import Greens


# class Myy_handler(eqx.Module):
#     """
#     Fastest possible equivariant Myy operator for full eqR x eqZ grid.
#     Uses:
#        - Toeplitz structure (Z translation invariance)
#        - Symmetry G[i,j] == G[j,i]
#        - Pre-FFT along Z for batched convolution
#        - Fused batched R-R multiplication

#     Storage cost:  ~ (nR(nR+1)/2)*nZ
#     Matvec cost:   ~ O(nR^2 * nZ)   with FFT fusion
#     """

#     # Only store upper-triangular R-space kernels, FFT'd
#     GG_fft: jax.Array   # shape: (nR*(nR+1)//2, nZ)
#     nR: int
#     nZ: int
#     eqR: jax.Array
#     eqZ: jax.Array

#     def __init__(self,limiter_handler):

#         eqR = limiter_handler.eqR
#         eqZ = limiter_handler.eqZ
#         self.eqR = eqR
#         self.eqZ = eqZ
#         nR = eqR.shape[0]
#         nZ = eqZ.shape[1]
#         self.nR, self.nZ = nR, nZ

#         dz = eqZ[0,1] - eqZ[0,0]
#         Z_offsets = dz * jnp.arange(nZ)
#         Rvals = eqR[:,0]

#         # Build upper triangular of G(i,j,ΔZ)
#         def compute_upper():
#             def row(i):
#                 def col(j):
#                     mask = (j>=i)
#                     G = Greens(Rvals[i], Z_offsets, Rvals[j], 0.0)
#                     Gfull = 2*jnp.pi * G
#                     return jnp.where(mask, Gfull, jnp.zeros_like(Gfull))
#                 return jax.vmap(col)(jnp.arange(nR))
#             G_full = jax.vmap(row)(jnp.arange(nR))  # (nR,nR,nZ)
#             mask = jnp.triu(jnp.ones((nR,nR), dtype=bool))
#             return G_full[mask]                      # (nR(nR+1)/2, nZ)

#         GG = compute_upper()
#         self.GG_fft = fft(GG, axis=1)  # FFT only once at construction

#     @staticmethod
#     def _index(i, j, nR):
#         """
#         Map (i,j) with j>=i to linear index in upper triangular packing.
#         """
#         return (i*nR - i*(i-1)//2) + (j - i)

#     def __call__(self, vec):
#         """
#         vec: shape (nR, nZ) or flattened (nR*nZ,)
#         Returns Myy @ vec on grid.
#         """
#         nr,nz = self.eqR.shape
#         vec = vec.reshape(nr,nz)

#         # Pre-FFT vec along Z once
#         vec_fft = fft(vec, axis=1)  # (nR, nZ)

#         # For each i, accumulate contributions from j>=i and j<i
#         def apply_row(i):

#             def contrib(j):
#                 idx = self._index(min(i,j), max(i,j), nr)
#                 return self.GG_fft[idx] * vec_fft[j]

#             summed_fft = jax.vmap(contrib)(jnp.arange(nr)).sum(axis=0)
#             return jnp.real(ifft(summed_fft))

#         return jax.vmap(apply_row)(jnp.arange(nr)).reshape(-1)
    
# import jax
# import jax.numpy as jnp
# import equinox as eqx
# from jax.scipy.signal import fftconvolve

# from .GSstaticsolver import Greens


# class Myy_handler(eqx.Module):
#     """
#     Efficient mutual-inductance operator for the full eqR × eqZ grid.

#     Stores G(R_i, R_j, |ΔZ|) in a compressed 3D-tensor.
#     Applies Myy @ vec using FFT convolution along Z and
#     batched matmul over R.
#     """

#     gg: jax.Array    # shape (nR, nR, nZ)
#     eqR: jax.Array
#     eqZ: jax.Array
#     nR: int
#     nZ: int

#     def __init__(self, limiter_handler):
#         """
#         Parameters
#         ----------
#         eqR, eqZ : full equilibrium grid coordinates.
#         """
#         eqR = limiter_handler.eqR
#         eqZ = limiter_handler.eqZ

#         self.eqR = eqR
#         self.eqZ = eqZ

#         self.nR = eqR.shape[0]
#         self.nZ = eqZ.shape[1]

#         self.gg = self._build_grid_greens(eqR, eqZ)  # (nR, nR, nZ)

#     # ----------------------------------------------------------
#     # Precompute the Green's function tensor
#     # ----------------------------------------------------------

#     @staticmethod
#     def _build_grid_greens(R, Z):
#         """
#         Create a compressed Greens tensor:
#             G[i, j, k] = Green(R[i], 0, R[j], Z[k] - Z[0])

#         Because Z is uniformly spaced and G depends only on ΔZ.
#         """

#         nR = R.shape[0]
#         nZ = Z.shape[1]

#         dz = Z[0, 1] - Z[0, 0]
#         Z_offsets = dz * jnp.arange(nZ)           # (nZ,)
#         R1 = R[:, 0]                               # (nR,)
#         R2 = R1                                    # symmetric R grid

#         # Greens tensor: (nR, nR, nZ)
#         G = Greens(
#             R1[:, None, None],                     # (nR, 1, 1)
#             Z_offsets[None, None, :],              # (1, 1, nZ)
#             R2[None, :, None],                     # (1, nR, 1)
#             0.0
#         )

#         return 2 * jnp.pi * G                      # shape (nR, nR, nZ)

#     # ----------------------------------------------------------
#     # Apply Myy to a vector on the full grid
#     # ----------------------------------------------------------

#     def apply(self, vec):
#         """
#         Compute y = Myy @ vec using FFT convolution in Z.

#         vec: flattened vector of shape (nR*nZ,)
#              or array of shape (nR, nZ)

#         Returns
#         -------
#         result in shape (nR, nZ)
#         """

#         # if vec.ndim == 1:
#         #     vec = vec.reshape(self.nR, self.nZ)

#         # assert vec.shape == (self.nR, self.nZ)

#         nr,nz = self.eqR.shape
#         vec = vec.reshape(nr,nz)

#         # Y[i, :] = sum_j ( G[i,j,:] (*) vec[j,:] )    convolution in Z
#         def row_op(i):
#             # G[i, j, :] convolve vec[j, :] for all j
#             def col_convolve(j):
#                 return fftconvolve(vec[j], self.gg[i, j], mode="same")

#             convs = jax.vmap(col_convolve)(jnp.arange(nr))
#             return convs.sum(axis=0)

#         return jax.vmap(row_op)(jnp.arange(nr)).reshape(-1)

#     # ----------------------------------------------------------
#     # Convenience wrapper: Myy @ vec
#     # ----------------------------------------------------------

#     def __call__(self, vec):
#         return self.apply(vec)
    