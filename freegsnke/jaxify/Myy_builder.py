"""
Defines the plasma_current Object, which handles the lumped parameter model 
used as an effective circuit equation for the plasma.

Copyright 2025 UKAEA, UKRI-STFC, and The Authors, as per the COPYRIGHT and README files.

This file is part of FreeGSNKE.

FreeGSNKE is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Lesser General Public License for more details.

FreeGSNKE is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
  
You should have received a copy of the GNU Lesser General Public License
along with FreeGSNKE.  If not, see <http://www.gnu.org/licenses/>. 
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.numpy.fft import irfft, rfft

from .greens import Greens


class Myy_handler(eqx.Module):
    """
    Fast and correct Toeplitz-FFT Myy operator for JAX on CPU/GPU.

    Caches:
      - FFT(gg) at construction time (expensive)
    """

    gg_fft: jax.Array  # (nR, nR, nZ) cached Fourier-domain kernels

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

            return jax.vmap(build_col)(jnp.arange(nR))  # (nR, nZ)

        h_full = jax.vmap(build_row)(jnp.arange(nR))  # (nR, nR, nZ)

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

        nR, nZ = self.gg_fft.shape[1], self.gg_fft.shape[2]
        vec = vec.reshape(nR, nZ)

        # 1) Zero-pad vec along Z to length L
        L = 2 * nZ - 1
        pad_width = L - nZ  # equals nZ - 1
        vec_padded = jnp.pad(vec, ((0, 0), (0, pad_width)))  # (nR, L)

        # 2) rFFT of padded vec
        vec_fft = rfft(vec_padded, axis=1)  # (nR, L_fft)

        # 3) Multiply in Fourier domain and sum over j
        def apply_row(i):
            # Broadcast gg_fft[i] (nR, L_fft) against vec_fft (nR, L_fft)
            conv_fft = jnp.sum(self.gg_fft[i] * vec_fft, axis=0)  # (L_fft,)
            # 4) irFFT back to length L and take first nZ samples (linear conv "valid" segment at the left)
            y_full = irfft(conv_fft, n=L, axis=0)  # (L,)
            return y_full[:nZ]  # (nZ,)

        return jax.vmap(apply_row)(jnp.arange(nR)).reshape(-1)  # (nR, nZ)
