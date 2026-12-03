"""
Defines refined current-density profiles built on the native freegsnke.jtor classes.

Copyright 2025 UKAEA, UKRI-STFC, and The Authors, as per the COPYRIGHT and README files.

This file is part of FreeGSNKE.

FreeGSNKE is free software: you can redistribute it and/or modify
it under the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

FreeGSNKE is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public License
along with FreeGSNKE. If not, see <http://www.gnu.org/licenses/>.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from matplotlib.path import Path
from scipy.ndimage import maximum_filter
from skimage import measure

from . import jtor, jtor_refinement
from . import switch_profile as swp
from .copying import copy_into
from .gradshafranov import mu0


class Jtor_universal:
    """
    Wrapper class providing a unified interface for toroidal current density (Jtor)
    evaluation, with optional refinement.

    This class selects between two implementations of the toroidal current density
    model depending on whether refinement is enabled:

    - Unrefined Jtor: fast, standard evaluation
    - Refined Jtor: higher-resolution or corrected evaluation using additional
      numerical processing

    The interface ensures that downstream code can call `Jtor()` without needing
    to know which implementation is being used.
    """

    def __init__(self, refine_jtor: bool = False) -> None:
        """
        Sets default unrefined Jtor.

        Parameters
        ----------
        refine_jtor : bool, optional
            If True, `Jtor` dispatches to the refined implementation.
        """
        self._refine_jtor = refine_jtor

    def Jtor(self, *args: object, **kwargs: object) -> np.ndarray:
        """
        Evaluate toroidal current density (Jtor), dispatching to either the
        refined or unrefined implementation.

        This method acts as a unified interface:
        - If `_refine_jtor` is True, it calls `Jtor_refined`
        - Otherwise, it calls `Jtor_unrefined`

        Parameters
        ----------
        *args : object
            Positional arguments passed directly to the selected Jtor implementation.
        **kwargs : object
            Keyword arguments passed directly to the selected Jtor implementation.

        Returns
        -------
        np.ndarray
            Toroidal current density evaluated on the plasma grid.
        """
        if self._refine_jtor:
            return self.Jtor_refined(*args, **kwargs)
        else:
            return self.Jtor_unrefined(*args, **kwargs)

    def copy(self, obj: Jtor_universal | None = None) -> Jtor_universal:
        """
        Create a copy of the current Jtor_universal instance.

        This method performs a selective copy of internal attributes,
        combining shallow copies, deep copies, and shared references
        depending on the nature of each attribute.

        Parameters
        ----------
        obj : Jtor_universal, optional
            Existing instance to copy attributes into. If None, a new
            instance of the same class is created.

        Returns
        -------
        Jtor_universal
            A copied instance of the current object.

        Notes
        -----
        Copy semantics:
        - Immutable / scalar attributes are copied directly
        - Grid geometry and limiter masks are shared through limiter_handler
        - Selected complex objects are deep-copied (e.g. via copy.deepcopy)
        - Some large system objects are shared by reference (e.g. limiter_handler)

        Optional attributes:
        The method safely ignores missing attributes using strict=False
        for certain fields.

        Warning
        -------
        This is not a full deep copy. Some internal objects are shared
        between the original and the copy, particularly:
        - limiter_handler
        - any attributes not explicitly copied via `copy_into`
        """

        obj = type(self).__new__(type(self)) if obj is None else obj

        copy_into(self, obj, "_refine_jtor")
        copy_into(self, obj, "dR")
        copy_into(self, obj, "dZ")
        copy_into(self, obj, "dRdZ")
        copy_into(self, obj, "nx")
        copy_into(self, obj, "ny")

        copy_into(self, obj, "dR_dZ")
        copy_into(self, obj, "eqRidx")
        copy_into(self, obj, "eqZidx")
        copy_into(self, obj, "R0Z0")
        copy_into(self, obj, "mask_inside_limiter")
        copy_into(self, obj, "mask_outside_limiter")
        copy_into(self, obj, "limiter_mask_out")
        obj.inputs = self.inputs[::]  # shallow copy suffices

        # *Should* not be necessary to copy this
        obj.limiter_handler = self.limiter_handler

        # the following attributes won't always be present...
        if hasattr(self, "jtor_refiner"):
            obj.refinement_thresholds = self.refinement_thresholds[::]
            obj.jtor_refiner = self.jtor_refiner.copy()

        copy_into(self, obj, "psi_bndry", strict=False)
        copy_into(self, obj, "psi_axis", strict=False)
        copy_into(self, obj, "psi_axis", strict=False)
        copy_into(self, obj, "flag_limiter", strict=False)
        copy_into(self, obj, "has_relevant_xpoint", strict=False)
        copy_into(self, obj, "Ip_logic", strict=False)

        copy_into(self, obj, "psi_map", mutable=True, strict=False)
        copy_into(
            self,
            obj,
            "record_xpt",
            mutable=True,
            strict=False,
            allow_deepcopy=True,
        )
        copy_into(self, obj, "lcfs", mutable=True, strict=False)
        copy_into(self, obj, "jtor", mutable=True, strict=False)
        copy_into(self, obj, "diverted_core_mask", mutable=True, strict=False)
        copy_into(self, obj, "limiter_core_mask", mutable=True, strict=False)
        copy_into(self, obj, "unrefined_jtor", mutable=True, strict=False)
        copy_into(self, obj, "unrefined_djtordpsi", mutable=True, strict=False)
        copy_into(self, obj, "pure_jtor", mutable=True, strict=False)
        copy_into(self, obj, "pure_djtordpsi", mutable=True, strict=False)
        copy_into(self, obj, "dJtordpsi", mutable=True, strict=False)

        copy_into(self, obj, "xpt", mutable=True, strict=False, allow_deepcopy=True)
        copy_into(self, obj, "opt", mutable=True, strict=False, allow_deepcopy=True)

        return obj

    def set_masks(self, eq: object) -> None:
        """
        Initialise grid geometry and limiter-related masks from an equilibrium object.

        This method constructs and stores all spatial grid metadata, index mappings,
        and limiter masks required for subsequent calculations. It modifies the
        object in-place.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium defining the computational domain, including 1D and 2D
            coordinate grids and limiter geometry.

        Notes
        -----
        Fixed grid arrays are shared with ``eq.limiter_handler`` and treated as
        read-only by profile calculations.
        """
        self.dR = eq.R_1D[1] - eq.R_1D[0]
        self.dZ = eq.Z_1D[1] - eq.Z_1D[0]
        self.dRdZ = self.dR * self.dZ
        self.nx, self.ny = np.shape(eq.R)

        self.limiter_handler = eq.limiter_handler
        self.dR_dZ = self.limiter_handler.dR_dZ
        self.R0Z0 = self.limiter_handler.R0Z0
        self.eqRidx = self.limiter_handler.eqRidx
        self.eqZidx = self.limiter_handler.eqZidx
        self.mask_inside_limiter = self.limiter_handler.mask_inside_limiter
        self.mask_outside_limiter = self.limiter_handler.mask_outside_limiter
        self.limiter_mask_out = self.limiter_handler.limiter_mask_out

    def select_refinement(
        self, eq: object, refine_jtor: bool, nnx: int | None, nny: int | None
    ) -> None:
        """
        Initialise optional subgrid refinement for toroidal current density (jtor).

        This method enables and configures subgrid refinement of the plasma
        current density if requested, constructing the refinement handler and
        associated parameters.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining the computational domain and geometry.
        refine_jtor : bool
            If True, enable subgrid refinement of the toroidal current density.
            If False, refinement is disabled.
        nnx : int (even) or None
            Refinement factor in the R-direction (only used if `refine_jtor` is True).
        nny : int (even) or None
            Refinement factor in the Z-direction (only used if `refine_jtor` is True).
        """
        self._refine_jtor = refine_jtor
        if refine_jtor:
            self.jtor_refiner = jtor_refinement.Jtor_refiner(eq, nnx, nny)
            self.set_refinement_thresholds()

    def set_refinement_thresholds(
        self, thresholds: tuple[float, float] = (1.0, 1.0)
    ) -> None:
        """
        Set the criteria used to control jtor subgrid refinement.

        These thresholds determine where refinement is applied based on the
        current density and its gradient.

        Parameters
        ----------
        thresholds : tuple of float, optional
            (jtor_threshold, gradient_threshold), where each value controls
            the activation of refinement criteria.
        """
        self.refinement_thresholds = thresholds

    def diverted_critical(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        psi: np.ndarray,
        psi_bndry: float | None = None,
        mask_outside_limiter: np.ndarray | None = None,
        rel_tolerance_xpt: float = 1e-10,
        starting_dx: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Compute LCFS, O-point, X-point, and core mask using a contour-based fallback algorithm.

        This method replaces the standard LCFS/X-point detection routine when it fails,
        providing a more robust (but more expensive) contour-tracking approach.

        Parameters
        ----------
        R : np.ndarray
            Radial grid coordinates.
        Z : np.ndarray
            Vertical grid coordinates.
        psi : np.ndarray
            Poloidal flux on the computational grid.
        psi_bndry : float, optional
            Prescribed boundary flux value. If None, it is computed internally.
        mask_outside_limiter : np.ndarray, optional
            Boolean mask identifying points outside the limiter.
        rel_tolerance_xpt : float, optional
            Relative tolerance controlling convergence of X-point search.
        starting_dx : float, optional
            Initial step size in normalized flux space for contour search.

        Returns
        -------
        opt : np.ndarray, shape (1, 3)
            O-point coordinates and flux value [R, Z, psi].
        xpt : np.ndarray, shape (1, 3)
            X-point coordinates and flux value [R, Z, psi].
        diverted_core_mask : np.ndarray, shape (nx, ny)
            Boolean mask identifying plasma core region.
        psi_bndry : float
            Flux value at the last closed flux surface (LCFS).

        Raises
        ------
        ValueError
            If there is no local maximum of the flux inside the limiter region,
            or if no closed flux contour encloses it.
        """

        # prepare psi_map to use
        current_sign = np.sign(self.Ip)
        psi_map = current_sign * np.copy(psi)
        self.psi_map = psi_map
        min_psi = np.amin(psi_map)
        psi_map[:, 0] = psi_map[0, :] = psi_map[-1, :] = psi_map[:, -1] = min_psi
        del_psi = np.amax(psi_map) - min_psi
        psi_map /= del_psi

        # find all the local maxima
        maxima_psi_mask = (maximum_filter(psi_map, size=3)) == psi_map
        # select those inside the limiter region
        maxima_psi_mask_in = maxima_psi_mask * self.mask_inside_limiter
        if np.sum(maxima_psi_mask_in) < 1:
            raise ValueError(
                "No O-point in the limiter region. Guess psi_plasma is likely inappropriate."
            )

        # identify the location of the local maximum inside the limiter
        valid_max_psi = np.amax(psi_map[maxima_psi_mask_in])
        mask = psi_map * maxima_psi_mask_in == valid_max_psi
        idx_valid_max = np.array([self.eqRidx[mask][0], self.eqZidx[mask][0]])

        # select the local maxima outside the limiter region
        maxima_psi_mask_out = maxima_psi_mask * mask_outside_limiter
        # include the edges of the map to the excluded region
        maxima_psi_mask_out[1, :] = maxima_psi_mask_out[:, 1] = maxima_psi_mask_out[
            -1, :
        ] = maxima_psi_mask_out[:, -1] = True
        maxima_psi_mask_out = maxima_psi_mask_out.astype(bool)
        idx_excluded_max = np.array(
            [self.eqRidx[maxima_psi_mask_out], self.eqZidx[maxima_psi_mask_out]]
        ).T

        # start root finding for the xpoint flux value
        increment = -starting_dx
        desired_check_larger = True
        current_psi_level = valid_max_psi + increment
        self.record_xpt = [valid_max_psi, current_psi_level]

        while abs(increment) > rel_tolerance_xpt or desired_check_larger is False:
            # design regions
            all_regions = measure.find_contours(psi_map, current_psi_level)
            # sort them by distance to the valid maximum
            mean_dist = [
                np.linalg.norm(np.mean(region, axis=0) - idx_valid_max)
                for region in all_regions
            ]
            regions_order = np.argsort(mean_dist)
            # identify the region containing the valid local maximum
            region_found = False
            idx = -1
            while region_found is False:
                idx += 1
                if idx >= len(regions_order):
                    raise ValueError(
                        "No closed flux contour enclosing the O-point inside the limiter."
                    )
                path = Path(all_regions[regions_order[idx]])
                region_found = path.contains_point(idx_valid_max)
            # check if any excluded points have been included
            check_larger = np.any(path.contains_points(idx_excluded_max.astype(float)))
            if check_larger == desired_check_larger:
                # invert sign and decrease size
                desired_check_larger = np.logical_not(desired_check_larger)
                increment *= -0.5
            # else:
            # keep exploring in the same direction
            # so no action needed
            current_psi_level += increment
            self.record_xpt.append(current_psi_level)

        # build opt, xpt and diverted core mask accordingly
        self.lcfs = all_regions[regions_order[idx]][:-1]
        self.lcfs = self.lcfs * self.dR_dZ[np.newaxis] + self.R0Z0[np.newaxis]
        # build xpt
        psi_bndry = current_sign * current_psi_level * del_psi
        dist = np.linalg.norm(
            self.lcfs[:, np.newaxis] - self.lcfs[np.newaxis, :], axis=-1
        ) + 10 * np.eye(len(self.lcfs))
        mask = dist == np.amin(dist)
        xpt_coords = np.mean(self.lcfs[np.any(mask, axis=0)], axis=0)
        xpt = np.concatenate((xpt_coords, [psi_bndry]))[np.newaxis]
        # build opt
        opt = np.concatenate(
            (
                idx_valid_max * self.dR_dZ + self.R0Z0,
                [current_sign * valid_max_psi * del_psi],
            )
        )[np.newaxis]
        # build diverted_core_mask
        diverted_core_mask = path.contains_points(
            self.limiter_handler.idx_grid_points
        ).reshape((self.nx, self.ny))

        return opt, xpt, diverted_core_mask, psi_bndry

    def diverted_critical_complete(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        psi: np.ndarray,
        psi_bndry: float | None = None,
        mask_outside_limiter: np.ndarray | None = None,
        rel_tolerance_xpt: float = 1e-4,
        starting_dx: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Robust LCFS, O-point, X-point, and core mask detection with fallback logic.

        This method attempts to compute plasma boundary information using the
        primary routine `Jtor_part1`. If this fails (raises an exception), it
        falls back to a more robust but computationally expensive contour-based
        method implemented in `diverted_critical`.

        Parameters
        ----------
        R : np.ndarray
            Radial grid coordinates.
        Z : np.ndarray
            Vertical grid coordinates.
        psi : np.ndarray
            Poloidal flux on the computational grid.
        psi_bndry : float, optional
            Prescribed boundary flux value. If None, it is computed internally.
        mask_outside_limiter : np.ndarray, optional
            Boolean mask identifying points outside the limiter.
        rel_tolerance_xpt : float, optional
            Convergence tolerance for X-point search in fallback method.
        starting_dx : float, optional
            Initial step size for contour-based X-point search.

        Returns
        -------
        opt : np.ndarray, shape (1, 3)
            O-point coordinates and flux value [R, Z, psi].
        xpt : np.ndarray, shape (1, 3)
            X-point coordinates and flux value [R, Z, psi].
        diverted_core_mask : np.ndarray
            Boolean mask of plasma core region.
        psi_bndry : float
            Flux value at the last closed flux surface (LCFS).
        """

        try:
            opt, xpt, diverted_core_mask, psi_bndry = self.Jtor_part1(
                R, Z, psi, psi_bndry, mask_outside_limiter
            )
        except:
            opt, xpt, diverted_core_mask, psi_bndry = self.diverted_critical(
                R,
                Z,
                psi,
                psi_bndry,
                mask_outside_limiter,
                rel_tolerance_xpt,
                starting_dx,
            )

        return opt, xpt, diverted_core_mask, psi_bndry

    def Jtor_build(
        self,
        Jtor_part1: Callable[..., tuple],
        Jtor_part2: Callable[..., np.ndarray],
        core_mask_limiter: Callable[..., tuple],
        R: np.ndarray,
        Z: np.ndarray,
        psi: np.ndarray,
        psi_bndry: float | None,
        mask_outside_limiter: np.ndarray,
        limiter_mask_out: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        np.ndarray | None,
        np.ndarray,
        bool,
    ]:
        """
        Construct the toroidal current density (Jtor) using a modular profile pipeline.

        This function is the main assembly routine for the plasma current density.
        It combines:
        - geometric reconstruction of plasma boundaries (Jtor_part1),
        - limiter-aware core masking (core_mask_limiter),
        - and evaluation of the current profile itself (Jtor_part2).

        The implementation is designed to support multiple profile parametrisations
        in a unified framework.

        Parameters
        ----------
        Jtor_part1 : callable
            Function that computes geometric plasma descriptors:
            returns (opt, xpt, diverted_core_mask, psi_bndry).
        Jtor_part2 : callable
            Function that evaluates the toroidal current density jtor.
        core_mask_limiter : callable
            Function that refines the core mask using limiter geometry.
        R : np.ndarray
            Radial grid coordinates.
        Z : np.ndarray
            Vertical grid coordinates.
        psi : np.ndarray
            Poloidal flux on the grid.
        psi_bndry : float or None
            Flux value at the last closed flux surface (LCFS), passed to `Jtor_part1`.
        mask_outside_limiter : np.ndarray
            Boolean mask for points outside the limiter.
        limiter_mask_out : np.ndarray
            Limiter boundary mask (including edge-adjacent region).

        Returns
        -------
        jtor : np.ndarray
            Toroidal current density on the grid.
        opt : np.ndarray
            O-point coordinates and flux value.
        xpt : np.ndarray
            X-point coordinates and flux value.
        psi_bndry : float
            Updated LCFS flux value.
        diverted_core_mask : np.ndarray or None
            Core plasma mask from geometric reconstruction (None if no diverted
            core was found, i.e. a limiter plasma).
        limiter_core_mask : np.ndarray
            Core mask refined with limiter constraints.
        flag_limiter : bool
            True if the plasma is in a limiter (rather than diverted) configuration.
        """

        opt, xpt, diverted_core_mask, self.diverted_psi_bndry = Jtor_part1(
            R, Z, psi, psi_bndry, mask_outside_limiter
        )
        current_sign = np.sign(self.Ip)

        if diverted_core_mask is None:
            psi_on_limiter = self.limiter_handler.psi_on_limiter_boundary(psi)
            psi_bndry = psi_on_limiter[np.argmax(current_sign * psi_on_limiter)]
            limiter_core_mask = (
                current_sign * (psi - psi_bndry) > 0
            ) * self.mask_inside_limiter
            flag_limiter = True
            has_relevant_xpoint = False

        else:
            psi_bndry, limiter_core_mask, flag_limiter = core_mask_limiter(
                psi,
                self.diverted_psi_bndry,
                diverted_core_mask * self.mask_inside_limiter,
                limiter_mask_out,
                current_sign,
            )
            if np.sum(limiter_core_mask * self.mask_inside_limiter) == 0:
                limiter_core_mask = diverted_core_mask * self.mask_inside_limiter
                psi_bndry = 1.0 * self.diverted_psi_bndry
            has_relevant_xpoint = len(xpt) > 0

        self.inputs = [opt[0][2], psi_bndry, limiter_core_mask]
        self.has_relevant_xpoint = has_relevant_xpoint

        jtor = Jtor_part2(R, Z, psi, opt[0][2], psi_bndry, limiter_core_mask)
        return (
            jtor,
            opt,
            xpt,
            psi_bndry,
            diverted_core_mask,
            limiter_core_mask,
            flag_limiter,
        )

    def Jtor_unrefined(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        psi: np.ndarray,
        psi_bndry: float | None = None,
    ) -> np.ndarray:
        """
        Compute the toroidal current density without subgrid refinement.

        This method provides a direct replacement for the base profile current
        computation interface, using the internal Jtor pipeline but disabling
        any refined current reconstruction.

        Parameters
        ----------
        R : np.ndarray
            Radial grid coordinates.
        Z : np.ndarray
            Vertical grid coordinates.
        psi : np.ndarray
            Poloidal flux on the grid (Webers / 2π).
        psi_bndry : float, optional
            Flux value at the last closed flux surface (LCFS). If None,
            it is determined internally.

        Returns
        -------
        jtor : np.ndarray
            Toroidal current density on the computational grid.
        """
        (
            self.jtor,
            self.opt,
            self.xpt,
            self.psi_bndry,
            self.diverted_core_mask,
            self.limiter_core_mask,
            self.flag_limiter,
        ) = self.Jtor_build(
            self.diverted_critical_complete,
            self.Jtor_part2,
            self.limiter_handler.core_mask_limiter,
            R,
            Z,
            psi,
            psi_bndry,
            self.mask_outside_limiter,
            self.limiter_mask_out,
        )
        return self.jtor

    def Jtor_refined(
        self,
        R: np.ndarray,
        Z: np.ndarray,
        psi: np.ndarray,
        psi_bndry: float | None = None,
        thresholds: tuple[float, float] | None = None,
    ) -> np.ndarray:
        """
        Compute toroidal current density using subgrid refinement.

        This method evaluates the unrefined current density first and then applies
        a subgrid refinement procedure in regions where higher resolution is required.
        The refinement is controlled by a threshold-based criterion acting on the
        current density and its gradients.

        Parameters
        ----------
        R : np.ndarray
            Radial grid coordinates.
        Z : np.ndarray
            Vertical grid coordinates.
        psi : np.ndarray
            Poloidal flux on the grid (typically ψ / 2π).
        psi_bndry : float, optional
            Flux value at the last closed flux surface (LCFS). If None,
            it is determined internally.
        thresholds : tuple of float, optional
            (jtor_threshold, gradient_threshold) controlling where refinement is
            applied. If None, the default `self.refinement_thresholds` is used.

        Returns
        -------
        jtor : np.ndarray
            Refined toroidal current density on the computational grid.
        """

        unrefined_jtor = self.Jtor_unrefined(R, Z, psi, psi_bndry)
        self.unrefined_jtor = np.copy(unrefined_jtor)
        self.unrefined_djtordpsi = np.copy(self.dJtordpsi)
        self.pure_jtor = unrefined_jtor / self.L
        self.pure_djtordpsi = self.dJtordpsi / self.L
        core_mask = 1.0 * self.limiter_core_mask

        if thresholds is None:
            thresholds = self.refinement_thresholds

        bilinear_psi_interp, refined_R = self.jtor_refiner.build_bilinear_psi_interp(
            psi, core_mask, unrefined_jtor, thresholds
        )
        refined_jtor = self.Jtor_part2(
            R,
            Z,
            bilinear_psi_interp.reshape(-1, self.jtor_refiner.nny),
            self.psi_axis,
            self.psi_bndry,
            mask=None,
            torefine=True,
            refineR=refined_R.reshape(-1, self.jtor_refiner.nny),
        )
        refined_jtor = refined_jtor.reshape(
            -1, self.jtor_refiner.nnx, self.jtor_refiner.nny
        )
        refined_djtordpsi = self.dJtordpsi.reshape(
            -1, self.jtor_refiner.nnx, self.jtor_refiner.nny
        )

        # put to zero the current at refined points outside the LCFS (the profile
        # functions are evaluated at psi_n clipped to 1 there, which is non-zero
        # for profiles with current at the boundary)
        inside_lcfs = (bilinear_psi_interp - self.psi_axis) / (
            self.psi_bndry - self.psi_axis
        ) <= 1.0
        refined_jtor *= inside_lcfs
        refined_djtordpsi *= inside_lcfs

        self.dJtordpsi = self.jtor_refiner.build_from_refined_jtor(
            self.pure_djtordpsi, refined_djtordpsi
        )

        self.jtor = self.jtor_refiner.build_from_refined_jtor(
            self.pure_jtor, refined_jtor
        )
        if self.Ip_logic:
            self.L = self.Ip / (np.sum(self.jtor) * self.dRdZ)
            self.jtor *= self.L
            self.dJtordpsi *= self.L

        return self.jtor


class ConstrainBetapIp(jtor.ConstrainBetapIp, Jtor_universal):
    """
    Betap–Ip constrained toroidal current profile with FreeGSNKE extensions.

    """

    Jtor = Jtor_universal.Jtor

    def __init__(self, eq: object, *args: object, **kwargs: object) -> None:
        """
        Initialise the constrained profile.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining grid geometry and limiter structure.
        *args : object
            Positional arguments passed to the parent profile constructor.
        **kwargs : object
            Keyword arguments passed to the parent profile constructor.
        """
        jtor.ConstrainBetapIp.__init__(self, *args, **kwargs)
        Jtor_universal.__init__(self)

        # profiles need Ip normalization
        self.Ip_logic = True
        self.profile_parameter = self.betap

        self.set_masks(eq=eq)

    def copy(self) -> ConstrainBetapIp:
        """
        Create a deep-ish copy of the profile object.

        Returns
        -------
        ConstrainBetapIp
            A new instance with copied scalar parameters and shared/replicated
            internal state depending on attribute type.
        """
        obj = super().copy()

        copy_into(self, obj, "profile_parameter")
        copy_into(self, obj, "betap")
        copy_into(self, obj, "Ip")
        copy_into(self, obj, "_fvac")
        copy_into(self, obj, "alpha_m")
        copy_into(self, obj, "alpha_n")
        copy_into(self, obj, "Raxis")
        copy_into(self, obj, "fast")
        copy_into(self, obj, "L")
        copy_into(self, obj, "Beta0")

        return obj

    def Lao_parameters(
        self,
        n_alpha: int,
        n_beta: int,
        alpha_logic: bool = True,
        beta_logic: bool = True,
        Ip_logic: bool = True,
        nn: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fit Lao85 profile parameters to the current pprime and ffprime profiles.

        This method constructs a discrete sampling of the normalized flux coordinate
        and evaluates the current profile derivatives. It then fits a Lao85-type
        polynomial representation to obtain optimal alpha and beta parameters.

        Parameters
        ----------
        n_alpha : int
            Number of free parameters used in the pprime (alpha) expansion.
        n_beta : int
            Number of free parameters used in the ffprime (beta) expansion.
        alpha_logic : bool, optional
            If True, enforce boundary-consistent modification of the alpha basis.
        beta_logic : bool, optional
            If True, enforce boundary-consistent modification of the beta basis.
        Ip_logic : bool, optional
            If True, apply total current normalisation during fitting.
        nn : int, optional
            Number of sampling points in the normalized flux coordinate.

        Returns
        -------
        alpha : np.ndarray
            Fitted alpha coefficients for the pprime expansion.
        beta : np.ndarray
            Fitted beta coefficients for the ffprime expansion.
        """

        pn_ = np.linspace(0, 1, nn)
        pprime_ = self.pprime(pn_)
        ffprime_ = self.ffprime(pn_)

        alpha, beta = swp.Lao_parameters_finder(
            pn_,
            pprime_,
            ffprime_,
            n_alpha,
            n_beta,
            alpha_logic,
            beta_logic,
            Ip_logic,
        )

        return alpha, beta


class ConstrainPaxisIp(jtor.ConstrainPaxisIp, Jtor_universal):
    """
    Paxis–Ip constrained toroidal current profile with FreeGSNKE extensions.

    """

    Jtor = Jtor_universal.Jtor

    def __init__(self, eq: object, *args: object, **kwargs: object) -> None:
        """
        Initialise the constrained profile.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining grid geometry and limiter structure.
        *args : object
            Positional arguments passed to the parent profile constructor.
        **kwargs : object
            Keyword arguments passed to the parent profile constructor.
        """
        jtor.ConstrainPaxisIp.__init__(self, *args, **kwargs)
        Jtor_universal.__init__(self)

        # profiles need Ip normalization
        self.Ip_logic = True
        self.profile_parameter = self.paxis

        self.set_masks(eq=eq)

    def copy(self) -> ConstrainPaxisIp:
        """
        Create a copy of the current profile instance.

        Returns
        -------
        ConstrainPaxisIp
            A copied instance with duplicated scalar parameters and appropriately
            handled internal state (deep or shallow depending on attribute type).
        """

        obj = super().copy()

        copy_into(self, obj, "profile_parameter")
        copy_into(self, obj, "paxis")
        copy_into(self, obj, "Ip")
        copy_into(self, obj, "_fvac")
        copy_into(self, obj, "alpha_m")
        copy_into(self, obj, "alpha_n")
        copy_into(self, obj, "Raxis")
        copy_into(self, obj, "fast")
        copy_into(self, obj, "L")
        copy_into(self, obj, "Beta0")

        return obj

    def Lao_parameters(
        self,
        n_alpha: int,
        n_beta: int,
        alpha_logic: bool = True,
        beta_logic: bool = True,
        Ip_logic: bool = True,
        nn: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fit Lao85 profile coefficients from pprime and ffprime evaluations.

        This method samples the normalized flux coordinate and evaluates the
        pressure derivative (pprime) and flux function derivative (ffprime).
        It then computes best-fit Lao85 polynomial coefficients using a linear
        fitting procedure.

        Parameters
        ----------
        n_alpha : int
            Number of coefficients in the alpha (pprime) expansion.
        n_beta : int
            Number of coefficients in the beta (ffprime) expansion.
        alpha_logic : bool, optional
            If True, enforces boundary-consistent modification of the alpha basis.
        beta_logic : bool, optional
            If True, enforces boundary-consistent modification of the beta basis.
        Ip_logic : bool, optional
            If True, applies total current normalisation in the fitting procedure.
        nn : int, optional
            Number of points used to sample the normalized flux coordinate.

        Returns
        -------
        alpha : np.ndarray
            Fitted coefficients for the pprime expansion.
        beta : np.ndarray
            Fitted coefficients for the ffprime expansion.
        """

        pn_ = np.linspace(0, 1, nn)
        pprime_ = self.pprime(pn_)
        ffprime_ = self.ffprime(pn_)

        alpha, beta = swp.Lao_parameters_finder(
            pn_,
            pprime_,
            ffprime_,
            n_alpha,
            n_beta,
            alpha_logic,
            beta_logic,
            Ip_logic,
        )

        return alpha, beta


class Fiesta_Topeol(jtor.Fiesta_Topeol, Jtor_universal):
    """
    Fiesta Topeol constrained toroidal current profile with FreeGSNKE extensions.

    """

    Jtor = Jtor_universal.Jtor

    def __init__(self, eq: object, *args: object, **kwargs: object) -> None:
        """
        Initialise the Fiesta-Topeol constrained current profile.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining grid geometry and limiter structure.
        *args : object
            Positional arguments passed to the parent profile constructor.
        **kwargs : object
            Keyword arguments passed to the parent profile constructor.
        """
        jtor.Fiesta_Topeol.__init__(self, *args, **kwargs)
        Jtor_universal.__init__(self)

        # profiles need Ip normalization
        self.Ip_logic = True
        self.profile_parameter = self.Beta0

        self.set_masks(eq=eq)

    def copy(self) -> Fiesta_Topeol:
        """
        Create a copy of the Fiesta-Topeol profile instance.

        Returns
        -------
        Fiesta_Topeol
            A copied instance with duplicated scalar parameters and appropriately
            handled internal state (deep or shallow depending on attribute type).
        """
        obj = super().copy()

        copy_into(self, obj, "profile_parameter")
        copy_into(self, obj, "Ip")
        copy_into(self, obj, "_fvac")
        copy_into(self, obj, "alpha_m")
        copy_into(self, obj, "alpha_n")
        copy_into(self, obj, "Raxis")
        copy_into(self, obj, "fast")
        copy_into(self, obj, "L")
        copy_into(self, obj, "Beta0")

        return obj

    def Lao_parameters(
        self,
        n_alpha: int,
        n_beta: int,
        alpha_logic: bool = True,
        beta_logic: bool = True,
        Ip_logic: bool = True,
        nn: int = 100,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fit Lao85 profile coefficients from sampled pprime and ffprime data.

        This method evaluates the pressure derivative (pprime) and flux function
        derivative (ffprime) on a uniform grid in the normalized flux coordinate,
        then fits Lao85 polynomial coefficients using a linear least-squares
        procedure.

        Parameters
        ----------
        n_alpha : int
            Number of coefficients in the alpha (pprime) expansion.
        n_beta : int
            Number of coefficients in the beta (ffprime) expansion.
        alpha_logic : bool, optional
            If True, enforces boundary-consistent modification of the alpha basis.
        beta_logic : bool, optional
            If True, enforces boundary-consistent modification of the beta basis.
        Ip_logic : bool, optional
            If True, applies total current normalisation in the fitting procedure.
        nn : int, optional
            Number of sample points in the normalized flux coordinate.

        Returns
        -------
        alpha : np.ndarray
            Fitted coefficients for the pprime expansion.
        beta : np.ndarray
            Fitted coefficients for the ffprime expansion.
        """

        pn_ = np.linspace(0, 1, nn)
        pprime_ = self.pprime(pn_)
        ffprime_ = self.ffprime(pn_)

        alpha, beta = swp.Lao_parameters_finder(
            pn_,
            pprime_,
            ffprime_,
            n_alpha,
            n_beta,
            alpha_logic,
            beta_logic,
            Ip_logic,
        )

        return alpha, beta


class Lao85(jtor.Lao85, Jtor_universal):
    """
    Lao 1985 constrained toroidal current profile with FreeGSNKE extensions.

    """

    Jtor = Jtor_universal.Jtor

    def __init__(
        self,
        eq: object,
        *args: object,
        refine_jtor: bool = False,
        nnx: int | None = None,
        nny: int | None = None,
        **kwargs: object,
    ) -> None:
        """
        Initialise the Lao85 current profile.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining grid geometry and limiter structure.
        *args : object
            Positional arguments passed to the parent profile constructor.
        refine_jtor : bool, optional
            If True, enable subgrid refinement of the toroidal current density.
        nnx : int or None, optional
            Refinement factor in the R-direction (must be even if used).
        nny : int or None, optional
            Refinement factor in the Z-direction (must be even if used).
        **kwargs : object
            Keyword arguments passed to the parent profile constructor.
        """
        jtor.Lao85.__init__(self, *args, **kwargs)
        self.set_masks(eq=eq)
        self.select_refinement(eq, refine_jtor, nnx, nny)

    def copy(self) -> Lao85:
        """
        Create a copy of the Lao85 profile instance.

        Returns
        -------
        Lao85
            A copied instance with duplicated profile parameters and internal
            state (with controlled shallow/deep copying depending on attribute type).
        """
        obj = super().copy()

        copy_into(self, obj, "Ip")
        copy_into(self, obj, "_fvac")
        copy_into(self, obj, "alpha_logic")
        copy_into(self, obj, "beta_logic")
        copy_into(self, obj, "Raxis")
        copy_into(self, obj, "fast")
        copy_into(self, obj, "Ip_logic")
        copy_into(self, obj, "L")
        copy_into(self, obj, "alpha", mutable=True)
        copy_into(self, obj, "beta", mutable=True)
        copy_into(self, obj, "alpha_exp", mutable=True)
        copy_into(self, obj, "beta_exp", mutable=True)
        copy_into(self, obj, "dJtorpsin1", strict=False)
        copy_into(self, obj, "dJtordpsi", mutable=True, strict=False)
        copy_into(self, obj, "problem_psi", mutable=True, strict=False)

        return obj

    def Topeol_parameters(
        self, nn: int = 100, max_it: int = 100, tol: float = 1e-5
    ) -> np.ndarray:
        """
        Fit optimal Topeol profile parameters from target pprime and ffprime data.

        This method determines the best-fitting parameters
        (alpha_m, alpha_n, beta_0) for a Topeol current profile by minimising
        a mismatch between the model and the target profile derivatives
        evaluated on a sampled normalized flux grid.

        Parameters
        ----------
        nn : int, optional
            Number of sampling points in the normalized flux interval (0, 1).
        max_it : int, optional
            Maximum number of optimisation iterations.
        tol : float, optional
            Convergence tolerance on parameter updates.

        Returns
        -------
        pars : np.ndarray, shape (3,)
            Optimised parameters (alpha_m, alpha_n, beta_0).
        """

        x = np.linspace(1 / (100 * nn), 1 - 1 / (100 * nn), nn)
        tp = self.pprime(x)
        tf = self.ffprime(x) / mu0

        pars = swp.Topeol_opt(
            tp,
            tf,
            x,
            max_it,
            tol,
        )

        return pars


class TensionSpline(jtor.TensionSpline, Jtor_universal):
    """
    Tension spline constrained toroidal current profile with FreeGSNKE extensions.

    """

    Jtor = Jtor_universal.Jtor

    def __init__(self, eq: object, *args: object, **kwargs: object) -> None:
        """
        Initialise the tension spline current profile.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining grid geometry and limiter structure.
        *args : object
            Positional arguments passed to the parent profile constructor.
        **kwargs : object
            Keyword arguments passed to the parent profile constructor.
        """

        jtor.TensionSpline.__init__(self, *args, **kwargs)
        Jtor_universal.__init__(self)

        self.profile_parameter = [
            self.pp_knots,
            self.pp_values,
            self.pp_values_2,
            self.pp_sigma,
            self.ffp_knots,
            self.ffp_values,
            self.ffp_values_2,
            self.ffp_sigma,
        ]

        self.set_masks(eq=eq)

    def copy(self) -> TensionSpline:
        """
        Create a copy of the TensionSpline profile instance.

        Returns
        -------
        TensionSpline
            A copied instance with all spline parameters duplicated and internal
            state consistently updated.
        """
        obj = super().copy()

        copy_into(self, obj, "Ip")
        copy_into(self, obj, "_fvac")
        copy_into(self, obj, "Raxis")
        copy_into(self, obj, "Ip_logic")
        copy_into(self, obj, "fast")
        copy_into(self, obj, "L")
        copy_into(self, obj, "pp_knots", mutable=True)
        copy_into(self, obj, "pp_values", mutable=True)
        copy_into(self, obj, "pp_values_2", mutable=True)
        copy_into(self, obj, "pp_sigma")
        copy_into(self, obj, "ffp_knots", mutable=True)
        copy_into(self, obj, "ffp_values", mutable=True)
        copy_into(self, obj, "ffp_values_2", mutable=True)
        copy_into(self, obj, "ffp_sigma")

        obj.profile_parameter = [
            obj.pp_knots,
            obj.pp_values,
            obj.pp_values_2,
            obj.pp_sigma,
            obj.ffp_knots,
            obj.ffp_values,
            obj.ffp_values_2,
            obj.ffp_sigma,
        ]

        return obj

    def assign_profile_parameter(
        self,
        pp_knots: np.ndarray,
        pp_values: np.ndarray,
        pp_values_2: np.ndarray,
        pp_sigma: np.ndarray,
        ffp_knots: np.ndarray,
        ffp_values: np.ndarray,
        ffp_values_2: np.ndarray,
        ffp_sigma: np.ndarray,
    ) -> None:
        """
        Assign new spline parameters to the profile object.

        Parameters
        ----------
        pp_knots : np.ndarray
            Knot locations for pprime spline.
        pp_values : np.ndarray
            Spline values for pprime.
        pp_values_2 : np.ndarray
            Second derivative (or auxiliary) values for pprime spline.
        pp_sigma : np.ndarray
            Regularisation / smoothing parameters for pprime spline.
        ffp_knots : np.ndarray
            Knot locations for ffprime spline.
        ffp_values : np.ndarray
            Spline values for ffprime.
        ffp_values_2 : np.ndarray
            Second derivative (or auxiliary) values for ffprime spline.
        ffp_sigma : np.ndarray
            Regularisation / smoothing parameters for ffprime spline.
        """
        self.pp_knots = pp_knots
        self.pp_values = pp_values
        self.pp_values_2 = pp_values_2
        self.pp_sigma = pp_sigma
        self.ffp_knots = ffp_knots
        self.ffp_values = ffp_values
        self.ffp_values_2 = ffp_values_2
        self.ffp_sigma = ffp_sigma

        self.profile_parameter = [
            pp_knots,
            pp_values,
            pp_values_2,
            pp_sigma,
            ffp_knots,
            ffp_values,
            ffp_values_2,
            ffp_sigma,
        ]


class GeneralPprimeFFprime(jtor.GeneralPprimeFFprime, Jtor_universal):
    """
    General unconstrained toroidal current profile with FreeGSNKE extensions.

    """

    Jtor = Jtor_universal.Jtor

    def __init__(
        self,
        eq: object,
        *args: object,
        refine_jtor: bool = False,
        nnx: int | None = None,
        nny: int | None = None,
        **kwargs: object,
    ) -> None:
        """
        Initialise the general pprime/ffprime current profile.

        Parameters
        ----------
        eq : FreeGSNKE Equilibrium object
            Equilibrium object defining grid geometry and limiter structure.
        *args : object
            Positional arguments passed to the parent profile constructor.
        refine_jtor : bool, optional
            If True, enable subgrid refinement of the toroidal current density.
            This is recommended when p' or FF' is non-zero at the plasma boundary.
        nnx : int or None, optional
            Refinement factor in the R-direction (must be even if used).
        nny : int or None, optional
            Refinement factor in the Z-direction (must be even if used).
        **kwargs : object
            Keyword arguments passed to the parent profile constructor.
        """

        jtor.GeneralPprimeFFprime.__init__(self, *args, **kwargs)
        Jtor_universal.__init__(self)

        self.profile_parameter = []
        self.set_masks(eq=eq)
        self.select_refinement(eq, refine_jtor, nnx, nny)

    def copy(self) -> GeneralPprimeFFprime:
        """
        Create a copy of the GeneralPprimeFFprime profile instance.

        Returns
        -------
        GeneralPprimeFFprime
            A copied instance with all profile data and grid-dependent state
            duplicated and reinitialised appropriately.
        """
        obj = super().copy()

        copy_into(self, obj, "profile_parameter")
        copy_into(self, obj, "Ip")
        copy_into(self, obj, "_fvac")
        copy_into(self, obj, "Raxis")
        copy_into(self, obj, "Ip_logic")
        copy_into(self, obj, "L")
        copy_into(self, obj, "fast")
        copy_into(self, obj, "interpolator")
        copy_into(self, obj, "psi_n", mutable=True)
        copy_into(self, obj, "pprime_data", mutable=True)
        copy_into(self, obj, "ffprime_data", mutable=True)
        copy_into(self, obj, "p_data", mutable=True)
        copy_into(self, obj, "f_data", mutable=True)

        obj.initialize_profile()

        return obj

    def assign_profile_parameter(
        self,
    ) -> None:
        """
        Reset profile parameter container.

        This profile is fully non-parametric, so no scalar or vector parameter
        set is required; the parameter container is explicitly cleared.
        """

        self.profile_parameter = []
