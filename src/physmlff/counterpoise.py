"""Basis set superposition error of one molecule in the basis of its whole cluster, wB97M-V, energy and forces.

This is the standard counterpoise correction: the molecule is converged in its own basis and in the basis of the
whole cluster (all other atoms are ghosts), and the difference is its superposition error. A general program treats
the second calculation like one of the whole cluster. Here the cost follows the molecule instead, because the ghosts
have no electrons:

- Only occupied orbitals enter; no matrix over all pairs of functions is built from integrals.
- Coulomb, exchange and the functional are evaluated on one grid, kept only where the molecule has density. The
  potentials of a density fitting set on that grid replace the three-centre integrals.
- Kinetic energy and overlap are exact. The nuclear attraction is split into erfc(MU r)/r (exact) and erf(MU r)/r
  (on the grid, so that it cancels against the repulsion at the edge of the grid).
- Both calculations use the same grid and fitting set, so their errors cancel, and the second one starts from the
  orbitals of the first. VV10 is evaluated once and then to first order in the change of the density.

Needs PySCF (integrals, functional) and g++ (counterpoise.cc is compiled at first use). Atomic units inside.
"""

import ctypes
import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import df, dft, gto
from pyscf.dft import numint
from scipy.special import erf

from physmlff.units import BOHR

FUNCTIONAL = "wb97m_v"
FITTING_SET = "def2-universal-jkfit"
MU = 1.0  # 1/bohr
INTEGRATOR = numint.NumInt()
OMEGA, LONG, SHORT = INTEGRATOR.rsh_and_hybrid_coeff(FUNCTIONAL)  # share of exact exchange at long and short range
VV10 = INTEGRATOR.nlc_coeff(FUNCTIONAL)[0][0]
SECOND = [[4, 5, 6], [5, 7, 8], [6, 8, 9]]  # where PySCF stores the second derivatives xx, xy, ...


def compile_library():
    """The compiled counterpoise.cc, from a cache folder."""
    source = Path(__file__).with_suffix(".cc")
    folder = Path(os.environ.get("PHYSMLFF_CACHE", Path.home() / ".cache" / "physmlff"))
    name = folder / f"counterpoise_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}_{os.uname().nodename}.so"
    if not name.exists():
        folder.mkdir(parents=True, exist_ok=True)
        part = name.with_suffix(f".{os.getpid()}")
        flags = ["-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC"]
        subprocess.run(["g++", *flags, "-o", str(part), str(source)], check=True)
        part.rename(name)  # several processes may compile at the same time
    return ctypes.CDLL(str(name))


LIBRARY = compile_library()


def call(name, *arguments):
    """Call a function of the library with arrays, integers and floats."""
    converted = []
    for a in arguments:
        if isinstance(a, np.ndarray):
            assert a.flags.c_contiguous
            converted.append(a.ctypes.data_as(ctypes.c_void_p))
        else:
            converted.append(ctypes.c_double(a) if isinstance(a, float) else ctypes.c_int(a))
    getattr(LIBRARY, name)(*converted)


def build(elements, positions, basis):
    atoms = list(zip(elements, np.asarray(positions).tolist(), strict=True))
    return gto.M(atom=atoms, basis=basis, unit="Bohr", spin=None, verbose=0)


def subset(mol, shells):
    """The same molecule with only some of its shells."""
    out = mol.copy(deep=False)
    out._bas = mol._bas[shells]
    out._built = True
    return out


def functions_of(mol, shells):
    """Indices of the functions of some shells."""
    start = mol.ao_loc_nr()
    return np.concatenate([np.arange(start[s], start[s + 1]) for s in shells] or [np.zeros(0, int)]).astype(int)


def extents(mol, cutoff):
    """Radius outside of which all functions of a shell are smaller than the cutoff."""
    r = np.linspace(0.05, 40, 800)
    out = np.zeros(mol.nbas)
    for shell in range(mol.nbas):
        gaussians = np.exp(-np.outer(mol.bas_exp(shell), r**2))
        value = abs(mol._libcint_ctr_coeff(shell).T @ gaussians).max(0) * r ** mol.bas_angular(shell)
        large = np.nonzero(value > cutoff)[0]
        out[shell] = r[large[-1]] + 0.05 if len(large) else 0
    return out


class FittingPotentials:
    """Potentials of the fitting functions on grid points, for 1/r and for the exchange operator."""

    def __init__(self, mol):
        self.mol = mol
        shells = range(mol.nbas)
        self.l = np.array([mol.bas_angular(s) for s in shells], np.int32)
        atom = np.array([mol.bas_atom(s) for s in shells])
        self.exponents = np.concatenate([mol.bas_exp(s) for s in shells])
        self.coefficients = np.concatenate([mol._libcint_ctr_coeff(s)[:, 0] for s in shells])
        self.start = np.r_[0, np.cumsum([mol.bas_nprim(s) for s in shells])].astype(np.int32)
        self.centers = np.array([mol.atom_coord(a) for a in atom])
        # Functions that differ only in the radial part share their solid harmonic.
        kinds = sorted(set(zip(atom.tolist(), self.l.tolist(), strict=True)))
        first = dict(zip(kinds, np.cumsum([0] + [2 * k[1] + 1 for k in kinds]).tolist(), strict=False))
        size = 2 * self.l + 1
        self.shell = np.repeat(np.arange(mol.nbas), size).astype(np.int32)
        self.angular = np.concatenate([first[a, m] + np.arange(2 * m + 1) for a, m in zip(atom, self.l, strict=True)])
        self.angular = self.angular.astype(np.int32)
        self.atom = np.repeat(atom, size)
        self.harmonic_centers = np.concatenate([[mol.atom_coord(a)] * (2 * m + 1) for a, m in kinds])
        self.harmonics = mol.copy(deep=False)  # one primitive with exponent zero per kind
        self.harmonics._env = np.r_[mol._env, 0.0, 1.0]
        self.harmonics._bas = np.array([[a, m, 1, 1, 0, len(mol._env), len(mol._env) + 1, 0] for a, m in kinds], np.int32)
        self.coulomb = self.integrals("int2c2e")
        self.exchange = SHORT * self.coulomb + (LONG - SHORT) * self.integrals("int2c2e", OMEGA)
        self.coulomb_factor = scipy.linalg.cho_factor(self.coulomb)
        self.exchange_factor = scipy.linalg.cho_factor(self.exchange)

    def integrals(self, name, omega=0.0):
        mol = self.mol.copy(deep=False)
        mol._env = self.mol._env.copy()
        with mol.with_range_coulomb(omega):
            return mol.intor(name)

    def radial(self, points, omega, derivative=0):
        out = np.empty((len(self.l), len(points)))
        shells = (self.l, self.start, self.exponents, self.coefficients, self.centers)
        call("radial", derivative, len(self.l), *shells, float(omega), len(points), points, out)
        return out

    def harmonic(self, points):
        return np.ascontiguousarray(self.harmonics.eval_gto("GTOval_sph", points).T)

    def on_grid(self, points, density):
        """Coulomb and exchange potentials (functions, points), and the Coulomb projections of a density."""
        n = len(self.shell)
        coulomb, exchange = (np.empty((n, len(points)), np.float32) for _ in range(2))
        projection = np.empty(n)
        parts = (self.harmonic(points), self.radial(points, 0.0), self.radial(points, OMEGA))
        mix = (float(SHORT), float(LONG - SHORT))
        out = (coulomb, exchange, projection)
        call("fitting_potentials", len(points), n, self.angular, self.shell, *parts, *mix, density, *out)
        return out

    def coulomb_potential(self, points, weights):
        """Coulomb potential of a fitted density."""
        out = np.zeros(len(points))
        parts = (self.harmonic(points), self.radial(points, 0.0))
        call("coulomb_potential", len(points), len(self.shell), self.angular, self.shell, *parts, weights, out)
        return out

    def gradient(self, points, weights, density, weights0, density0, pairs):
        """Derivative of the potentials with respect to the points, contracted as in counterpoise.cc; (3, functions)."""
        values = self.harmonics.eval_gto("GTOval_sph_deriv1", points)
        values = np.ascontiguousarray(values.transpose(0, 2, 1))
        r = np.ascontiguousarray((points[None] - self.harmonic_centers[:, None]).transpose(0, 2, 1))
        radial = [self.radial(points, w, d) for d in (0, 1) for w in (0.0, OMEGA)]
        out = np.empty((len(self.shell), 3))
        sizes = (len(points), len(self.shell), len(self.harmonic_centers))
        mix = (float(SHORT), float(LONG - SHORT))
        states = (weights, density, weights0, density0, pairs)
        call("fitting_gradient", *sizes, self.angular, self.shell, values, r, *radial, *mix, *states, out)
        return out.T


@dataclass
class Block:
    """Neighbouring grid points and the functions that reach them."""

    points: np.ndarray
    weights: np.ndarray
    shells: np.ndarray
    functions: np.ndarray
    mol: gto.Mole
    nuclear: np.ndarray  # long-range part of the nuclear attraction
    values: np.ndarray = None  # functions and first derivatives, single precision
    psi0: np.ndarray = None  # starting orbitals and first derivatives
    density0: np.ndarray = None
    repulsion0: np.ndarray = None  # Coulomb potential of the fitted starting density
    coulomb: np.ndarray = None
    exchange: np.ndarray = None


@dataclass
class State:
    """What one application of the Fock operator leaves behind for the forces."""

    psi: list  # orbitals and derivatives on every block
    density: list  # density, its gradient and the kinetic energy density
    applied: list  # factors of the functions and their derivatives in F|i>, times the weights
    density_fit: np.ndarray
    pair_fit: np.ndarray
    applied_vv10: list
    multipliers: np.ndarray = None


@dataclass
class Result:
    energy: float  # superposition error, hartree
    gradient: np.ndarray  # its gradient on all atoms in the order of the input, hartree/bohr
    energy_own_basis: float
    last_steps: tuple  # size of the last change of the orbitals in both calculations
    iterations: tuple
    history: list = field(default_factory=list)


class Counterpoise:
    """Superposition error of the atoms ``own`` in the basis of all atoms (positions in angstrom)."""

    def __init__(
        self,
        elements,
        positions,
        own,
        basis="def2-tzvp",
        grid=(50, 194),
        ghost_grid=(25, 110),
        vv10_grid=(25, 50),
        grid_distance=3.3,  # ghosts within this distance (angstrom) of the molecule get grid points
        fitting_distance=2.5,  # and within this distance fitting functions
        density_cutoff=1e-9,
        vv10_density_cutoff=1e-6,
        function_cutoff=1e-5,
        product_cutoff=1e-6,  # for a function times the largest orbital value
        block_size=700,
        log=lambda line: None,
    ):
        self.log = log
        own = np.asarray(own)
        rest = np.setdiff1d(np.arange(len(elements)), own)
        self.order = np.r_[own, rest]  # the molecule comes first
        elements = np.asarray(elements)[self.order]
        self.x = np.asarray(positions, dtype=float)[self.order] / BOHR
        self.n_own = len(own)
        self.charges = np.array([gto.charge(e) for e in elements[: self.n_own]])
        self.n_occupied = int(self.charges.sum()) // 2

        self.mol = build(elements, self.x, basis)
        self.shell_atom = np.array([self.mol.bas_atom(s) for s in range(self.mol.nbas)])
        self.function_shell = np.repeat(np.arange(self.mol.nbas), np.diff(self.mol.ao_loc_nr()))
        self.function_atom = self.shell_atom[self.function_shell]
        self.n_own_functions = int((self.function_atom < self.n_own).sum())
        self.own_basis_only = False
        cutoffs = function_cutoff * 10.0 ** np.arange(0, 3.1, 0.5)
        self.extents = [(c, extents(self.mol, c)) for c in cutoffs]
        self.product_cutoff = product_cutoff

        self.overlap = self.mol.intor("int1e_ovlp")
        self.kinetic = self.mol.intor("int1e_kin")
        self.one_electron = self.kinetic.copy()
        for atom, charge in enumerate(self.charges):
            f, v = self.near_nucleus(atom, "int1e_rinv", np.arange(self.mol.nbas))
            self.one_electron[np.ix_(f, f)] -= charge * v
        self.start = self.starting_orbitals(elements, basis)

        distance = np.linalg.norm(self.x[:, None] - self.x[None, : self.n_own], axis=-1).min(1) * BOHR
        self.fitting_atoms = np.nonzero(distance <= fitting_distance)[0]
        fitted = build(elements[self.fitting_atoms], self.x[self.fitting_atoms], basis)
        self.fitting = FittingPotentials(df.make_auxmol(fitted, FITTING_SET))
        near = np.nonzero(distance <= grid_distance)[0]
        labels = [f"{elements[i]}{1 if i < self.n_own else 2}" for i in near]  # labels choose the atomic grid
        centers = build(labels, self.x[near], "sto-3g")
        self.blocks = self.make_grid(centers, grid, ghost_grid, density_cutoff, block_size)
        self.vv10_blocks = self.make_grid(centers, vv10_grid, vv10_grid, vv10_density_cutoff, block_size)
        self.vv10_reference = None
        self.fit_starting_density()
        self.step_matrix = self.approximate_fock()
        self.reached = np.unique(np.concatenate([b.functions for b in self.blocks]))
        points = sum(len(b.weights) for b in self.blocks)
        self.log(
            f"{len(elements)} atoms, {self.mol.nao} functions, {self.n_occupied} orbitals, "
            f"{len(self.fitting.shell)} fitting functions, {points} points"
        )

    # Preparation

    def near_nucleus(self, atom, name, shells):
        """Integrals of erfc(MU r)/r at one nucleus for the shells that reach it (4.5 bohr is its range)."""
        distance = np.linalg.norm(self.x[self.shell_atom[shells]] - self.x[atom], axis=1)
        shells = shells[distance - 4.5 < self.extents[0][1][shells]]
        mol = subset(self.mol, shells)
        with mol.with_rinv_at_nucleus(atom):
            full = mol.intor(name)
            with mol.with_rinv_zeta(MU**2):
                return functions_of(self.mol, shells), full - mol.intor(name)

    def starting_orbitals(self, elements, basis):
        """Occupied orbitals of the molecule in its own basis from PySCF, without VV10 and on a coarse grid."""
        scf = dft.RKS(build(elements[: self.n_own], self.x[: self.n_own], basis), xc=FUNCTIONAL).density_fit()
        scf.nlc = False
        scf.grids.atom_grid = (35, 110)
        scf.conv_tol = 1e-6
        scf.kernel()
        out = np.zeros((self.mol.nao, self.n_occupied))
        out[: self.n_own_functions] = scf.mo_coeff[:, : self.n_occupied]
        return out

    def make_grid(self, centers, own_grid, ghost_grid, cutoff, block_size):
        """Blocks of the points where the molecule has density."""
        grids = dft.gen_grid.Grids(centers)
        labels = [centers.atom_symbol(i) for i in range(centers.natm)]
        grids.atom_grid = {s: own_grid if i < self.n_own else ghost_grid for i, s in enumerate(labels)}
        atomic = grids.gen_atomic_grids(centers)
        shape = (grids.radii_adjust, grids.atomic_radii, grids.becke_scheme)
        points, weights = dft.gen_grid.get_partition(centers, atomic, *shape)
        keep = abs(weights) > 1e-14
        points, weights = points[keep], weights[keep]
        own = subset(self.mol, np.nonzero(self.shell_atom < self.n_own)[0])
        orbitals = self.start[: self.n_own_functions]
        parts = [points[i : i + 20000] for i in range(0, len(points), 20000)]
        density = np.concatenate([2 * ((own.eval_gto("GTOval_sph", p) @ orbitals) ** 2).sum(1) for p in parts])
        keep = density > cutoff
        points, weights, density = points[keep], weights[keep], density[keep]

        def split(index):
            if len(index) <= block_size:
                return [index]
            width = np.ptp(points[index], axis=0)
            index = index[np.argsort(points[index, np.argmax(width)])]
            half = len(index) // 2
            return split(index[:half]) + split(index[half:])

        blocks = []
        for index in split(np.arange(len(points))):
            p = points[index]
            largest = self.product_cutoff / np.sqrt(density[index].max() / 2)
            reach = [r for c, r in self.extents if c <= max(1.001 * self.extents[0][0], largest)][-1]
            distance = np.linalg.norm(p[:, None] - self.x[None], axis=-1)
            shells = np.nonzero(distance.min(0)[self.shell_atom] < reach)[0]
            d = distance[:, : self.n_own]
            nuclear = -(self.charges * erf(MU * d) / d).sum(1)
            blocks.append(
                Block(p, weights[index], shells, functions_of(self.mol, shells), subset(self.mol, shells), nuclear)
            )
        return blocks

    def fit_starting_density(self):
        """Potentials of the fitting functions on the grid, and the fit of the starting density."""
        self.projection0 = np.zeros(len(self.fitting.shell))
        for b, density in zip(self.blocks, self.orbitals_on_grid(self.start, self.blocks)[1], strict=True):
            b.density0 = density[0]
            b.coulomb, b.exchange, part = self.fitting.on_grid(b.points, b.weights * density[0])
            self.projection0 += part
        self.fit0 = scipy.linalg.cho_solve(self.fitting.coulomb_factor, self.projection0)
        for b in self.blocks + self.vv10_blocks:
            b.repulsion0 = self.fitting.coulomb_potential(b.points, self.fit0)

    def approximate_fock(self):
        """Kinetic energy plus a local potential: chooses the steps, without influence on the converged result."""
        out = self.kinetic.copy()
        densities = self.orbitals_on_grid(self.start, self.vv10_blocks)[1]
        for b, density in zip(self.vv10_blocks, densities, strict=True):
            distance = np.linalg.norm(b.points[:, None] - self.x[None, : self.n_own], axis=-1)
            v = b.repulsion0 - (self.charges / distance).sum(1) - np.cbrt(3 / np.pi * density[0])
            values = b.values[0]
            weighted = values * (b.weights * v)[:, None].astype(np.float32)
            out[np.ix_(b.functions, b.functions)] += values.T @ weighted
        return 0.5 * (out + out.T)

    # Energy and Fock operator

    def width(self, block):
        """Number of functions of a block in use; those of the molecule come first."""
        return int((block.functions < self.n_own_functions).sum()) if self.own_basis_only else len(block.functions)

    def orbitals_on_grid(self, orbitals, blocks):
        """Orbitals with first derivatives, and density, its gradient and kinetic energy density, on every block."""
        psis, densities = [], []
        for b in blocks:
            if b.psi0 is None:
                values = b.mol.eval_gto("GTOval_sph_deriv1", b.points)
                b.values = values.astype(np.float32)
                b.psi0 = np.stack([v @ self.start[b.functions] for v in values])
            n = self.width(b)
            change = (orbitals - self.start)[b.functions[:n]].astype(np.float32)  # small: single precision is enough
            psi = b.psi0 + np.stack([v[:, :n] @ change for v in b.values])
            density = np.empty((5, len(b.weights)))
            density[0] = 2 * (psi[0] ** 2).sum(1)
            density[1:4] = 4 * (psi[1:] * psi[0]).sum(2)
            density[4] = (psi[1:] ** 2).sum((0, 2))
            psis.append(psi)
            densities.append(density)
        return psis, densities

    def pairs(self, block, psi):
        """Products of two orbitals times the weights, (pairs, points)."""
        n = self.n_occupied
        out = np.empty((n * (n + 1) // 2, len(block.weights)), np.float32)
        call("orbital_pairs", len(block.weights), n, block.weights, np.ascontiguousarray(psi), out)
        return out

    def pair_factor(self):
        """1 for the pairs i = j and 2 for i < j."""
        i, j = np.triu_indices(self.n_occupied)
        return np.where(i == j, 1.0, 2.0)

    def evaluate(self, orbitals):
        """Energy, and the state needed to apply the Fock operator and for the forces."""
        psis, densities = self.orbitals_on_grid(orbitals, self.blocks)
        projection = self.projection0.copy()
        factor = self.pair_factor()
        pairs = np.zeros((len(projection), len(factor)))
        for b, psi, density in zip(self.blocks, psis, densities, strict=True):
            projection += b.coulomb @ (b.weights * (density[0] - b.density0)).astype(np.float32)
            pairs += b.exchange @ self.pairs(b, psi[0]).T
        density_fit = scipy.linalg.cho_solve(self.fitting.coulomb_factor, projection)
        pair_fit = scipy.linalg.cho_solve(self.fitting.exchange_factor, pairs)
        energy = 2 * (orbitals * (self.one_electron @ orbitals)).sum()
        energy += 0.5 * projection @ density_fit - ((pairs * pair_fit).sum(0) * factor).sum()

        change, pair_fit4, applied = (density_fit - self.fit0).astype(np.float32), pair_fit.astype(np.float32), []
        for b, psi, density in zip(self.blocks, psis, densities, strict=True):
            exc, vxc = INTEGRATOR.eval_xc_eff(FUNCTIONAL, density, deriv=1, xctype="MGGA")[:2]
            energy += b.weights @ ((exc + b.nuclear) * density[0])
            local = b.nuclear + b.repulsion0 + change @ b.coulomb + vxc[0]
            u = np.empty_like(psi)
            u[0] = local[:, None] * psi[0] + np.einsum("xg,xgi->gi", vxc[1:4], psi[1:])
            exchange = np.ascontiguousarray(pair_fit4.T @ b.exchange)
            first, target = np.ascontiguousarray(psi[0]), np.ascontiguousarray(u[0])
            call("subtract_exchange", len(b.weights), self.n_occupied, exchange, first, target)
            u[0] = target
            u[1:] = vxc[1:4, :, None] * psi[0] + 0.5 * vxc[4][None, :, None] * psi[1:]
            applied.append(u * b.weights[None, :, None])
        vv10, applied_vv10 = self.vv10(orbitals)
        return energy + vv10, State(psis, densities, applied, density_fit, pair_fit, applied_vv10)

    def vv10(self, orbitals):
        """VV10 energy to first order in the change since the first call, and its factors in F|i>."""
        psis, densities = self.orbitals_on_grid(orbitals, self.vv10_blocks)
        density = np.concatenate(densities, axis=1)[:4]
        weights = np.concatenate([b.weights for b in self.vv10_blocks])
        if self.vv10_reference is None:
            points = np.concatenate([b.points for b in self.vv10_blocks])
            exc, v = numint._vv10nlc(density, points, density, weights, points, VV10)
            self.vv10_reference = weights @ (exc * density[0]), density, v
        energy, density0, v = self.vv10_reference
        d_sigma = 2 * (density0[1:] * (density[1:] - density0[1:])).sum(0)
        energy = energy + weights @ (v[0] * (density[0] - density0[0]) + v[1] * d_sigma)
        applied, start = [], 0
        for b, psi in zip(self.vv10_blocks, psis, strict=True):
            part = slice(start, start + len(b.weights))
            start = part.stop
            slope = 2 * v[1][part] * density0[1:, part]
            u = np.empty_like(psi)
            u[0] = v[0][part][:, None] * psi[0] + np.einsum("xg,xgi->gi", slope, psi[1:])
            u[1:] = slope[:, :, None] * psi[0]
            applied.append(u * b.weights[None, :, None])
        return energy, applied

    def apply_fock(self, orbitals):
        """Energy, F|i> in all functions, and the state."""
        energy, state = self.evaluate(orbitals)
        out = self.one_electron @ orbitals
        for blocks, applied in ((self.blocks, state.applied), (self.vv10_blocks, state.applied_vv10)):
            for b, u in zip(blocks, applied, strict=True):
                n, u = self.width(b), u.astype(np.float32)
                out[b.functions[:n]] += sum(v[:, :n].T @ part for v, part in zip(b.values, u, strict=True))
        return energy, out, state

    def converge(self, orbitals, functions, tolerance, max_iterations, label):
        """Occupied orbitals of lowest energy in some of the functions, by preconditioned steps with DIIS."""
        overlap = self.overlap[np.ix_(functions, functions)]
        c, factors = orbitals[functions], None
        trials, steps, history = [], [], []
        for iteration in range(1, max_iterations + 1):
            full = np.zeros_like(orbitals)
            full[functions] = c
            energy, fock, state = self.apply_fock(full)
            sc = overlap @ c
            levels = c.T @ fock[functions]
            levels = 0.5 * (levels + levels.T)
            residual = fock[functions] - sc @ levels
            if factors is None:
                factors = self.step_factors(functions, overlap, sc, np.diag(levels))
            step = np.empty_like(c)
            for group, factor in factors:
                step[:, group] = -scipy.linalg.cho_solve(factor, residual[:, group], check_finite=False)
            step -= c @ (sc.T @ step)
            size = float(np.sqrt((step * (overlap @ step)).sum()))
            history.append((label, iteration, energy, size))
            self.log(f"  {label} {iteration:2d}  energy {energy:.9f}  step {size:.2e}")
            if size < tolerance:
                break
            trials, steps = [*trials, c + step][-8:], [*steps, step][-8:]
            c = extrapolate(trials, steps, overlap)
            values, vectors = np.linalg.eigh(c.T @ (overlap @ c))
            c = c @ (vectors / np.sqrt(values)) @ vectors.T
        state.multipliers = levels
        return full, energy, state, history

    def step_factors(self, functions, overlap, sc, levels, width=0.4):
        """Factorized matrices for the steps, one for every group of orbitals with similar energies."""
        groups = []
        for i in np.argsort(levels):
            if groups and levels[i] - levels[groups[-1][0]] < width:
                groups[-1].append(i)
            else:
                groups.append([i])
        base = self.step_matrix[np.ix_(functions, functions)] + 60 * sc @ sc.T  # keeps steps out of the occupied space
        return [
            (g, scipy.linalg.cho_factor(base - levels[g].mean() * overlap, check_finite=False)) for g in groups
        ]

    # Forces

    def gradient(self, orbitals, state, subtract=None, fitting=True, small=0.0):
        """Derivative of the energy with respect to nuclei, centres of functions and fitting functions.

        The terms of the fitting functions are nearly the same in both calculations. They are computed once for the
        difference: ``subtract`` is the state to subtract, and ``fitting=False`` leaves them out. Functions with
        coefficients below ``small`` are neglected on the grid. The grid stays fixed when atoms move.
        """
        out = np.zeros((len(self.x), 3))
        largest = np.maximum.reduceat(abs(orbitals).max(1), self.mol.ao_loc_nr()[:-1])
        self.add_analytic_terms(out, orbitals, state.multipliers, np.nonzero(largest > 0)[0])
        for blocks, applied in ((self.blocks, state.applied), (self.vv10_blocks, state.applied_vv10)):
            for b, u in zip(blocks, applied, strict=True):
                shells = b.shells[largest[b.shells] > small]
                if not len(shells):
                    continue
                values = subset(self.mol, shells).eval_gto("GTOval_sph_deriv2", b.points)
                f = functions_of(self.mol, shells)
                contracted = [part @ orbitals[f].T for part in u]
                for k in range(3):
                    term = (values[k + 1] * contracted[0]).sum(0)
                    term += sum((values[SECOND[k][m]] * contracted[m + 1]).sum(0) for m in range(3))
                    np.add.at(out[:, k], self.function_atom[f], -4 * term)
        for b, density in zip(self.blocks, state.density, strict=True):
            d = b.points[:, None] - self.x[None, : self.n_own]
            r = np.linalg.norm(d, axis=-1)
            slope = 2 * MU / np.sqrt(np.pi) * np.exp(-((MU * r) ** 2)) / r - erf(MU * r) / r**2
            force = np.einsum("g,ga,gax->ax", b.weights * density[0], slope / r, d)
            out[: self.n_own] += self.charges[:, None] * force
        if fitting:
            self.add_fitting_terms(out, state, subtract)
        return out

    def add_analytic_terms(self, out, orbitals, multipliers, shells):
        """Kinetic energy, overlap and the short-range nuclear attraction."""
        mol, f = subset(self.mol, shells), functions_of(self.mol, shells)
        c = orbitals[f]
        weighted = c @ multipliers
        kinetic, overlap = mol.intor("int1e_ipkin"), mol.intor("int1e_ipovlp")
        for k in range(3):
            term = -4 * (c * (kinetic[k] @ c)).sum(1) + 4 * (c * (overlap[k] @ weighted)).sum(1)
            np.add.at(out[:, k], self.function_atom[f], term)
        for atom, charge in enumerate(self.charges):
            f, v = self.near_nucleus(atom, "int1e_iprinv", shells)
            for k in range(3):
                term = 4 * charge * (orbitals[f] * (v[k] @ orbitals[f])).sum(1)
                np.add.at(out[:, k], self.function_atom[f], term)
                out[atom, k] -= term.sum()

    def add_fitting_terms(self, out, state, subtract):
        """Motion of the fitting functions, for the state minus the state ``subtract``."""
        states = [(state, 1.0)] + ([(subtract, -1.0)] if subtract else [])
        factor, atoms = self.pair_factor(), self.fitting_atoms[self.fitting.atom]
        for i, b in enumerate(self.blocks):
            pairs = sum(
                (-2 * sign * s.pair_fit * factor).astype(np.float32) @ self.pairs(b, s.psi[i][0]) for s, sign in states
            )
            now = state.density_fit, b.weights * state.density[i][0]
            before = (np.zeros_like(now[0]), np.zeros_like(now[1]))
            if subtract:
                before = subtract.density_fit, b.weights * subtract.density[i][0]
            term = self.fitting.gradient(b.points, *now, *before, np.ascontiguousarray(pairs))
            for k in range(3):
                np.add.at(out[:, k], atoms, -term[k])
        coulomb = self.fitting.integrals("int2c2e_ip1")
        exchange = SHORT * coulomb + (LONG - SHORT) * self.fitting.integrals("int2c2e_ip1", OMEGA)
        for s, sign in states:
            for k in range(3):
                term = s.density_fit * (coulomb[k] @ s.density_fit)
                term -= 2 * (s.pair_fit * factor * (exchange[k] @ s.pair_fit)).sum(1)
                np.add.at(out[:, k], atoms, sign * term)

    def run(self, tolerance=1e-4, max_iterations=25, small=1e-4):
        """Converge both calculations and return the difference of energies and gradients."""
        own = np.arange(self.n_own_functions)
        self.own_basis_only = True
        first, e1, state1, h1 = self.converge(self.start, own, tolerance, max_iterations, "own basis")
        g1 = self.gradient(first, state1, fitting=False)
        state1.psi = [psi[:1].copy() for psi in state1.psi]  # the rest is no longer needed
        state1.applied = state1.applied_vv10 = None
        self.own_basis_only = False
        every = np.union1d(own, self.reached)
        second, e2, state2, h2 = self.converge(first, every, tolerance, max_iterations, "all functions")
        g2 = self.gradient(second, state2, subtract=state1, small=small)
        gradient = np.empty_like(g1)
        gradient[self.order] = g2 - g1
        return Result(e2 - e1, gradient, e1, (h1[-1][3], h2[-1][3]), (len(h1), len(h2)), h1 + h2)


def extrapolate(trials, steps, overlap):
    """DIIS: the combination of trial orbitals whose steps cancel best."""
    n = len(trials)
    matrix = np.ones((n + 1, n + 1))
    matrix[n, n] = 0
    weighted = [overlap @ s for s in steps]
    products = np.array([[(a * b).sum() for b in weighted] for a in steps])
    matrix[:n, :n] = products / products.diagonal().max()
    weights = np.linalg.lstsq(matrix, np.eye(n + 1)[n], rcond=1e-14)[0][:n]
    return sum(w * t for w, t in zip(weights, trials, strict=True))
