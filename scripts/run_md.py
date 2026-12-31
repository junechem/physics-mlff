#!/usr/bin/env python3
"""Molecular dynamics of a neat liquid with the full model, in OpenMM: density and potential energy.

Langevin dynamics at 1/ps and a Monte Carlo barostat at 1 bar, fully flexible molecules without constraints,
1 fs steps. The start is a box of whole molecules as extended XYZ. --gas N simulates N molecules that do not
see each other instead; heat of vaporization = U(gas) - U(liquid) + RT, both per molecule. --nve runs without
thermostat and barostat, to see whether the total energy is conserved.

Writes md.log every 50 steps, a frame of trajectory.xyz every picosecond (--frame-ps) and a checkpoint every 15
minutes, from which an interrupted run continues.
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import openmm as mm
import torch
from ase import Atoms
from ase.io import read, write
from openmm import app, unit

from physmlff.longrange import load_long_range
from physmlff.periodic import PeriodicLongRange
from physmlff.shortrange import graph, load_base, load_fine_tuned
from physmlff.topology import find_bonds, molecule_index

EV = 96.48533212  # kJ/mol


class FullModel:
    """Energy and forces of all terms for a fixed set of molecules, in a periodic box or without one."""

    def __init__(self, short_range_file, base, start, periodic, cutoff=10.0, device="cuda", three_body=None):
        self.device, self.periodic = device, periodic
        if short_range_file == "released":  # the public model with its own charges and none of our terms
            self.network, saved = load_base(base, device, own_charges=True)[0], {"induction": None}
            saved["offsets"] = dict.fromkeys(range(119), 0.0)
        else:
            self.network, saved = load_fine_tuned(short_range_file, base, device)
        self.network.requires_grad_(False)
        self.atoms = Atoms(start.numbers, pbc=periodic)
        # Positions with whole molecules are needed to find the bonds.
        self.bonds = find_bonds(start.numbers, start.positions)
        self.molecule = molecule_index(len(start), self.bonds)
        self.offset = sum(saved["offsets"][int(z)] for z in start.numbers)
        self.explicit = None
        if periodic and saved["induction"]:
            terms = load_long_range(saved["induction"], saved["volumes"], device).float()
            index = [torch.as_tensor(a, device=device).long() for a in (start.numbers, self.molecule, self.bonds)]
            self.explicit = PeriodicLongRange(terms, *index, cutoff=cutoff, three_body=three_body)

    def __call__(self, positions, box=None):
        """Energy (eV, without the free atoms and QM-level constants) and forces (eV/A), positions in A."""
        self.atoms.positions = positions
        if self.periodic:
            self.atoms.cell = box
        system = graph(self.atoms, self.network)
        from mace.tools import torch_geometric

        batch = next(iter(torch_geometric.dataloader.DataLoader([system], batch_size=1))).to(self.device)
        out = self.network(batch.to_dict(), training=False, compute_force=True)
        energy, forces = out["energy"].double().item() - self.offset, out["forces"]
        if self.explicit is not None:
            x = torch.as_tensor(positions, dtype=torch.float32, device=self.device)
            e, f, _ = self.explicit.energy_and_forces(x, torch.as_tensor(box, device=self.device).float())
            energy, forces = energy + e.item(), forces + f
        return energy, forces.detach().double().cpu().numpy()


def whole_molecules(positions, box, n):
    """Molecules of ``n`` atoms each, moved into the box without cutting them."""
    y = positions.reshape(-1, n, 3)
    return (y - box * np.floor(y.mean(1, keepdims=True) / box)).reshape(-1, 3)


def isolated(start, n, count, distance=60.0):
    """``count`` molecules from the liquid, far apart."""
    x = start.positions.reshape(-1, n, 3)[:count]
    side = int(np.ceil(count ** (1 / 3)))
    grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing="ij"), -1).reshape(-1, 3)[:count] * distance
    return Atoms(start.numbers[: n * count], (x - x.mean(1, keepdims=True) + grid[:, None]).reshape(-1, 3))


def build(start, n, model, temperature, gas, seed, nve=False):
    """OpenMM simulation. Bonds of zero strength tell the barostat which atoms move together."""
    system, topology, tie = mm.System(), app.Topology(), mm.HarmonicBondForce()
    chain, atoms = topology.addChain(), []
    for k, atom in enumerate(start):
        if k % n == 0:
            residue = topology.addResidue("MOL", chain)
        atoms.append(topology.addAtom(atom.symbol, app.Element.getByAtomicNumber(atom.number), residue))
        system.addParticle(atoms[-1].element.mass)
    for i, j in model.bonds:
        topology.addBond(atoms[i], atoms[j])
        tie.addBond(int(i), int(j), 0.1, 0.0)

    def evaluate(state):
        x = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        box = None
        if not gas:
            box = np.diag(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
            x = whole_molecules(x, box, n)
        energy, forces = model(x, box)
        return energy * EV, forces * EV * 10

    force = mm.PythonForce(evaluate)
    force.setUsesPeriodicBoundaryConditions(not gas)
    system.addForce(force)
    system.addForce(tie)
    if not gas:
        vectors = np.diag(start.cell.lengths() / 10)
        system.setDefaultPeriodicBoxVectors(*vectors)
        topology.setPeriodicBoxVectors(vectors * unit.nanometer)
    if not gas and not nve:
        system.addForce(mm.MonteCarloBarostat(1 * unit.bar, temperature * unit.kelvin, 25))
    if system.getNumConstraints():
        raise RuntimeError("the system must not contain constraints")
    if nve:
        integrator = mm.VerletIntegrator(1.0 * unit.femtosecond)
    else:
        integrator = mm.LangevinMiddleIntegrator(temperature, 1 / unit.picosecond, 1.0 * unit.femtosecond)
        integrator.setRandomNumberSeed(seed)
    platform = mm.Platform.getPlatformByName("CUDA")
    simulation = app.Simulation(topology, system, integrator, platform, {"Precision": "mixed"})
    if len(simulation.context.getMolecules()) != len(start) // n:
        raise RuntimeError("OpenMM does not see the molecules")
    return simulation


def keep_frames(path, last_ps):
    """Remove the frames after the checkpoint a run continues from, because they are simulated again."""
    if path.exists():
        frames = [f for f in read(path, index=":") if f.info["time_ps"] <= last_ps + 1e-6]
        new = path.with_name("trajectory_new.xyz")
        write(new, frames, format="extxyz")
        new.replace(path)


def save_frame(path, simulation, start, gas):
    """Append positions (angstrom) and box. Molecules are not moved back into the box, so diffusion can be measured."""
    state = simulation.context.getState(getPositions=True)
    frame = Atoms(start.numbers, state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), pbc=not gas)
    if not gas:
        frame.cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
    frame.info["time_ps"] = simulation.currentStep / 1000
    write(path, frame, format="extxyz", append=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", help="short_range.pt, which names the files of the explicit terms, or released: the public model alone")
    parser.add_argument("start", help="box of whole molecules, extended XYZ")
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", required=True, help="public MACELES-OFF model file")
    parser.add_argument("--ps", type=float, default=10.0)
    parser.add_argument("--gas", type=int, default=0, help="number of isolated molecules")
    parser.add_argument("--nve", action="store_true", help="constant energy and volume")
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--frame-ps", type=float, default=1.0, help="time between saved frames")
    parser.add_argument(
        "--three-body",
        nargs=2,
        type=float,
        metavar=("CUTOFF", "BEYOND"),
        help="add the dispersion of three molecules: cutoff (A) and energy of the box beyond it times V^2 (eV A^6)",
    )
    args = parser.parse_args()
    frame_steps = round(args.frame_ps * 1000)
    if frame_steps < 50 or frame_steps % 50:
        parser.error("--frame-ps must be a multiple of 0.05")
    warnings.filterwarnings("ignore")
    torch.cuda.set_per_process_memory_fraction(0.25)  # the card is shared with other programs
    args.out.mkdir(parents=True, exist_ok=True)
    start = read(args.start)
    owner = molecule_index(len(start), find_bonds(start.numbers, start.positions))
    n = int(np.bincount(owner)[0])
    if not (owner == np.arange(len(start)) // n).all():
        raise ValueError("the start box must contain whole molecules of one kind, one after the other")
    if args.gas:
        start = isolated(start, n, args.gas)
    count = len(start) // n
    model = FullModel(args.model, args.base, start, periodic=not args.gas, three_body=args.three_body)
    simulation = build(start, n, model, args.temperature, bool(args.gas), args.seed, args.nve)
    state_file, log_file = args.out / "state.xml", args.out / "md.log"
    trajectory = args.out / "trajectory.xyz"
    if state_file.exists():
        simulation.loadState(str(state_file))
        keep_frames(trajectory, simulation.currentStep / 1000)
    else:
        simulation.context.setPositions(start.positions / 10)
        simulation.context.setVelocitiesToTemperature(args.temperature, args.seed)
        log_file.write_text("# ps  U (kJ/mol per molecule)  T (K)  density (g/mL)  total energy (kJ/mol per molecule)\n")
    if not trajectory.exists():
        save_frame(trajectory, simulation, start, bool(args.gas))
    mass = start.get_masses().sum() * 1.66053907e-3  # g/mL nm^3
    first, last = simulation.currentStep, round(args.ps * 1000)
    begin = saved = time.time()
    with log_file.open("a") as log:
        while simulation.currentStep < last:
            simulation.step(50)
            state = simulation.context.getState(getEnergy=True)
            potential = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / count
            kinetic = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            temperature = 2 * kinetic / (3 * len(start) * 8.31446262e-3)
            if not np.isfinite(potential) or temperature > 2 * args.temperature:
                raise RuntimeError(f"unstable at step {simulation.currentStep}: T = {temperature:.0f} K")
            volume = state.getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
            density = 0.0 if args.gas else mass / volume
            time_ps, total = simulation.currentStep / 1000, potential + kinetic / count
            log.write(f"{time_ps:.3f} {potential:.4f} {temperature:.1f} {density:.5f} {total:.5f}\n")
            log.flush()
            if simulation.currentStep % frame_steps == 0:
                save_frame(trajectory, simulation, start, bool(args.gas))
            if time.time() - saved > 900 or simulation.currentStep >= last:
                simulation.saveState(str(args.out / "state_new.xml"))
                (args.out / "state_new.xml").replace(state_file)
                saved = time.time()
    hours = (time.time() - begin) / 3600
    speed = (last - first) * 1e-6 / (hours / 24) if last > first else 0.0
    (args.out / "summary.json").write_text(json.dumps({"ps": args.ps, "ns_per_day": round(speed, 2)}))
    print(f"{count} molecules of {n} atoms, {(last - first) / 1000:.1f} ps, {speed:.2f} ns/day")


if __name__ == "__main__":
    main()
