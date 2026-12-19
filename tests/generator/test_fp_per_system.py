"""Per-system VASP fp settings: fp_incar per system, fp_kpoints grids,
fp_recenter, and the check `dpgen run` makes of them at its start.
"""

import os
import shutil
import tempfile
import unittest

import numpy as np
from dargs import Argument
from pymatgen.io.vasp import Kpoints

from dpgen.auto_test.lib.vasp import make_kspacing_kpoints
from dpgen.generator.arginfo import fp_style_vasp_args
from dpgen.generator.run import (
    _recenter_poscar,
    check_fp_per_system,
    make_fp_vasp,
    make_fp_vasp_incar,
    make_fp_vasp_kp,
    make_fp_vasp_recenter,
)

STAGE = os.path.join("iter.000000", "02.fp")

INCAR_PLAIN = "ENCUT = 600\nISMEAR = 0\nKSPACING = 0.5\nKGAMMA = .TRUE.\n"
INCAR_DIPOLE = INCAR_PLAIN + "LDIPOL = .TRUE.\nIDIPOL = 3\nDIPOL = 0.5 0.5 0.5\n"
INCAR_NO_KSPACING = "ENCUT = 600\nISMEAR = 0\n"
INCAR_MP = "ENCUT = 600\nKGAMMA = .FALSE.\n"


def poscar_text(cell, names, counts, coords, cartesian=True):
    lines = ["test frame", "1.0"]
    lines += ["  " + " ".join(f"{x:.8f}" for x in row) for row in cell]
    lines += ["  " + " ".join(names), "  " + " ".join(str(n) for n in counts)]
    lines += ["Cartesian" if cartesian else "Direct"]
    lines += ["  " + " ".join(f"{x:.8f}" for x in row) for row in coords]
    return "\n".join(lines) + "\n"


def read_poscar(path):
    """(cell, fractional coordinates) of a POSCAR written as above."""
    with open(path) as fp:
        lines = fp.read().split("\n")
    scale = float(lines[1])
    cell = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)]) * scale
    natoms = sum(int(t) for t in lines[6].split())
    cartesian = lines[7].strip()[0] in "cCkK"
    xyz = np.array(
        [[float(x) for x in lines[8 + i].split()[:3]] for i in range(natoms)]
    )
    frac = np.linalg.solve(cell.T, (xyz * scale).T).T if cartesian else xyz
    return cell, frac


def min_image_distances(cell, frac):
    out = []
    for i in range(len(frac)):
        for j in range(i + 1, len(frac)):
            d = frac[j] - frac[i]
            d -= np.round(d)
            out.append(np.linalg.norm(d @ cell))
    return np.array(out)


# a sheet with water, vacuum along c, straddling the cell boundary along c
SLAB_CELL = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]]
SLAB_XYZ = [[1.0, 1.0, 19.5], [3.0, 1.0, 0.5], [1.0, 3.0, 1.5], [2.0, 2.0, 3.0]]


class FpTasksCase(unittest.TestCase):
    """A run folder with fp tasks of three systems and two INCARs."""

    def setUp(self):
        self.old = os.getcwd()
        self.root = tempfile.mkdtemp()
        os.chdir(self.root)
        os.makedirs(STAGE)
        for name, text in (
            ("INCAR_plain", INCAR_PLAIN),
            ("INCAR_dipole", INCAR_DIPOLE),
            ("INCAR_nokspacing", INCAR_NO_KSPACING),
            ("INCAR_mp", INCAR_MP),
        ):
            with open(name, "w") as fp:
                fp.write(text)
        self.tasks = {}
        for sys_idx, frames in ((0, 2), (1, 1), (2, 1)):
            for ff in range(frames):
                task = os.path.join(STAGE, f"task.{sys_idx:03d}.{ff:06d}")
                os.makedirs(task)
                with open(os.path.join(task, "POSCAR"), "w") as fp:
                    fp.write(poscar_text(SLAB_CELL, ["C", "O"], [3, 1], SLAB_XYZ))
                self.tasks.setdefault(sys_idx, []).append(task)

    def tearDown(self):
        os.chdir(self.old)
        shutil.rmtree(self.root)

    def read(self, task, name):
        with open(os.path.join(task, name)) as fp:
            return fp.read()

    def kpoints(self, task):
        return Kpoints.from_file(os.path.join(task, "KPOINTS"))


class TestIncarPerSystem(FpTasksCase):
    def test_one_incar_for_every_system_as_before(self):
        make_fp_vasp_incar(0, {"fp_incar": os.path.abspath("INCAR_plain")})
        for tasks in self.tasks.values():
            for task in tasks:
                self.assertEqual(self.read(task, "INCAR"), INCAR_PLAIN)

    def test_a_list_gives_each_system_its_own_incar(self):
        jdata = {
            "fp_incar": [
                os.path.abspath("INCAR_plain"),
                os.path.abspath("INCAR_dipole"),
                os.path.abspath("INCAR_plain"),
            ]
        }
        make_fp_vasp_incar(0, jdata)
        for task in self.tasks[0] + self.tasks[2]:
            self.assertEqual(self.read(task, "INCAR"), INCAR_PLAIN)
        self.assertEqual(self.read(self.tasks[1][0], "INCAR"), INCAR_DIPOLE)

    def test_an_object_keyed_by_system_index_does_the_same(self):
        jdata = {
            "fp_incar": {
                "0": os.path.abspath("INCAR_dipole"),
                "1": os.path.abspath("INCAR_plain"),
                "2": os.path.abspath("INCAR_dipole"),
            }
        }
        make_fp_vasp_incar(0, jdata)
        for task in self.tasks[0] + self.tasks[2]:
            self.assertEqual(self.read(task, "INCAR"), INCAR_DIPOLE)
        self.assertEqual(self.read(self.tasks[1][0], "INCAR"), INCAR_PLAIN)

    def test_a_system_without_an_incar_stops_with_its_index(self):
        jdata = {"fp_incar": {"0": os.path.abspath("INCAR_plain")}}
        with self.assertRaisesRegex(RuntimeError, "no INCAR for system 1"):
            make_fp_vasp_incar(0, jdata)


class TestKpointsPerSystem(FpTasksCase):
    def incars(self, name="INCAR_plain"):
        make_fp_vasp_incar(0, {"fp_incar": os.path.abspath(name)})

    def test_without_fp_kpoints_the_spacing_rule_is_unchanged(self):
        self.incars()
        make_fp_vasp_kp(0, {})
        expected = Kpoints.from_str(
            make_kspacing_kpoints(os.path.join(self.tasks[0][0], "POSCAR"), 0.5, True)
        )
        for tasks in self.tasks.values():
            for task in tasks:
                self.assertEqual(self.kpoints(task).kpts, expected.kpts)

    def test_per_system_grids_and_null_for_the_spacing_rule(self):
        self.incars()
        make_fp_vasp_kp(0, {"fp_kpoints": [[8, 8, 1], [1, 8, 1], None]})
        for task in self.tasks[0]:
            kp = self.kpoints(task)
            self.assertEqual([list(k) for k in kp.kpts], [[8, 8, 1]])
            self.assertEqual(kp.style.name, "Gamma")
        self.assertEqual(
            [list(k) for k in self.kpoints(self.tasks[1][0]).kpts], [[1, 8, 1]]
        )
        spacing = Kpoints.from_str(
            make_kspacing_kpoints(os.path.join(self.tasks[2][0], "POSCAR"), 0.5, True)
        )
        self.assertEqual(self.kpoints(self.tasks[2][0]).kpts, spacing.kpts)

    def test_an_object_leaves_unnamed_systems_to_the_spacing_rule(self):
        self.incars()
        make_fp_vasp_kp(0, {"fp_kpoints": {"1": [2, 2, 2]}})
        self.assertEqual(
            [list(k) for k in self.kpoints(self.tasks[1][0]).kpts], [[2, 2, 2]]
        )
        spacing = Kpoints.from_str(
            make_kspacing_kpoints(os.path.join(self.tasks[0][0], "POSCAR"), 0.5, True)
        )
        self.assertEqual(self.kpoints(self.tasks[0][0]).kpts, spacing.kpts)

    def test_one_grid_for_every_system_needs_no_kspacing(self):
        self.incars("INCAR_nokspacing")
        make_fp_vasp_kp(0, {"fp_kpoints": [4, 7, 1]})
        for tasks in self.tasks.values():
            for task in tasks:
                kp = self.kpoints(task)
                self.assertEqual([list(k) for k in kp.kpts], [[4, 7, 1]])
                self.assertEqual(kp.style.name, "Gamma")

    def test_kgamma_false_gives_a_monkhorst_pack_grid(self):
        self.incars("INCAR_mp")
        make_fp_vasp_kp(0, {"fp_kpoints": [2, 2, 2]})
        self.assertEqual(self.kpoints(self.tasks[0][0]).style.name, "Monkhorst")


class TestRecenter(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def write(self, name, cell, coords, cartesian=True):
        path = os.path.join(self.root, name)
        with open(path, "w") as fp:
            fp.write(poscar_text(cell, ["C", "O"], [3, 1], coords, cartesian))
        return path

    def check_centred(self, path, before_cell, before_frac, axis=2):
        cell, frac = read_poscar(path)
        np.testing.assert_allclose(cell, before_cell)
        # the slab sits in the middle along the axis, its vacuum at the edges
        along = frac[:, axis]
        self.assertTrue(np.all((along > 0.3) & (along < 0.7)), along)
        self.assertAlmostEqual((along.min() + along.max()) / 2, 0.5, places=8)
        # the other fractional coordinates are untouched
        others = [i for i in range(3) if i != axis]
        np.testing.assert_allclose(frac[:, others], before_frac[:, others], atol=1e-8)
        # a rigid translation: every interatomic distance is kept
        np.testing.assert_allclose(
            min_image_distances(cell, frac),
            min_image_distances(before_cell, before_frac),
            atol=1e-7,
        )

    def test_a_slab_across_the_boundary_moves_to_the_middle(self):
        path = self.write("POSCAR", SLAB_CELL, SLAB_XYZ)
        cell, frac = read_poscar(path)
        _recenter_poscar(path, 2)
        self.check_centred(path, cell, frac)

    def test_direct_coordinates_too(self):
        cell = np.array(SLAB_CELL)
        frac0 = np.linalg.solve(cell.T, np.array(SLAB_XYZ).T).T
        path = self.write("POSCAR", SLAB_CELL, frac0, cartesian=False)
        _recenter_poscar(path, 2)
        self.check_centred(path, cell, frac0)
        with open(path) as fp:
            self.assertEqual(fp.read().split("\n")[7], "Direct")

    def test_a_hexagonal_cell_along_c(self):
        a = 2.467 * 2
        hexcell = [[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 18.0]]
        coords = [[0.5, 0.3, 17.6], [1.7, 1.1, 0.4], [0.2, 2.0, 1.1], [1.0, 1.0, 2.9]]
        path = self.write("POSCAR", hexcell, coords)
        cell, frac = read_poscar(path)
        _recenter_poscar(path, 2)
        self.check_centred(path, cell, frac)

    def test_along_a(self):
        cell_a = [[20.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
        coords = [[19.0, 1.0, 1.0], [0.5, 3.0, 1.0], [1.5, 1.0, 3.0], [2.5, 2.0, 2.0]]
        path = self.write("POSCAR", cell_a, coords)
        cell, frac = read_poscar(path)
        _recenter_poscar(path, 0)
        self.check_centred(path, cell, frac, axis=0)

    def test_a_centred_slab_stays_where_it_is(self):
        coords = [[1.0, 1.0, 9.0], [3.0, 1.0, 10.0], [1.0, 3.0, 11.0], [2.0, 2.0, 10.5]]
        path = self.write("POSCAR", SLAB_CELL, coords)
        cell, frac = read_poscar(path)
        _recenter_poscar(path, 2)
        np.testing.assert_allclose(read_poscar(path)[1], frac, atol=1e-8)

    def test_a_linked_poscar_becomes_a_file_and_its_target_is_kept(self):
        target = self.write("source.POSCAR", SLAB_CELL, SLAB_XYZ)
        with open(target) as fp:
            original = fp.read()
        link = os.path.join(self.root, "POSCAR")
        os.symlink("source.POSCAR", link)
        _recenter_poscar(link, 2)
        self.assertFalse(os.path.islink(link))
        with open(target) as fp:
            self.assertEqual(fp.read(), original)
        cell, frac = read_poscar(target)
        self.check_centred(link, cell, frac)


class TestRecenterTasks(FpTasksCase):
    def test_only_the_named_systems_are_recentred(self):
        before = {t: self.read(t, "POSCAR") for ts in self.tasks.values() for t in ts}
        make_fp_vasp_recenter(0, {"fp_recenter": {"1": "c"}})
        for task in self.tasks[0] + self.tasks[2]:
            self.assertEqual(self.read(task, "POSCAR"), before[task])
        self.assertNotEqual(
            self.read(self.tasks[1][0], "POSCAR"), before[self.tasks[1][0]]
        )
        along = read_poscar(os.path.join(self.tasks[1][0], "POSCAR"))[1][:, 2]
        self.assertAlmostEqual((along.min() + along.max()) / 2, 0.5, places=8)

    def test_without_fp_recenter_nothing_changes(self):
        before = {t: self.read(t, "POSCAR") for ts in self.tasks.values() for t in ts}
        make_fp_vasp_recenter(0, {})
        for task, text in before.items():
            self.assertEqual(self.read(task, "POSCAR"), text)


class TestMakeFpVasp(FpTasksCase):
    """The whole VASP fp set-up with every per-system setting at once."""

    def test_incar_kpoints_and_recentring_per_system(self):
        os.makedirs("pp")
        for el in ("C", "O"):
            with open(os.path.join("pp", f"POTCAR.{el}"), "w") as fp:
                fp.write(f"potcar {el}\n")
        jdata = {
            "type_map": ["C", "O"],
            "fp_pp_path": "pp",
            "fp_pp_files": ["POTCAR.C", "POTCAR.O"],
            "fp_incar": ["INCAR_plain", "INCAR_dipole", "INCAR_nokspacing"],
            "fp_kpoints": [None, [8, 8, 1], [1, 8, 1]],
            "fp_recenter": [None, "c", None],
        }
        make_fp_vasp(0, jdata)
        self.assertEqual(self.read(self.tasks[1][0], "INCAR"), INCAR_DIPOLE)
        self.assertEqual(self.read(self.tasks[2][0], "INCAR"), INCAR_NO_KSPACING)
        self.assertEqual(
            [list(k) for k in self.kpoints(self.tasks[1][0]).kpts], [[8, 8, 1]]
        )
        self.assertEqual(
            [list(k) for k in self.kpoints(self.tasks[2][0]).kpts], [[1, 8, 1]]
        )
        along = read_poscar(os.path.join(self.tasks[1][0], "POSCAR"))[1][:, 2]
        self.assertAlmostEqual((along.min() + along.max()) / 2, 0.5, places=8)
        self.assertEqual(self.read(self.tasks[0][0], "POTCAR"), "potcar C\npotcar O\n")


class TestCheckAtStart(FpTasksCase):
    def jdata(self, **kw):
        return {"fp_style": "vasp", "sys_configs": [["a"], ["b"], ["c"]], **kw}

    def test_valid_settings_pass(self):
        check_fp_per_system(self.jdata(fp_incar="INCAR_plain"))
        check_fp_per_system(
            self.jdata(
                fp_incar={
                    "0": "INCAR_plain",
                    "1": "INCAR_dipole",
                    "2": "INCAR_nokspacing",
                },
                fp_kpoints={"2": [1, 8, 1]},
                fp_recenter=[None, "c", None],
            )
        )
        check_fp_per_system(
            self.jdata(fp_incar="INCAR_nokspacing", fp_kpoints=[8, 8, 1])
        )
        # another fp style is not checked here
        check_fp_per_system({"fp_style": "cp2k", "fp_incar": ["x"]})

    def test_a_list_must_have_one_entry_per_system(self):
        with self.assertRaisesRegex(
            ValueError, "'fp_incar' has 2 entries for the 3 systems"
        ):
            check_fp_per_system(self.jdata(fp_incar=["INCAR_plain", "INCAR_plain"]))
        with self.assertRaisesRegex(ValueError, "'fp_kpoints' has 4 entries"):
            check_fp_per_system(
                self.jdata(fp_incar="INCAR_plain", fp_kpoints=[None, None, None, None])
            )

    def test_an_object_key_must_be_a_system_index(self):
        with self.assertRaisesRegex(ValueError, "'7' is not a system index"):
            check_fp_per_system(
                self.jdata(fp_incar="INCAR_plain", fp_kpoints={"7": [1, 1, 1]})
            )
        with self.assertRaisesRegex(ValueError, "'tube' is not a system index"):
            check_fp_per_system(
                self.jdata(fp_incar="INCAR_plain", fp_recenter={"tube": "c"})
            )

    def test_every_system_needs_an_existing_incar(self):
        with self.assertRaisesRegex(ValueError, "gives system 2 no INCAR"):
            check_fp_per_system(
                self.jdata(fp_incar={"0": "INCAR_plain", "1": "INCAR_plain"})
            )
        with self.assertRaisesRegex(
            ValueError, "INCAR of system 1, INCAR_gone, does not exist"
        ):
            check_fp_per_system(
                self.jdata(fp_incar=["INCAR_plain", "INCAR_gone", "INCAR_plain"])
            )

    def test_bad_grids_and_axes_name_their_system(self):
        with self.assertRaisesRegex(
            ValueError, r"'fp_kpoints': system 1 has \[8, 0, 1\]"
        ):
            check_fp_per_system(
                self.jdata(fp_incar="INCAR_plain", fp_kpoints=[None, [8, 0, 1], None])
            )
        with self.assertRaisesRegex(ValueError, "'fp_recenter': system 0 has 'z'"):
            check_fp_per_system(
                self.jdata(fp_incar="INCAR_plain", fp_recenter=["z", None, None])
            )

    def test_a_system_on_the_spacing_rule_needs_kspacing_and_kgamma(self):
        with self.assertRaisesRegex(
            ValueError, "system 0 has no grid.*sets no KSPACING"
        ):
            check_fp_per_system(
                self.jdata(fp_incar="INCAR_nokspacing", fp_kpoints={"1": [1, 1, 1]})
            )
        # fp_aniso_kspacing stands in for KSPACING, but KGAMMA is still needed
        with self.assertRaisesRegex(ValueError, "must set KGAMMA"):
            check_fp_per_system(
                self.jdata(
                    fp_incar="INCAR_nokspacing", fp_aniso_kspacing=[0.4, 0.4, 1.0]
                )
            )


class TestArginfo(unittest.TestCase):
    def setUp(self):
        self.arg = Argument("fp", dict, fp_style_vasp_args())
        self.base = {"fp_pp_path": ".", "fp_pp_files": ["POTCAR.C"]}

    def test_per_system_forms_are_accepted(self):
        for extra in (
            {"fp_incar": "INCAR"},
            {"fp_incar": ["INCAR_a", "INCAR_b"]},
            {"fp_incar": {"0": "INCAR_a"}, "fp_kpoints": [8, 8, 1]},
            {"fp_incar": "INCAR", "fp_kpoints": [[8, 8, 1], None], "fp_recenter": "c"},
            {
                "fp_incar": "INCAR",
                "fp_kpoints": {"1": [1, 8, 1]},
                "fp_recenter": [None, "c"],
            },
        ):
            self.arg.check_value({**self.base, **extra}, strict=True)

    def test_wrong_types_are_refused(self):
        with self.assertRaises(Exception):
            self.arg.check_value({**self.base, "fp_incar": 5}, strict=True)
        with self.assertRaises(Exception):
            self.arg.check_value(
                {**self.base, "fp_incar": "INCAR", "fp_kpoints": "881"}, strict=True
            )


if __name__ == "__main__":
    unittest.main()
