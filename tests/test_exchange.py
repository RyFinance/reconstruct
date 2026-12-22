import numpy as np
import pytest

from reconstruct import draw, studies
from reconstruct.model import demo
from reconstruct.parts import DEFAULTS, Study, assembly


@pytest.mark.parametrize("kind", ["Chair", "Bottle", "House"])
def test_step_solids(kind, tmp_path):
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopExp import TopExp_Explorer

    s = Study(kind, kind, DEFAULTS[kind].copy())
    path = tmp_path / "study.step"
    studies.export(s, None, path)
    reader = STEPControl_Reader()
    assert reader.ReadFile(str(path)) == IFSelect_RetDone
    reader.TransferRoots()
    ex = TopExp_Explorer(reader.OneShape(), TopAbs_SOLID)
    volumes = []
    while ex.More():
        shape = ex.Current()
        assert BRepCheck_Analyzer(shape).IsValid()
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        volumes.append(props.Mass())
        ex.Next()
    assert len(volumes) == len(assembly(s))
    assert np.allclose(
        sorted(volumes), sorted(a.mesh.volume for a in assembly(s)), rtol=0.005
    )


def test_ifc_hierarchy(tmp_path):
    import ifcopenshell
    import ifcopenshell.geom

    b = demo()
    b.floors = 2
    path = tmp_path / "tower.ifc"
    draw.export(b, path)
    doc = ifcopenshell.open(str(path))
    assert len(doc.by_type("IfcBuildingStorey")) == 2
    assert len(doc.by_type("IfcWindow")) == 13
    (door,) = doc.by_type("IfcDoor")
    assert door.ContainedInStructure[0].RelatingStructure.Name == "L01"
    shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), door)
    bounds = np.ptp(np.asarray(shape.geometry.verts).reshape(-1, 3), axis=0)
    assert np.allclose(bounds[[0, 2]], [1.15, 2.35])
