"""The kernels' descriptions, the revision of their answers, and one
element operation."""

import array
import math

import pytest

from flynnel import kernels
from flynnel.kernels import AnswerKind, InputKind, MapOp


def test_every_kernel_this_build_carries_is_described_once():
    assert isinstance(kernels.DESCRIPTORS, tuple)
    names = [d.kernel for d in kernels.DESCRIPTORS]
    assert len(names) == len(set(names)) == 17


def test_a_descriptor_is_found_by_its_kernel_or_its_cmdlet():
    assert kernels.descriptor_for("map").cmdlet == "Invoke-FlynnelMap"
    assert kernels.descriptor_for("Update-FlynnelText").kernel == "UpdateText"
    assert kernels.descriptor_for("NoSuchKernel") is None


def test_the_map_descriptor_says_what_its_cmdlet_takes_and_answers():
    found = kernels.descriptor_for("Map")
    assert (found.kernel, found.cmdlet) == ("Map", "Invoke-FlynnelMap")
    assert found.input == InputKind.Doubles
    assert found.answer == AnswerKind.Doubles
    params = found.params
    assert [p.name for p in params] == [
        "InputObject",
        "Operation",
        "Min",
        "Max",
        "Factor",
        "Addend",
        "Plan",
    ]
    data, op = params[0], params[1]
    assert (data.ty.kind, data.ty.clr(), data.mandatory, data.position, data.from_pipeline) == (
        "Doubles",
        "double[]",
        True,
        0,
        True,
    )
    assert (op.ty.kind, op.ty.clr(), op.position, op.from_pipeline) == (
        "Choice",
        "Flynnel.MapOp",
        1,
        False,
    )
    assert "Square" in op.ty.names
    assert data.ty.names == []
    assert (params[-1].ty.kind, params[-1].mandatory, params[-1].position) == ("Plan", False, None)


def test_every_descriptor_numbers_its_positions_from_zero():
    for d in kernels.DESCRIPTORS:
        positions = [p.position for p in d.params if p.position is not None]
        assert positions == list(range(len(positions))), d.kernel


def test_the_revision_is_a_positive_number():
    assert isinstance(kernels.REVISION, int)
    assert kernels.REVISION > 0


def test_an_element_applies_its_operation_to_a_value_and_an_array():
    square = kernels.Element(MapOp.Square)
    assert square.apply(3.0) == 9.0
    assert list(square.apply_slice(array.array("d", [1.0, -2.0]))) == [1.0, 4.0]
    clamp = kernels.Element(MapOp.Clamp, min=0.0, max=1.0)
    assert clamp.apply(5.0) == 1.0
    assert math.isnan(kernels.Element(MapOp.Sqrt).apply(-1.0))


def test_an_element_refuses_operands_its_operation_cannot_take():
    with pytest.raises(ValueError, match="Clamp needs both Min and Max"):
        kernels.Element(MapOp.Clamp, min=0.0)
    with pytest.raises(ValueError, match="Min must not be above Max"):
        kernels.Element(MapOp.Clamp, min=2.0, max=1.0)
    with pytest.raises(ValueError, match="Scale needs Factor"):
        kernels.Element(MapOp.Scale)
