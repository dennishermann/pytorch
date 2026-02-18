# Owner(s): ["module: onnx"]

import unittest
from unittest import mock

import torch
from torch.onnx._internal.fx.passes import type_promotion
from torch.testing._internal import common_utils

try:
    import onnx
except ImportError:
    onnx = None


# The following ops are ignored because we do not need these rules enabled for ONNX
IGNORED_OPS = {
    "pow",
    "pow_",
}


class TestGeneratedTypePromotionRuleSet(common_utils.TestCase):
    def test_generated_rule_set_is_up_to_date(self):
        generated_set = type_promotion._GENERATED_ATEN_TYPE_PROMOTION_RULE_SET
        latest_set = type_promotion.ElementwiseTypePromotionRuleSetGenerator.generate_from_torch_refs()
        latest_set = {rule for rule in latest_set if rule.op_name not in IGNORED_OPS}

        # Please update the list in torch/onnx/_internal/fx/passes/type_promotion.py following the instruction
        # if this test fails
        self.assertEqual(generated_set, latest_set)

    def test_initialize_type_promotion_table_succeeds(self):
        type_promotion.TypePromotionTable()


class TestFindCompatibleOpOverload(common_utils.TestCase):
    def test_skips_intermediate_traced_ops(self):
        """Regression test for https://github.com/pytorch/pytorch/issues/169002."""
        mask = torch.tensor([True, False, True])
        args = (mask, 0, -1000.0)

        class _FakeOpTraceDispatchMode:
            def __init__(self) -> None:
                self.traced_ops = [
                    torch.ops.aten.scalar_tensor.default,
                    torch.ops.aten.where.Scalar,
                ]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with mock.patch.object(
            type_promotion, "_OpTraceDispatchMode", _FakeOpTraceDispatchMode
        ):
            overload = type_promotion.find_compatible_op_overload(
                torch.ops.aten.where, args, {}
            )

        self.assertIsInstance(overload, torch._ops.OpOverload)
        self.assertEqual(overload.overloadpacket, torch.ops.aten.where)
        self.assertEqual(overload, torch.ops.aten.where.Scalar)


class TestTypePromotionONNXExport(common_utils.TestCase):
    @unittest.skipIf(onnx is None, "onnx is not available")
    @unittest.skipIf(not torch.cuda.is_available(), "CUDA is not available")
    def test_where_scalar_autocast_export_succeeds(self):
        """Regression test for https://github.com/pytorch/pytorch/issues/169002."""

        class WhereModel(torch.nn.Module):
            def forward(self, x):
                return torch.where(x > 0, 0, -1000.0)

        model = WhereModel().eval().cuda()
        x = torch.randn(2, 3, device=torch.device("cuda"))

        with torch.autocast("cuda", dtype=torch.float16):
            onnx_program = torch.onnx.export(
                model,
                (x,),
                dynamo=True,
            )

        self.assertIsNotNone(onnx_program)
        onnx.checker.check_model(onnx_program.model_proto)


if __name__ == "__main__":
    common_utils.run_tests()
