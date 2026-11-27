"""Model-specific Mac profiles and live admission checks."""

import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path

from localsr.core.edit_memory import (
    GIB,
    EditMemory,
    check_edit_pressure,
    estimate_edit_memory,
    plan_edit,
    unified_edit_size_limit,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    model["model_id"]: model
    for model in json.loads((ROOT / "src/localsr/core/edit_catalog.json").read_text())
}
PROFILES = json.loads((ROOT / "tests/fixtures/edit_size_profiles.json").read_text())


class EditMemoryTests(unittest.TestCase):
    def test_ui_profiles_match_worker_admission(self):
        for case in PROFILES:
            with self.subTest(**case):
                model = MODELS[case["model_id"]]
                total = case["ram_gib"] * GIB
                memory = EditMemory(total, int(total * 0.70), unified=True)
                self.assertEqual(unified_edit_size_limit(model, total), case["limit"])
                plan = plan_edit(model, memory, 1024)
                self.assertEqual(plan.max_dimension, case["limit"])
                self.assertLessEqual(plan.required_ram + plan.reserve_ram, memory.free_ram)
                self.assertLessEqual(plan.gpu_budget, int(total * 0.60))
                self.assertGreaterEqual(plan.process_limit, plan.required_ram)

    def test_smaller_explicit_size_stays_selected(self):
        memory = EditMemory(32 * GIB, 24 * GIB, unified=True)
        for limit in (512, 768, 1024):
            with self.subTest(limit=limit):
                plan = plan_edit(MODELS["qwen_edit_2511_q2_k"], memory, limit)
                self.assertEqual(plan.max_dimension, limit)

    def test_custom_files_decide_the_size(self):
        model = copy.deepcopy(MODELS["qwen_edit_2511_q2_k"])
        model["model_id"] = "__custom__"
        model.pop("min_unified_memory_gb")
        memory = EditMemory(32 * GIB, 24 * GIB, unified=True)
        self.assertEqual(plan_edit(model, memory, 1024).max_dimension, 1024)
        model["files"][0]["size_bytes"] = 14 * GIB
        self.assertEqual(plan_edit(model, memory, 1024).max_dimension, 512)

    def test_busy_mac_refuses_large_edit_without_a_silent_live_downgrade(self):
        memory = EditMemory(32 * GIB, 14 * GIB, unified=True)
        model = MODELS["qwen_edit_2511_q2_k"]
        self.assertEqual(plan_edit(model, memory, 512).max_dimension, 512)
        with self.assertRaisesRegex(MemoryError, "14.5 GiB available"):
            plan_edit(model, memory, 1024)

    def test_minimum_model_memory_still_applies(self):
        memory = EditMemory(16 * GIB, 16 * GIB, unified=True)
        with self.assertRaisesRegex(MemoryError, "smaller editing model"):
            plan_edit(MODELS["qwen_edit_2511_q2_k"], memory, 1024)

    def test_large_plan_uses_large_buffers_and_keeps_the_live_guard(self):
        memory = EditMemory(32 * GIB, 24 * GIB, unified=True, pressure="low")
        model = MODELS["qwen_edit_2511_q2_k"]
        plan = plan_edit(model, memory, 1024)
        small = plan_edit(model, memory, 512)
        self.assertEqual(plan.required_ram, estimate_edit_memory(model, True, 1024))
        self.assertGreater(plan.process_limit, small.process_limit)
        check_edit_pressure(memory, plan, 0, plan.process_limit)
        for change, used, kwargs, reason in (
            ({"pressure": "critical"}, 0, {"critical_samples": 2}, "critical memory pressure"),
            ({"swap_used": 17 * GIB}, 0, {}, "swapped"),
            ({}, plan.process_limit + 1, {}, "more than its"),
            (
                {"pressure": "warning", "swap_used": 3 * GIB},
                0,
                {"warning_seconds": 90},
                "kept swapping",
            ),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(MemoryError, reason):
                check_edit_pressure(replace(memory, **change), plan, 0, used, **kwargs)


if __name__ == "__main__":
    unittest.main()
