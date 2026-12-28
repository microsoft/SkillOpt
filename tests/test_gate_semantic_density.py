"""Regression tests for protected-region stripping in compute_semantic_density."""
from __future__ import annotations

import unittest

from skillopt.evaluation.gate import compute_semantic_density, evaluate_gate, select_gate_score
from skillopt.optimizer.appendix import APPENDIX_END, APPENDIX_HEADING, APPENDIX_START
from skillopt.optimizer.slow_update import SLOW_UPDATE_END, SLOW_UPDATE_START


class TestGateSemanticDensity(unittest.TestCase):
    def test_appendix_and_slow_update_blocks_do_not_inflate_density(self):
        base_skill = "# Skill\n\nFollow the instructions carefully.\n"
        base_density = compute_semantic_density(base_skill)
        self.assertEqual(base_density, 0.0)

        with_appendix = (
            f"{base_skill}\n"
            f"{APPENDIX_START}\n{APPENDIX_HEADING}\n"
            "- MUST ALWAYS NEVER ONLY CRITICAL VERIFY.\n"
            f"{APPENDIX_END}\n"
        )
        self.assertEqual(compute_semantic_density(with_appendix), base_density)

        with_slow_update = (
            f"{base_skill}\n"
            f"{SLOW_UPDATE_START}\n"
            "ALWAYS VERIFY MUST NEVER.\n"
            f"{SLOW_UPDATE_END}\n"
        )
        self.assertEqual(compute_semantic_density(with_slow_update), base_density)

    def test_stray_end_marker_before_appendix_still_strips_block(self):
        skill = (
            f"# Skill\n\nstray {APPENDIX_END}\n\n"
            "Follow the instructions.\n\n"
            f"{APPENDIX_START}\n{APPENDIX_HEADING}\n- MUST ALWAYS NEVER.\n{APPENDIX_END}\n"
        )
        self.assertEqual(compute_semantic_density(skill), 0.0)

    def test_evaluate_gate_ignores_directive_words_inside_appendix(self):
        current_skill = "# Skill\n\nFollow steps.\n"
        candidate_skill = (
            f"{current_skill}\n"
            f"{APPENDIX_START}\n{APPENDIX_HEADING}\n"
            "- MUST ALWAYS NEVER ONLY CRITICAL.\n"
            f"{APPENDIX_END}\n"
        )
        cur_score = select_gate_score(
            0.8, 0.8, metric="hard", skill_content=current_skill, use_semantic_density=True
        )
        gate = evaluate_gate(
            candidate_skill=candidate_skill,
            cand_hard=0.8,
            current_skill=current_skill,
            current_score=cur_score,
            best_skill=current_skill,
            best_score=cur_score,
            best_step=0,
            global_step=1,
            metric="hard",
            use_semantic_density=True,
        )
        self.assertEqual(gate.action, "reject")


if __name__ == "__main__":
    unittest.main()
