"""our-qa: a small multiple-choice QA dataset (OUR benchmark data) registered into
agent-scaling so THEIR topology classes (centralized/decentralized/hybrid/independent/
single) run on OUR tasks through THEIR proven harness (bridge 3b).

Added by multi-agent-training (Phase 4). Data is generated from setup/mmlu_subset.csv into
datasets/our-qa.json. Scoring is letter exact-match (no LLM grader).
"""
import re
from typing import Any, Dict, List, Union

from agent_scaling.datasets.base import Dataset, DatasetInstance, DatasetInstanceOutput
from agent_scaling.datasets.registry import register_dataset, register_dataset_instance


@register_dataset_instance("our-qa")
class OurQAInstance(DatasetInstance):
    task_id: str
    question: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    answer: str  # gold letter A-D

    def model_post_init(self, context: Any) -> None:
        self.expected_output = self.answer.strip().upper()

    def get_prompt_info(self) -> Dict[str, str]:
        q = (f"{self.question}\n"
             f"A. {self.option_a}\nB. {self.option_b}\n"
             f"C. {self.option_c}\nD. {self.option_d}\n"
             "Answer with the single letter (A, B, C, or D). "
             "End your reply with 'FINAL ANSWER: <letter>'.")
        return {"task_id": self.task_id, "question": q}


@register_dataset("our-qa")
class OurQADataset(Dataset):
    dataset_id: str = "our-qa"
    instances: List[OurQAInstance]

    def extract_answer(self, llm_output: str) -> str:
        text = llm_output or ""
        m = re.search(r"FINAL ANSWER:\s*([A-D])", text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        letters = re.findall(r"\b([A-D])\b", text.upper())
        return letters[-1] if letters else ""

    def get_instance_eval_output(
        self, instance_output: DatasetInstanceOutput[OurQAInstance]
    ) -> Dict[str, Any]:
        return {"pred": self.extract_answer(instance_output.agent_output)}

    def get_instance_eval_metrics(
        self, instance_output: DatasetInstanceOutput[OurQAInstance]
    ) -> Dict[str, Union[int, float]]:
        pred = self.extract_answer(instance_output.agent_output)
        return {"correct": int(pred == instance_output.data_instance.answer.strip().upper())}

    def get_metrics(self, eval_outputs: List[Dict[str, Any]]) -> Dict[str, Any]:
        correct = [e["correct"] for e in eval_outputs if isinstance(e, dict) and "correct" in e]
        return {
            "accuracy": round(sum(correct) / len(eval_outputs), 4) if eval_outputs else 0.0,
            "num_instances": len(eval_outputs),
        }
