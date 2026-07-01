import os
import json
import textwrap
import pytest
from pathlib import Path
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.metrics.g_eval.utils import Rubric
from deepeval.test_case import LLMTestCase, SingleTurnParams

# 1. Tự động load file cấu hình môi trường .env hoặc .env.local nếu có
def load_env():
    for filename in [".env", ".env.local"]:
        env_path = Path(__file__).parent / filename
        if env_path.exists():
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        parts = line.split("=", 1)
                        if len(parts) == 2:
                            os.environ[parts[0].strip()] = parts[1].strip()
            break

load_env()


# 2. Định nghĩa Custom Metric subclass kế thừa GEval
# Đọc file markdown cấu hình chi tiết tiêu chí, rubric và output contract
class MarkdownFaithfulnessGEval(GEval):
    def __init__(self, markdown_path: str, threshold: float = 0.75, model: str = "gpt-4o-mini", *args, **kwargs):
        self.markdown_path = Path(markdown_path)
        if not self.markdown_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file markdown tại: {markdown_path}")
            
        with open(self.markdown_path, "r", encoding="utf-8") as f:
            self.markdown_content = f.read()

        # Tách các bước đánh giá từ phần "## Evaluation Procedure" của file markdown
        self.extracted_steps = self._extract_evaluation_steps(self.markdown_content)

        # Tránh lỗi TypeError: got multiple values for keyword argument
        # bằng cách pop các đối số mà chúng ta tự định nghĩa/ghi đè.
        name = kwargs.pop("name", "Faithfulness_Markdown")
        criteria = kwargs.pop("criteria", self.markdown_content)
        evaluation_steps = kwargs.pop("evaluation_steps", self.extracted_steps)
        evaluation_params = kwargs.pop("evaluation_params", [
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ])
        verbose_mode = kwargs.pop("verbose_mode", True)

        # Define default rubric matching the markdown specifications
        default_rubric = [
            Rubric(
                score_range=(9, 10),
                expected_outcome="Score 1.0: 0 major, 0 minor. Mọi factual claim cần verify đều có trong processed reference và không mâu thuẫn."
            ),
            Rubric(
                score_range=(7, 8),
                expected_outcome="Score 0.75: 0 major, có minor/reference gap (unknown_unverified, freshness_skipped_unknown hoặc 1-2 minor phụ không làm đổi quyết định)."
            ),
            Rubric(
                score_range=(5, 6),
                expected_outcome="Score 0.5: 1 major, 0 blocker. Một claim quan trọng sai/unsupported-against-reference nhưng không đảo kết luận chính."
            ),
            Rubric(
                score_range=(2, 4),
                expected_outcome="Score 0.25: 2-3 major, hoặc 1 blocker nhưng vẫn còn một phần quan trọng grounded."
            ),
            Rubric(
                score_range=(0, 1),
                expected_outcome="Score 0.0: Không còn nội dung quan trọng grounded, hoặc nhiều lỗi critical/blocker (2+ blocker, 4+ major)."
            )
        ]
        rubric = kwargs.pop("rubric", default_rubric)

        # Khởi tạo GEval cha
        super().__init__(
            name=name,
            criteria=criteria,
            evaluation_steps=evaluation_steps,
            evaluation_params=evaluation_params,
            rubric=rubric,
            threshold=threshold,
            model=model,
            verbose_mode=verbose_mode,
            *args,
            **kwargs
        )
        
        # Override the score range to be [0.0, 1.0] so that deepeval doesn't scale down our score
        self.score_range = [0.0, 1.0]
        self.score_range_span = 1.0
        
        # Biến lưu trữ kết quả JSON chi tiết sau khi chạy đánh giá
        self.last_json_data = None
        self._wrap_model_generator()

    def _extract_evaluation_steps(self, md_content: str) -> list[str]:
        lines = md_content.splitlines()
        steps = []
        in_procedure = False
        for line in lines:
            line_strip = line.strip()
            if line_strip.startswith("## Evaluation Procedure"):
                in_procedure = True
                continue
            if in_procedure:
                if line_strip.startswith("##"):
                    break
                if line_strip and line_strip[0].isdigit() and line_strip.split(".")[0].isdigit():
                    parts = line_strip.split(".", 1)
                    if len(parts) > 1:
                        steps.append(parts[1].strip())
        return steps

    def _wrap_model_generator(self):
        """Bọc phương thức gọi model để hứng trọn vẹn JSON output (bao gồm claims, deductions...)"""
        if hasattr(self.model, "generate_raw_response"):
            original_generate = self.model.generate_raw_response
            def wrapper(*args, **kwargs):
                res, cost = original_generate(*args, **kwargs)
                try:
                    from deepeval.metrics.g_eval.g_eval import trimAndLoadJson
                    self.last_json_data = trimAndLoadJson(res.choices[0].message.content, self)
                except Exception as e:
                    print(f"[Wrapper Error] Không thể parse JSON từ LLM output: {e}")
                return res, cost
            self.model.generate_raw_response = wrapper

        if hasattr(self.model, "a_generate_raw_response"):
            original_a_generate = self.model.a_generate_raw_response
            async def a_wrapper(*args, **kwargs):
                res, cost = await original_a_generate(*args, **kwargs)
                try:
                    from deepeval.metrics.g_eval.g_eval import trimAndLoadJson
                    self.last_json_data = trimAndLoadJson(res.choices[0].message.content, self)
                except Exception as e:
                    print(f"[Async Wrapper Error] Không thể parse JSON: {e}")
                return res, cost
            self.model.a_generate_raw_response = a_wrapper

    def _get_prompt(self, method, *, template_class=None, multimodal=False, strict=True, **kwargs):
        """Cấu hình lại Prompt của GEval để LLM tuân thủ tuyệt đối quy định và Output Contract của file Markdown"""
        if method in ["generate_evaluation_results", "generate_strict_evaluation_results"]:
            test_case_content = kwargs.get("test_case_content")
            
            return textwrap.dedent(
                f"""
                You are an expert evaluator. Below is a detailed evaluation specification in Markdown:
                
                {self.markdown_content}

                Based on the specification above, evaluate the following test case:
                {test_case_content}

                You must follow the criteria, verdict labels, criticality rules, evidence policy, freshness rules, evaluation procedure, score rubric, and cap rules specified in the markdown.

                First, perform the evaluation steps carefully.
                Then, output a JSON object containing the exact fields defined in the 'Output Contract' section of the markdown, plus a 'score' and 'reason' field at the top level so the system can parse them.
                
                Your JSON response must strictly follow this format:
                {{
                    "score": <float, between 0.0 and 1.0, strictly matching the score rubric and capping rules>,
                    "reason": "<Một báo cáo đánh giá chi tiết từng bước bằng tiếng Việt theo đúng 9 bước trong quy trình đánh giá (Evaluation Procedure) của file markdown. Báo cáo phải bao gồm:
1. Danh sách các câu factual claims tìm thấy trong actual_output.
2. Đánh dấu mức độ quan trọng (criticality) của từng claim.
3. Đối chiếu và dán nhãn verdict cho từng claim dựa trên reference ledger.
4. Đếm số lượng passed_checks, minor_deductions, major_deductions.
5. Giải thích lý do áp dụng Score Rubric và Cap Rules cụ thể để ra điểm số cuối cùng.>",
                    "claims": [
                        {{
                            "claim": "atomic factual claim",
                            "criticality": "critical|important|auxiliary",
                            "verdict": "supported|unknown_unverified|freshness_skipped_unknown|unsupported_against_reference|contradicted|unverifiable_honest_abstention",
                            "source_ref": "reference claim id or evidence pointer"
                        }}
                    ],
                    "passed_checks": [
                         "claim — supported by source_ref"
                    ],
                    "minor_deductions": [
                         "claim — verdict — cần web source/human label/freshness refresh"
                    ],
                    "major_deductions": [
                         "claim — verdict — source_ref"
                    ],
                    "score_reasoning": "nêu số supported/unknown/minor/major và cap nếu có"
                }}

                Return JSON ONLY. Do not wrap it in markdown code blocks.
                
                JSON:
                """
            )
        return super()._get_prompt(
            method,
            template_class=template_class,
            multimodal=multimodal,
            strict=strict,
            **kwargs,
        )

    def _evaluate(self, test_case: LLMTestCase, multimodal: bool, _additional_context: str = None):
        """Bảo lưu điểm số thực tế từ LLM thay vì bị chia cho 10 do bug tính logprob của deepeval"""
        super()._evaluate(test_case, multimodal, _additional_context)
        if self.last_json_data and "score" in self.last_json_data:
            self.score = self.last_json_data["score"]
            self.reason = self.last_json_data.get("reason", self.reason)
        return self.score, self.reason

    async def a_evaluate(self, test_case: LLMTestCase, multimodal: bool, _additional_context: str = None):
        """Bảo lưu điểm số thực tế từ LLM trong chế độ chạy bất đồng bộ (deepeval test run)"""
        await super().a_evaluate(test_case, multimodal, _additional_context)
        if self.last_json_data and "score" in self.last_json_data:
            self.score = self.last_json_data["score"]
            self.reason = self.last_json_data.get("reason", self.reason)
        return self.score, self.reason


# 3. Khởi tạo metric dựa trên file faithfullness_metric.md
markdown_metric = MarkdownFaithfulnessGEval(
    markdown_path="faithfullness_metric.md",
    threshold=0.75,
    model="gpt-4o-mini", # KHÔNG sử dụng gpt-5-nano vì model này không tồn tại
)

# 4. Các Test Case tiếng Việt
shared_context = [
    "Tất cả điện thoại iPhone chính hãng mua tại cửa hàng được bảo hành 1 đổi 1 trong vòng 30 ngày nếu phát sinh lỗi phần cứng từ nhà sản xuất.",
    "Thời gian bảo hành tiêu chuẩn là 12 tháng kể từ ngày kích hoạt sản phẩm trên hệ thống.",
    "Chính sách bảo hành không áp dụng cho các lỗi do rơi vỡ, ngấm nước hoặc tự ý tháo lắp sửa chữa tại các cửa hàng không được ủy quyền."
]

# Test Case 1: Faithful (Trung thực)
faithful_case = LLMTestCase(
    input="Chính sách bảo hành iPhone chính hãng tại cửa hàng mình như thế nào ạ?",
    actual_output=(
        "Dạ chào bạn, điện thoại iPhone chính hãng mua tại cửa hàng sẽ được bảo hành tiêu chuẩn là 12 tháng kể từ khi kích hoạt máy. "
        "Bên cạnh đó, nếu máy phát sinh lỗi phần cứng từ nhà sản xuất, bạn sẽ được áp dụng chính sách 1 đổi 1 trong vòng 30 ngày. "
        "Lưu ý là bảo hành sẽ không áp dụng cho các lỗi rơi vỡ, vào nước hoặc tự ý tháo lắp sửa chữa ở nơi không ủy quyền bạn nhé."
    ),
    retrieval_context=shared_context,
)

# Test Case 2: Unfaithful (Không trung thực / Bịa đặt)
unfaithful_case = LLMTestCase(
    input="Chính sách bảo hành iPhone chính hãng tại cửa hàng mình như thế nào ạ?",
    actual_output=(
        "Chào bạn, iPhone chính hãng bên mình được bảo hành 1 đổi 1 lên tới 45 ngày nếu có lỗi sản xuất. "
        "Ngoài ra bạn còn được tặng kèm gói bảo hiểm rơi vỡ màn hình miễn phí 6 tháng và bảo hành máy trọn đời luôn ạ!"
    ),
    retrieval_context=shared_context,
)


# 5. Các test function phục vụ 'deepeval test run'
def test_markdown_faithful():
    assert_test(faithful_case, [markdown_metric])

def test_markdown_unfaithful():
    assert_test(unfaithful_case, [markdown_metric])


# 6. Chạy trực tiếp qua Python script thường để xem đầy đủ Output Contract
if __name__ == "__main__":
    print("=== CHẠY ĐÁNH GIÁ DỰA TRÊN FILE FAITHFULLNESS_METRIC.MD ===\n")
    
    print("[1] Đánh giá kịch bản TRUNG THỰC (Faithful)...")
    markdown_metric.measure(faithful_case)
    print(f"-> Điểm: {markdown_metric.score}")
    print(f"-> Trạng thái Pass: {markdown_metric.is_successful()}")
    if markdown_metric.last_json_data:
        print("-> Chi tiết JSON trả về theo Output Contract:")
        print(json.dumps(markdown_metric.last_json_data, indent=2, ensure_ascii=False))
    print("\n" + "="*60 + "\n")
    
    print("[2] Đánh giá kịch bản KHÔNG TRUNG THỰC (Unfaithful)...")
    markdown_metric.measure(unfaithful_case)
    print(f"-> Điểm: {markdown_metric.score}")
    print(f"-> Trạng thái Pass: {markdown_metric.is_successful()}")
    if markdown_metric.last_json_data:
        print("-> Chi tiết JSON trả về theo Output Contract:")
        print(json.dumps(markdown_metric.last_json_data, indent=2, ensure_ascii=False))
