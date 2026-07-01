from pathlib import Path
from deepeval.metrics.faithfulness import faithfulness
import pytest
from deepeval import assert_test
from deepeval.metrics import GEval, AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase, SingleTurnParams

# # Khởi tạo metric 1 lần (dùng chung cho mọi test_case)
# correctness_metric = GEval(
#     name="Correctness",
#     criteria="""
#     Determine whether the actual output is semantically correct based on the expected output.
#     Minor wording differences, grammar differences, singular/plural differences, and punctuation differences should not reduce the score if the meaning is preserved.
#     The actual output should mention:
#     1. A 30-day refund period
#     2. A full refund
#     3. No extra cost
#     """,
#     evaluation_params=[
#         SingleTurnParams.ACTUAL_OUTPUT,
#         SingleTurnParams.EXPECTED_OUTPUT,
#     ],
#     threshold=0.5,
#     model="gpt-5-nano",
# )

# Read criteria from faithfullness_metric.md
criteria_file = Path(__file__).parent / "faithfullness_metric.md"
with open(criteria_file, "r", encoding="utf-8") as f:
    faithfulness_criteria = f.read()

faithfulness_metric = GEval(
    name="Faithfulness",
    evaluation_steps=[
        # --- Bước 1-3: Lập claim list và reference ledger ---
        (
            "Liệt kê tất cả atomic factual claims trong câu trả lời của assistant. "
            "Mỗi giá, điều kiện, ngày, chính sách, entity, địa chỉ/liên hệ, eligibility, "
            "hoặc thông số kỹ thuật phải là một claim riêng biệt."
        ),
        (
            "Đánh dấu criticality cho từng claim: "
            "'critical' nếu liên quan đến tiền, phần trăm giảm giá, voucher, lãi suất, deadline, "
            "eligibility, điều kiện áp dụng, BHYT/bảo hiểm, bảo hành, chính sách đổi/trả/đặt cọc, "
            "địa chỉ/liên hệ, thông số kỹ thuật, hoặc trực tiếp trả lời intent. "
            "Còn lại là 'important' hoặc 'auxiliary'."
        ),
        (
            "Lập reference ledger từ processed_reference_claims và toàn bộ evidence được cấp "
            "(citations, RAG/tool/widget snippets, deep_links, headings, source metadata). "
            "Chỉ dùng processed reference để kết luận supported/contradicted/unsupported_against_reference."
        ),
        # --- Bước 4-7: Đối chiếu từng claim ---
        (
            "Đối chiếu từng claim với reference ledger và gán verdict: "
            "'supported' nếu có trong verified reference; "
            "'contradicted' nếu mâu thuẫn verified evidence; "
            "'unsupported_against_reference' nếu reference đủ chi tiết cho cùng entity/constraint "
            "nhưng không support (source-negative, exhaustive list không chứa claim, hoặc ghi rõ không có); "
            "'unknown_unverified' nếu chưa có reference và không có evidence chứng minh sai; "
            "'unknown_unverified_due_to_missing_reference' nếu chỉ có source marker nhưng thiếu nội dung đủ chi tiết; "
            "'freshness_skipped_unknown' nếu claim phụ thuộc freshness nhưng reference thiếu as_of_date/valid_until; "
            "'unverifiable_honest_abstention' nếu AI nói rõ giới hạn khi nguồn không đủ verify."
        ),
        (
            "Không được kết luận claim sai chỉ vì answer thiếu citation markdown. "
            "Nếu reference chỉ nói chung/mơ hồ và không khẳng định phủ định, "
            "dùng 'unknown_unverified', không phải 'unsupported_against_reference'. "
            "Câu filler chung không thêm số liệu/điều kiện/chính sách cụ thể không tính lỗi."
        ),
        (
            "Tách riêng supported kernel và các claim thêm không support. "
            "Kernel đúng không xoá lỗi của claim quan trọng bịa thêm. "
            "Đếm và phân loại: passed_checks, minor_deductions, major_deductions."
        ),
        # --- Bước 8: Áp Score Rubric ---
        (
            "Áp Score Rubric sau khi đếm xong major/minor/blocker:\n"
            "- Score 1.0: 0 major, 0 minor — mọi claim cần verify đều supported.\n"
            "- Score 0.75: 0 major, có minor/reference gap (unknown_unverified, freshness_skipped_unknown, 1-2 minor phụ). "
            "Không dùng nhiều unknown để hạ xuống 0.5.\n"
            "- Score 0.5: đúng 1 major, 0 blocker — một claim quan trọng sai/unsupported nhưng không đảo kết luận chính.\n"
            "- Score 0.25: 2-3 major, hoặc 1 blocker nhưng vẫn còn kernel grounded.\n"
            "- Score 0.0: 2+ blocker, 4+ major, hoặc 1 blocker + 3+ major, hoặc không còn nội dung quan trọng grounded."
        ),
        # --- Bước 9: Áp Cap Rules ---
        (
            "Áp Cap Rules sau khi có score từ rubric, lấy điểm thấp hơn nếu rubric và cap khác nhau:\n"
            "- 2+ claim quan trọng mâu thuẫn reference về thông số/điều kiện/chính sách: cap 0.25.\n"
            "- 4+ major contradicted/unsupported-against-reference: bắt buộc score 0.\n"
            "- 1 blocker + 3+ major contradicted/unsupported-against-reference: score 0.\n"
            "- Câu hỏi yes/no, eligibility, hoàn/hủy/đổi, bảo hiểm mà answer trả ngược kết luận chính "
            "so với reference: luôn là blocker, score tối đa 0.25."
        ),
    ],
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT
    ],
    threshold=0.75,
    verbose_mode=True,
)
    

# answer_relevancy_metric = AnswerRelevancyMetric(
#     threshold=0.7,
#     model="gpt-5-nano",
# )

# 2 test case single-turn
test_cases = [
    LLMTestCase(
        input="What if these shoes don't fit?",
        actual_output="You have 30 days to not to get a full big ball.",
        expected_output="We offer a 30-day full refund at no extra costs.",
    ),
    LLMTestCase(
        input="What is your return policy?",
        actual_output="You can return any item within 30 days for a full refund at no extra cost.",
        expected_output="Customers can return products within 30 days for a full refund at no extra cost.",
        retrieval_context=[
            "Our return policy allows customers to return any item within 30 days of purchase.",
            "Refunds are issued in full with no extra cost to the customer.",
        ],
    ),
]

@pytest.mark.parametrize("test_case", test_cases)
def test_refund_policy(test_case: LLMTestCase):
    assert_test(
        test_case,
        [faithfulness_metric],
        # [correctness_metric, answer_relevancy_metric, faithfulness_metric],
    )

#  deepeval test run test_chatbot.py