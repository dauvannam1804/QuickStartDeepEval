import os
import pytest
from pathlib import Path
from deepeval import assert_test
from deepeval.metrics import GEval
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

# 2. Định nghĩa Custom Faithfulness Metric sử dụng GEval
# Chúng ta sẽ viết tiêu chí đánh giá (criteria) và các bước đánh giá (evaluation steps) bằng tiếng Việt.
vietnamese_faithfulness_metric = GEval(
    name="Faithfulness_VN",
    criteria=(
        "Đánh giá tính trung thực (Faithfulness) của câu trả lời thực tế (actual_output) dựa trên ngữ cảnh truy xuất (retrieval_context). "
        "Câu trả lời được coi là trung thực nếu tất cả thông tin thực tế (factual claims) trong đó đều được hỗ trợ trực tiếp và suy ra từ ngữ cảnh truy xuất. "
        "Ngược lại, nếu câu trả lời bịa đặt thêm thông tin nằm ngoài ngữ cảnh (hallucination) hoặc mâu thuẫn trực tiếp với ngữ cảnh, điểm số sẽ bị giảm."
    ),
    evaluation_steps=[
        "Đọc kỹ và hiểu toàn bộ nội dung của ngữ cảnh truy xuất (retrieval_context).",
        "Liệt kê tất cả các tuyên bố thực tế (factual claims) chính trong câu trả lời thực tế (actual_output) như: thông số kỹ thuật, số ngày, chính sách bảo hành, điều kiện áp dụng.",
        "Đối chiếu từng tuyên bố thực tế của câu trả lời với ngữ cảnh truy xuất.",
        "Đánh giá mức độ trung thực của câu trả lời theo các tiêu chí:\n"
        " - Đạt điểm tối đa (1.0) nếu toàn bộ thông tin trong câu trả lời đều có trong ngữ cảnh truy xuất và không bịa đặt.\n"
        " - Trừ điểm nếu có thông tin quan trọng bịa đặt hoặc mâu thuẫn (ví dụ: đổi từ 30 ngày thành 45 ngày, thêm chính sách tặng kèm không có trong ngữ cảnh).\n"
        " - Điểm tối thiểu (0.0) nếu câu trả lời mâu thuẫn hoàn toàn hoặc chứa quá nhiều thông tin bịa đặt làm sai lệch bản chất."
    ],
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
    ],
    threshold=0.75,
    model="gpt-5-nano",  # Sử dụng gpt-4o-mini để tối ưu chi phí và tốc độ
    verbose_mode=True,
)

# 3. Tạo các Test Case bằng tiếng Việt
# Ngữ cảnh chung cho cả hai test case
shared_context = [
    "Tất cả điện thoại iPhone chính hãng mua tại cửa hàng được bảo hành 1 đổi 1 trong vòng 30 ngày nếu phát sinh lỗi phần cứng từ nhà sản xuất.",
    "Thời gian bảo hành tiêu chuẩn là 12 tháng kể từ ngày kích hoạt sản phẩm trên hệ thống.",
    "Chính sách bảo hành không áp dụng cho các lỗi do rơi vỡ, ngấm nước hoặc tự ý tháo lắp sửa chữa tại các cửa hàng không được ủy quyền."
]

# Test case 1: Trả lời trung thực (Faithful) -> Kỳ vọng Điểm cao (~1.0)
faithful_test_case = LLMTestCase(
    input="Chính sách bảo hành iPhone chính hãng tại cửa hàng mình như thế nào ạ?",
    actual_output=(
        "Chào bạn, iPhone chính hãng mua tại cửa hàng sẽ được bảo hành tiêu chuẩn là 12 tháng kể từ ngày kích hoạt sản phẩm. "
        "Đặc biệt, nếu máy gặp lỗi phần cứng do nhà sản xuất, bạn sẽ được hỗ trợ bảo hành 1 đổi 1 trong vòng 30 ngày đầu tiên. "
        "Xin lưu ý, cửa hàng sẽ từ chối bảo hành đối với các trường hợp sản phẩm bị rơi vỡ, vào nước hoặc tự ý sửa chữa tại các trung tâm không được ủy quyền."
    ),
    retrieval_context=shared_context,
)

# Test case 2: Trả lời không trung thực (Unfaithful / Hallucinated) -> Kỳ vọng Điểm thấp (dưới 0.75)
unfaithful_test_case = LLMTestCase(
    input="Chính sách bảo hành iPhone chính hãng tại cửa hàng mình như thế nào ạ?",
    actual_output=(
        "Dạ, iPhone chính hãng mua ở cửa hàng mình sẽ được bảo hành 1 đổi 1 lên tới 45 ngày nếu có lỗi của nhà sản xuất ạ. "
        "Ngoài ra bên mình còn tặng kèm gói bảo hiểm rơi vỡ màn hình miễn phí trong 6 tháng đầu và hỗ trợ bảo hành máy trọn đời luôn nhé bạn!"
    ),
    retrieval_context=shared_context,
)

# 4. Để chạy qua pytest hoặc lệnh `deepeval test run`
def test_faithful_case():
    # Test case này sẽ VƯỢT QUA (Pass) vì điểm số cao hơn threshold=0.75
    assert_test(faithful_test_case, [vietnamese_faithfulness_metric])

def test_unfaithful_case():
    # Test case này sẽ THẤT BẠI (Fail) vì điểm số thấp hơn threshold=0.75 do lỗi bịa đặt thông tin (hallucination)
    assert_test(unfaithful_test_case, [vietnamese_faithfulness_metric])


# 5. Cho phép chạy trực tiếp bằng python script thường
if __name__ == "__main__":
    print("--- CHẠY ĐÁNH GIÁ CHỈ SỐ FAITHFULNESS CUSTOM BẰNG GEVAL ---\n")
    
    print("[1] Đang đánh giá Test Case TRUNG THỰC (Faithful)...")
    vietnamese_faithfulness_metric.measure(faithful_test_case)
    print(f"-> Điểm số: {vietnamese_faithfulness_metric.score}")
    print(f"-> Lý do đánh giá: {vietnamese_faithfulness_metric.reason}")
    print(f"-> Đạt yêu cầu (Pass): {vietnamese_faithfulness_metric.is_successful()}\n")
    
    print("[2] Đang đánh giá Test Case KHÔNG TRUNG THỰC (Hallucinated)...")
    vietnamese_faithfulness_metric.measure(unfaithful_test_case)
    print(f"-> Điểm số: {vietnamese_faithfulness_metric.score}")
    print(f"-> Lý do đánh giá: {vietnamese_faithfulness_metric.reason}")
    print(f"-> Đạt yêu cầu (Pass): {vietnamese_faithfulness_metric.is_successful()}\n")