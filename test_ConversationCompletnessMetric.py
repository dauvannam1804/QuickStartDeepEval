from deepeval import evaluate
from deepeval.test_case import Turn, ConversationalTestCase
from deepeval.metrics import ConversationCompletenessMetric

convo_test_case = ConversationalTestCase(
    turns=[
        Turn(role="user", content="I need to cancel my subscription and get a refund."),
        Turn(role="assistant", content="I've cancelled your subscription."),
        Turn(role="user", content="What about the refund?"),
        Turn(role="assistant", content="Your refund of $29.99 has been processed. It will appear in 3-5 business days."),
    ]
)
metric = ConversationCompletenessMetric(threshold=0.7, verbose_mode=True)

# evaluate(test_cases=[convo_test_case], metrics=[metric])
metric.measure(convo_test_case)

print(metric.score, metric.reason)