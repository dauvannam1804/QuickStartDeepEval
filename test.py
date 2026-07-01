import textwrap
from deepeval.metrics import GEval

# Define subclass of GEval to customize evaluation steps prompt
class CustomGEval(GEval):
    def _get_prompt(self, method, *, template_class=None, multimodal=False, strict=True, **kwargs):
        if method == "generate_evaluation_steps":
            return textwrap.dedent(
                f"""
                You are given evaluation criteria for assessing {kwargs.get('parameters')}. Based on the criteria,
                produce 3-4 clear steps that explain how to evaluate the quality of {kwargs.get('parameters')}.

                Criteria:
                {kwargs.get('criteria')}

                Return JSON only, in this format:
                {{
                    "steps": [
                        "Step 1",
                        "Step 2",
                        "Step 3"
                    ]
                }}

                JSON:
                """
            )
        return super()._get_prompt(
            method,
            template_class="GEval",
            multimodal=multimodal,
            strict=strict,
            **kwargs,
        )

# Inject custom template to metric by using CustomGEval subclass
metric = CustomGEval(
    name="Custom Metric",
    criteria="Your criteria here",
    # evaluation_params=[...] # Add your evaluation parameters here
)
# metric.measure(...)