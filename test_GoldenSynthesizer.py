from deepeval.synthesizer import Synthesizer
from deepeval.synthesizer.config import StylingConfig

styling_config = StylingConfig(
  input_format="Questions in English that asks for data in database.",
  expected_output_format="SQL query based on the given input",
  task="Answering text-to-SQL-related queries by querying a database and returning the results to users",
  scenario="Non-technical users trying to query a database using plain English.",
)

synthesizer = Synthesizer(styling_config=styling_config, model="gpt-5-nano")

goldens = synthesizer.generate_goldens_from_scratch(num_goldens=5)
print(goldens)

'''
[Golden(input='Rewritten Input:\nImagine last wk orders spiking 2x during a supply shock; what patterns emerge?', actual_output=None, expected_output=None, context=None, retrieval_context=None, additional_metadata={'evolutions': ['Hypothetical']}, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None), Golden(input="What's this month's total sales revenue (TMSR)?", actual_output=None, expected_output=None, context=None, retrieval_context=None, additional_metadata={'evolutions': ['Concretizing']}, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None), Golden(input='Rewritten Input:\nWhich customer has the highest YTD purchases in 2026?', actual_output=None, expected_output=None, context=None, retrieval_context=None, additional_metadata={'evolutions': ['Concretizing']}, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None), Golden(input="Show total stock qty for 'Blue Widget' across all locs; include last update.", actual_output=None, expected_output=None, context=None, retrieval_context=None, additional_metadata={'evolutions': ['Constrained']}, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None), Golden(input='Derive avg fulfillment lead for orders closed in last 30d.', actual_output=None, expected_output=None, context=None, retrieval_context=None, additional_metadata={'evolutions': ['In-Breadth']}, comments=None, tools_called=None, expected_tools=None, source_file=None, name=None, custom_column_key_values=None, multimodal=False, images_mapping=None)]
'''