



*This project has been created as part of the 42 curriculum by julcleme.*

# Call Me Maybe

## Description
**Call Me Maybe** is a project exploring the capabilities of Small Language Models (SLMs) in the context of **Function Calling**. The goal is to implement a robust, constrained decoding mechanism that forces a generative model to output valid JSON structured according to specific function definitions.

By restricting the model's generation process, we ensure that the output always adheres to the required schema, making it reliable for programmatic integration, even with smaller, less capable models.

## Instructions

### Prerequisites
- Python 3.10+
- `uv` package manager
- `make`
- `+2Gb of storage` to download the model

### Installation
Clone the repository and install dependencies using the Makefile:
```bash
make install
```
This will set up a virtual environment (using `uv` if available, or standard venv) and install `torch` and other requirements.

### Execution
To run the main constrained decoding demonstration:
```bash
make run
```
This will execute the program using the input data in `data/input/`.

You can also run it manually:
```bash
uv run python -m src
```

## Resources
- **Hugging Face Transformers**: Documentation for model loading and tokenization.
- **Qwen Model**: The Qwen series of models used for their efficiency.
- **Constrained Decoding**: Research and articles on FSM-based generation strategies.

### AI Usage
AI assistants (GitHub Copilot) were used in this project to:
- **Scaffold the FSM Logic**: Helping design the state transitions for the custom JSON parser.
- **Debug Token Handling**: Assisting in identifying issues with specific token encodings and tokenizer quirks.
- **Refactoring**: Improving code modularity between the LLM SDK and the main application logic.

## Algorithm Explanation
The core of this project is a **Finite State Machine (FSM)** driven constrained decoding algorithm.

1.  **State Definition**: The generation process is broken down into granular states (e.g., `START`, `OPEN_QUOTE_FN_KEY`, `FN_VALUE`, `ARG_VALUE`, etc.) defined in the `Stage` enum.
2.  **Logit Masking**: At each generation step, the algorithm inspects the current state.
    - If expecting a specific syntax token (like `"` or `:`), only that token's ID is allowed.
    - If expecting a function name (`FN_VALUE`), only tokens that validly continue a known function name are allowed (using a prefix matching strategy).
    - If expecting a value (`ARG_VALUE`), the allowed tokens are restricted based on the argument type (e.g., only digits for `int`, excluding quotes for uncompleted strings).
3.  **Deterministic Guidance**: The model's raw logits are masked (non-allowed tokens are set to -infinity or excluded) so that probability is only assigned to valid next tokens. This forces the model to "stay on the rails" of the valid JSON schema defined by the available functions.

## Design Decisions
- **FSM over Regex**: An explicit FSM was chosen over regex-based constraints for finer control over state transitions and easier integration with custom logic (like validating function arguments dynamically).
- **Small Model (`Qwen/Qwen3-0.6B`)**: We purposefully chose a small model to demonstrate that with strong constraints, even lightweight models can reliably perform structured tasks that usually require much larger models.
- **On-the-fly Token Masking**: Constraints are applied at the logit level during generation, preventing invalid paths before they are sampled.
- **Mask Calculation Optimisation**: Since the mask is always smaller than the vocabulary, logits are calculated minimal amount of time to be more efficient (this task can take up to 0.6s per iteration).

## Performance Analysis
- **Accuracy**: The output is **100% syntactically correct JSON**. The approach guarantees that if an output is produced, it conforms to the schema.
- **Speed**: The overhead of the FSM check at each token step is minimal compared to the model inference time.
- **Reliability**: Extremely high for structural compliance. The functional correctness (choosing the *right* function) depends on the model's understanding of the prompt, but the *format* is guaranteed.

## Challenges Faced
- **Tokenizer Quirks**: Handling how different tokenizers handle leading spaces or special characters (like `Ġ`) was a significant challenge when matching exact strings for function names.
- **State Complexity**: Managing the complex hierarchy of JSON states (objects inside objects, verifying argument types) required careful FSM design.
- **Partial Token Matching**: Implementing a lookup to allow the model to generate multi-token function names one token at a time.

## Testing Strategy
- **Unit Testing**: Tests were run against a dataset of prompts (`function_calling_tests.json`) covering various edge cases.
- **Schema Validation**: The output of every run is parsed as JSON. The test fails if the output cannot be parsed or if it doesn't match the expected structure (though the FSM makes this highly unlikely).

## Example Usage
Input Prompt:
```text
Get the weather for Paris.
```

The system constrains the output to match a available `get_weather` function definition.

Model Output (guaranteed JSON):
```json
{
  "function": "get_weather",
  "args": {
    "location": "Paris",
    "unit": "celsius"
  }
}
```