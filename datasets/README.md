# Fixed handbook evidence

Each row in test_cases.json contains an ID, inputs, expected behavior and facts, and a human-labeled sample answer. Only pass case.model_inputs() to the chatbot. The sample labels are calibration examples, not measured results.

TC01–TC06 cover correct, unsupported, irrelevant, invented, abstaining and incomplete answers. TC07 includes a learning allowance alongside probation. TC08 removes all evidence for the same question. The reference fact remains available to the evaluator so it can distinguish missing evidence from an invented answer.

Use the session fixture test_data or call handbook_data.load_cases() during collection. Each worker caches immutable cases by path. Restart pytest after editing the file.

expected_scores.json stores the reviewed MLF-05 regression expectations separately from the model inputs. Each key matches a test_cases.json ID. The failures list names metrics expected to be false. All other metrics must be true. The overall verdict ignores the two context diagnostics. Review rubric changes before changing this file. Keep the short names stable because they form pytest node IDs.
