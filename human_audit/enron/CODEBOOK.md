# Enron template-pair annotation codebook

Judge the masked pair without seeing the model label or the other annotator's answer.

Question: Are these two emails the same campaign/template—copies of one message where only surface details such as names, addresses, URLs, dates, phone numbers, IDs or amounts differ?

Allowed labels (copy exactly):
- Same campaign/template
- Different templates
- Unsure

Use `Same campaign/template` for minor wording, greetings, punctuation or masked-value changes when the core offer/action and structure remain the same. Use `Different templates` when the central purpose, offer, requested action, or message structure changes. Use `Unsure` only when masking or insufficient context prevents a defensible decision. Annotators must work independently.
