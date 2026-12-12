# Token Usage and Cost Analysis

- **Requests dataset:** `marketing_requests.csv`
- **Requests processed:** 500
- **Wall-clock duration:** 8.31s

## Per-Model Breakdown

| Provider | Model | Role | Model Calls | Input Tokens | Output Tokens | Total Tokens | Pricing ($/1M in / out) | Estimated Cost (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Groq | `openai/gpt-oss-120b` | Structured Decision Reasoning | 107 | 117,855 | 44,038 | 161,893 | $0.150 / $0.600 | $0.044101 |
| Groq | `openai/gpt-oss-20b` | Structured Decision Reasoning | 105 | 111,913 | 38,252 | 150,165 | $0.075 / $0.300 | $0.019869 |
| Groq | `qwen/qwen3.8-27b` | Multimodal Creative Inspection | 2 | 1,811 | 356 | 2,167 | $0.800 / $4.000 | $0.002873 |

## Overall Totals & Per-Request Averages

- **Total model calls:** 214
- **Total input tokens:** 231,579
- **Total output tokens:** 82,646
- **Total tokens:** 314,225
- **Average tokens per request:** 628.45
- **Estimated total cost:** $0.066843
- **Estimated cost per request:** $0.000134
