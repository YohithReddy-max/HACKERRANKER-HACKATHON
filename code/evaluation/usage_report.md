# Token Usage and Cost Analysis

Generated: `2026-12-13T08:39:19.689619+00:00`

## Overall Totals

- **Requests in run:** 500
- **Total model calls:** 1466
- **Total input tokens:** 11,254,707
- **Total output tokens:** 634,225
- **Total cached tokens:** 3,079,061
- **Total tokens:** 11,888,932
- **Average tokens per request:** 23,777.86
- **Estimated total cost (USD):** $5.494132
- **Estimated cost per request (USD):** $0.010988

## Breakdown by Provider & Model

| Provider | Model | Model Calls | Input Tokens | Output Tokens | Cached Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemini | `gemini-3-flash-preview` | 16 | 79,372 | 5,598 | 14,220 | 84,970 | $0.056480 |
| gemini | `gemini-3.1-flash-lite` | 204 | 400,842 | 55,890 | 17,289 | 456,732 | $0.277711 |
| gemini | `gemini-3.1-flash-lite-preview` | 601 | 5,270,491 | 224,641 | 1,439,926 | 5,495,132 | $2.419153 |
| gemini | `gemini-3.5-flash-lite` | 622 | 5,362,133 | 329,734 | 1,601,899 | 5,691,867 | $2.432975 |
| gemini | `gemini-4-hydrogen` | 16 | 103,965 | 17,295 | 5,727 | 121,260 | $0.285660 |
| gemini | `gemini-flash-latest` | 7 | 37,904 | 1,067 | 0 | 38,971 | $0.022153 |

## Breakdown by Role

| Role | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| agent | 1147 | 10,091,678 | 485,237 | 10,576,915 | $4.717569 |
| evaluator | 100 | 738,804 | 86,121 | 824,925 | $0.436944 |
| media_vlm | 219 | 424,225 | 62,867 | 487,092 | $0.339620 |

## Pricing Notes

Costs are computed from `code/config.py` `MODEL_PRICING_USD_PER_1M` using exact API token usage metadata returned by the provider SDK for every agent, VLM creative inspection, and evaluator call.
