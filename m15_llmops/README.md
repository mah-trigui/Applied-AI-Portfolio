# LLM observability and Model Context Protocol

`streamlit run m15_llmops/dashboard.py` summarizes local call metadata.
The historical screenshot records 216 successful calls, median 7.6 s and
p95 34.59 s. Cost is an illustrative token-price calculation, not a bill.
Cache hits return before logging, and failures are not counted. No raw
logs are shipped. A fresh dashboard is empty until a model call succeeds.

Run `python -m m5_forecast_copilot.src.make_history` followed by
`python -m m15_llmops.mcp_client_demo`. A local stdio client initializes
the MCP server, discovers four tools and calls two of them. See the
[transcript](results/mcp_handshake.txt). No provider key is needed.

The GitHub Actions workflow runs offline tests and checks the local MCP
demo. It does not deploy a service or re-evaluate a hosted model.
