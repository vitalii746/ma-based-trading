# Point-in-time universe selection

Select securities using market-cap rankings at the start of each historical simulation period. Do not rank historical constituents using today's market capitalization. Use separate snapshot memberships for training and validation.

Save ranking, symbol and data-source mapping information alongside the downloaded data. If a ranking proxy is used, disclose it. Missing or delisted instruments and uncertain historical mappings can affect the usable universe.

The published study uses 50 securities per snapshot, dated 31 March 2005 and 31 March 2015. See [Data](../../../docs/data.md) for the memberships. The configurable universe ingestion runners accept historical rankings and retrieve daily prices through yfinance; newly retrieved inputs may differ from the snapshots used in the published results.
