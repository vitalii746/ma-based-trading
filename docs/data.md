# Historical data

The top-50 study uses point-in-time FT Global 500 market-cap rankings and daily OHLCV price histories obtained through Yahoo Finance via the yfinance library. Training and validation use separate historical universes, rather than today's constituents.

| Phase | Snapshot date | Simulation period |
|---|---|---|
| Training | 31 March 2005 | 31 March 2005–30 March 2015 |
| Validation | 31 March 2015 | 31 March 2015–17 July 2026 |

The training period includes the Great Recession. The universe membership used for each phase is listed below; the labels are research identifiers and may require mapping to the data provider's ticker format.

**Training:** GE.US, XOM.US, MSFT.US, C.US, BP.UK, WMT.US, JNJ.US, PFE.US, BAC.US, HSBC.UK, VOD.UK, IBM.US, INTC.US, AIG.US, MO.US, TM.JP, GSK.UK, BRK.B.US, PG.US, 2010.SA, NVS.CH, CTVA.US, JPM.US, CSCO.US, NESN.CH, E.IT, WFC.US, KO.US, VZ.US, UBS.CH, DELL.US, PEP.US, TEF.ES, HD.US, DTE.DE, T.US, SBC.US, COP.US, CMCSA.US, AMGN.US, 005930.KS, ABT.US, NOK.FI, MRK.US, SIE.DE, MMM.US, BCS.UK, NWS.US, AZN.UK, ORCL.US

**Validation:** AAPL.US, XOM.US, BRK.B.US, GOOG.US, MSFT.US, 0857.HK, WFC.US, JNJ.US, NVS.CH, 0941.HK, WMT.US, GE.US, NESN.CH, TM.JP, JPM.US, PG.US, 005930.KS, PFE.US, 601939.SS, VZ.US, CVX.US, 601288.SS, ORCL.US, META.US, DIS.US, TCEHY.HK, KO.US, ACN.US, T.US, HSBC.UK, MRK.US, BAC.US, IBM.US, 601628.SS, C.US, HD.US, INTC.US, GILD.US, CMCSA.US, PEP.US, CSCO.US, SNY.FR, V.US, VOW3.DE, BAYN.DE, AMGN.US, 2330.TW, UL.NL, BP.UK, CVS.US

The dataset reader expects a snapshot directory containing `historical_reference_universe.csv` and a `daily_stock_history_*/raw/` directory with one OHLCV CSV per security. The universe CSV must include `symbol` and `snapshot_date`; `market_cap_rank` controls ordering when present. See the [data ingestion guide](../projects/trend_regime_detection/docs/daily_data_ingestion.md) and [reproduction guide](historical-reproduction.md). Daily and weekly bars are derived from the supplied data.

The source datasets are not distributed. Revised price histories, corporate actions, unavailable or delisted instruments and historical ticker mapping can affect results. Exact replication requires matching historical inputs. Obtain permission before downloading or redistributing third-party data.

The framework also supports hourly OHLCV data for configurable simulations; these are not the inputs used for the published top-50 results.
