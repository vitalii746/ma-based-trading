import sys
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trend_regime_detection.resample import resample_intraday


class ResampleTests(unittest.TestCase):
    def test_resample_intraday_to_two_hours(self) -> None:
        frame = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    [
                        "2024-01-02 16:00:00",
                        "2024-01-02 17:00:00",
                        "2024-01-02 18:00:00",
                        "2024-01-02 19:00:00",
                    ]
                ),
                "open": [10.0, 11.0, 12.0, 13.0],
                "high": [11.0, 12.0, 13.0, 14.0],
                "low": [9.0, 10.0, 11.0, 12.0],
                "close": [10.5, 11.5, 12.5, 13.5],
                "volume": [100, 200, 300, 400],
                "symbol": ["AAA.US"] * 4,
            }
        )

        result = resample_intraday(frame, hours=2)

        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[0]["open"], 10.0)
        self.assertEqual(result.iloc[0]["close"], 11.5)
        self.assertEqual(result.iloc[0]["volume"], 300)


if __name__ == "__main__":
    unittest.main()
