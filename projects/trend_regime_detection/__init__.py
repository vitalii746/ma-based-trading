from pathlib import Path

package_dir = Path(__file__).resolve().parent / "src" / "trend_regime_detection"
__path__.append(str(package_dir))
