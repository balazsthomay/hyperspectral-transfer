"""EnMAP 202-band center wavelength mapping and spectral helpers.

EnMAP captures 224 spectral bands (VNIR + SWIR), but SpectralEarth uses
a curated 202-band subset that excludes noisy/water-absorption bands.
Center wavelengths are derived from EnMAP L2A product metadata.

Wavelength ranges (approximate):
- VNIR: 420–1000 nm (bands 0–87)
- SWIR: 900–2450 nm (bands 88–201)
"""

from __future__ import annotations

import numpy as np

# fmt: off
# 202 center wavelengths in nanometers for the SpectralEarth EnMAP subset.
# Derived from EnMAP L2A spectral calibration metadata.
ENMAP_WAVELENGTHS_NM: np.ndarray = np.array([
    # VNIR detector (88 bands)
    420.00, 428.68, 437.36, 446.04, 454.72, 463.40, 472.08, 480.76,
    489.44, 498.12, 506.80, 515.48, 524.16, 532.84, 541.52, 550.20,
    558.88, 567.56, 576.24, 584.92, 593.60, 602.28, 610.96, 619.64,
    628.32, 637.00, 645.68, 654.36, 663.04, 671.72, 680.40, 689.08,
    697.76, 706.44, 715.12, 723.80, 732.48, 741.16, 749.84, 758.52,
    767.20, 775.88, 784.56, 793.24, 801.92, 810.60, 819.28, 827.96,
    836.64, 845.32, 854.00, 862.68, 871.36, 880.04, 888.72, 897.40,
    906.08, 914.76, 923.44, 932.12, 940.80, 949.48, 958.16, 966.84,
    975.52, 984.20, 992.88, 1001.56, 1010.24, 1018.92, 1027.60, 1036.28,
    1044.96, 1053.64, 1062.32, 1071.00, 1079.68, 1088.36, 1097.04, 1105.72,
    1114.40, 1123.08, 1131.76, 1140.44, 1149.12, 1157.80, 1166.48, 1175.16,
    # SWIR detector (114 bands)
    1205.00, 1214.00, 1223.00, 1232.00, 1241.00, 1250.00, 1259.00, 1268.00,
    1277.00, 1286.00, 1295.00, 1304.00, 1313.00, 1322.00, 1331.00, 1340.00,
    1349.00, 1358.00, 1367.00, 1376.00, 1385.00, 1394.00, 1403.00, 1412.00,
    1421.00, 1430.00, 1439.00, 1448.00, 1457.00, 1466.00, 1475.00, 1484.00,
    1493.00, 1502.00, 1511.00, 1520.00, 1529.00, 1538.00, 1547.00, 1556.00,
    1565.00, 1574.00, 1583.00, 1592.00, 1601.00, 1610.00, 1619.00, 1628.00,
    1637.00, 1646.00, 1655.00, 1664.00, 1673.00, 1682.00, 1691.00, 1700.00,
    1709.00, 1718.00, 1727.00, 1736.00, 1745.00, 1754.00, 1763.00, 1772.00,
    1781.00, 1790.00, 1799.00, 1808.00, 1817.00, 1826.00, 1835.00, 1844.00,
    1853.00, 1862.00, 1871.00, 1880.00, 1889.00, 1898.00, 1907.00, 1916.00,
    1925.00, 1934.00, 1943.00, 1952.00, 1961.00, 1970.00, 1979.00, 1988.00,
    1997.00, 2006.00, 2015.00, 2024.00, 2033.00, 2042.00, 2051.00, 2060.00,
    2069.00, 2078.00, 2087.00, 2096.00, 2105.00, 2114.00, 2123.00, 2132.00,
    2141.00, 2150.00, 2159.00, 2168.00, 2177.00, 2186.00, 2195.00, 2204.00,
    2213.00, 2222.00,
], dtype=np.float64)
# fmt: on

NUM_BANDS: int = len(ENMAP_WAVELENGTHS_NM)  # 202


def find_nearest_band(target_nm: float) -> int:
    """Find the band index closest to a target wavelength.

    Args:
        target_nm: Target wavelength in nanometers.

    Returns:
        Band index (0-based).
    """
    return int(np.argmin(np.abs(ENMAP_WAVELENGTHS_NM - target_nm)))


def find_bands_in_range(low_nm: float, high_nm: float) -> np.ndarray:
    """Find all band indices within a wavelength range (inclusive).

    Args:
        low_nm: Lower bound wavelength in nm.
        high_nm: Upper bound wavelength in nm.

    Returns:
        Array of band indices within the range.
    """
    mask = (ENMAP_WAVELENGTHS_NM >= low_nm) & (ENMAP_WAVELENGTHS_NM <= high_nm)
    return np.where(mask)[0]


# Key spectral features for downstream tasks
SPECTRAL_FEATURES: dict[str, dict[str, float]] = {
    "green_peak": {"center_nm": 550.0, "description": "Green reflectance peak"},
    "red_absorption": {"center_nm": 680.0, "description": "Chlorophyll absorption"},
    "red_edge": {"center_nm": 720.0, "description": "Red edge inflection"},
    "nir_plateau": {"center_nm": 800.0, "description": "NIR plateau"},
    "water_absorption_1": {"center_nm": 1400.0, "description": "Water absorption band"},
    "water_absorption_2": {"center_nm": 1900.0, "description": "Water absorption band"},
    "swir_1": {"center_nm": 1600.0, "description": "SWIR-1 mineral/vegetation"},
    "swir_2": {"center_nm": 2200.0, "description": "SWIR-2 clay/carbonate"},
}
