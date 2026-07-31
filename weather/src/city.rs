#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempUnit {
    Fahrenheit,
    Celsius,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForecastModel {
    Gfs,
    Ecmwf,
}

#[derive(Debug, Clone)]
pub struct CityConfig {
    pub slug_name: &'static str,
    pub latitude: f64,
    pub longitude: f64,
    pub temp_unit: TempUnit,
    pub display_name: &'static str,
    /// ICAO station code used by wunderground for resolution
    pub station: &'static str,
    /// Best forecast model (statistically validated, see docs/FORECAST_ACCURACY.md)
    pub model: ForecastModel,
    /// Bias correction: actual = model + bias (positive = model underestimates high)
    pub bias: f64,
    /// Ensemble spread inflation factor for calibration.
    pub spread_inflation: f64,
    /// Whether to use HRRR deterministic forecast (US CONUS cities).
    /// When true, fetches gfs_seamless and uses empirical sigma from forecast history.
    /// When false, uses ensemble mean + spread_inflation.
    pub use_hrrr: bool,
}

pub const CITIES: &[CityConfig] = &[
    // US cities — use_hrrr=true for CONUS coverage via gfs_seamless
    CityConfig { slug_name: "nyc", latitude: 40.7772, longitude: -73.8726, temp_unit: TempUnit::Fahrenheit, display_name: "NYC", station: "KLGA", model: ForecastModel::Gfs, bias: 1.3, spread_inflation: 1.4, use_hrrr: true },
    CityConfig { slug_name: "atlanta", latitude: 33.6407, longitude: -84.4277, temp_unit: TempUnit::Fahrenheit, display_name: "Atlanta", station: "KATL", model: ForecastModel::Gfs, bias: 1.3, spread_inflation: 1.4, use_hrrr: true },
    CityConfig { slug_name: "chicago", latitude: 41.9742, longitude: -87.9073, temp_unit: TempUnit::Fahrenheit, display_name: "Chicago", station: "KORD", model: ForecastModel::Gfs, bias: 1.0, spread_inflation: 1.4, use_hrrr: true },
    CityConfig { slug_name: "dallas", latitude: 32.8471, longitude: -96.8518, temp_unit: TempUnit::Fahrenheit, display_name: "Dallas", station: "KDAL", model: ForecastModel::Gfs, bias: 1.4, spread_inflation: 1.4, use_hrrr: true },
    CityConfig { slug_name: "miami", latitude: 25.7959, longitude: -80.2870, temp_unit: TempUnit::Fahrenheit, display_name: "Miami", station: "KMIA", model: ForecastModel::Gfs, bias: 1.6, spread_inflation: 1.4, use_hrrr: true },
    CityConfig { slug_name: "seattle", latitude: 47.4502, longitude: -122.3088, temp_unit: TempUnit::Fahrenheit, display_name: "Seattle", station: "KSEA", model: ForecastModel::Ecmwf, bias: 1.2, spread_inflation: 1.25, use_hrrr: true },
    // Europe
    CityConfig { slug_name: "london", latitude: 51.5053, longitude: 0.0553, temp_unit: TempUnit::Celsius, display_name: "London", station: "EGLC", model: ForecastModel::Ecmwf, bias: 0.0, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "paris", latitude: 49.0097, longitude: 2.5479, temp_unit: TempUnit::Celsius, display_name: "Paris", station: "LFPG", model: ForecastModel::Ecmwf, bias: 0.8, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "munich", latitude: 48.3538, longitude: 11.7861, temp_unit: TempUnit::Celsius, display_name: "Munich", station: "EDDM", model: ForecastModel::Ecmwf, bias: 0.6, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "ankara", latitude: 40.1281, longitude: 32.9951, temp_unit: TempUnit::Celsius, display_name: "Ankara", station: "LTAC", model: ForecastModel::Ecmwf, bias: 0.5, spread_inflation: 1.25, use_hrrr: false },
    // Asia
    CityConfig { slug_name: "tokyo", latitude: 35.5533, longitude: 139.7811, temp_unit: TempUnit::Celsius, display_name: "Tokyo", station: "RJTT", model: ForecastModel::Ecmwf, bias: 0.4, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "shanghai", latitude: 31.1443, longitude: 121.8083, temp_unit: TempUnit::Celsius, display_name: "Shanghai", station: "ZSPD", model: ForecastModel::Ecmwf, bias: 0.4, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "seoul", latitude: 37.4602, longitude: 126.4407, temp_unit: TempUnit::Celsius, display_name: "Seoul", station: "RKSI", model: ForecastModel::Ecmwf, bias: 0.8, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "singapore", latitude: 1.3592, longitude: 103.9894, temp_unit: TempUnit::Celsius, display_name: "Singapore", station: "WSSS", model: ForecastModel::Gfs, bias: 0.6, spread_inflation: 1.4, use_hrrr: false },
    CityConfig { slug_name: "lucknow", latitude: 26.7606, longitude: 80.8893, temp_unit: TempUnit::Celsius, display_name: "Lucknow", station: "VILK", model: ForecastModel::Ecmwf, bias: -0.5, spread_inflation: 1.25, use_hrrr: false },
    CityConfig { slug_name: "tel-aviv", latitude: 32.0114, longitude: 34.8867, temp_unit: TempUnit::Celsius, display_name: "Tel Aviv", station: "LLBG", model: ForecastModel::Ecmwf, bias: 0.5, spread_inflation: 1.25, use_hrrr: false },
    // Americas non-US
    CityConfig { slug_name: "toronto", latitude: 43.6772, longitude: -79.6306, temp_unit: TempUnit::Celsius, display_name: "Toronto", station: "CYYZ", model: ForecastModel::Gfs, bias: -0.3, spread_inflation: 1.4, use_hrrr: false },
    CityConfig { slug_name: "buenos-aires", latitude: -34.8222, longitude: -58.5358, temp_unit: TempUnit::Celsius, display_name: "Buenos Aires", station: "SAEZ", model: ForecastModel::Gfs, bias: 0.4, spread_inflation: 1.4, use_hrrr: false },
    CityConfig { slug_name: "sao-paulo", latitude: -23.4356, longitude: -46.4731, temp_unit: TempUnit::Celsius, display_name: "São Paulo", station: "SBGR", model: ForecastModel::Ecmwf, bias: 0.5, spread_inflation: 1.25, use_hrrr: false },
    // Oceania
    CityConfig { slug_name: "wellington", latitude: -41.3272, longitude: 174.8050, temp_unit: TempUnit::Celsius, display_name: "Wellington", station: "NZWN", model: ForecastModel::Ecmwf, bias: 0.0, spread_inflation: 1.25, use_hrrr: false },
];


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nyc_uses_laguardia() {
        let c = CITIES.iter().find(|c| c.slug_name == "nyc").unwrap();
        assert_eq!(c.station, "KLGA");
        assert_eq!(c.model, ForecastModel::Gfs);
    }

    #[test]
    fn shanghai_uses_pudong() {
        let c = CITIES.iter().find(|c| c.slug_name == "shanghai").unwrap();
        assert_eq!(c.station, "ZSPD");
        assert!((c.longitude - 121.8083).abs() < 0.01);
    }

    #[test]
    fn all_cities_have_stations() {
        for c in CITIES {
            assert!(!c.station.is_empty(), "{} has no station", c.slug_name);
        }
    }
}
