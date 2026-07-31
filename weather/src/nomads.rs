use chrono::NaiveDate;
use std::collections::HashMap;

/// NOMADS HRRR run data for a (city, target_date) pair.
#[derive(Debug, Clone)]
pub struct NomadsData {
    pub center: f64,   // latest run prediction (d-1 18z)
    pub sigma: f64,    // std_dev of all available runs, floored at 0.5
    pub n_runs: usize, // how many independent runs
}

/// Read hrrr_runs.csv and compute center + sigma per (city, target_date).
/// Returns map from (city_slug, target_date) -> NomadsData.
pub fn load_nomads_data(csv_path: &str) -> HashMap<(String, NaiveDate), NomadsData> {
    let mut result = HashMap::new();

    let contents = match std::fs::read_to_string(csv_path) {
        Ok(c) => c,
        Err(_) => return result,
    };

    // Group predictions by (city, target_date)
    // CSV: logged_at,run_date,run_hour,city,station,target_date,daily_max_f
    let mut predictions: HashMap<(String, NaiveDate), Vec<(String, u32, f64)>> = HashMap::new();

    for line in contents.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() < 7 {
            continue;
        }

        let city = fields[3].to_string();
        let target_str = fields[5];
        let temp_f: f64 = match fields[6].parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let run_date = fields[1].to_string();
        let run_hour: u32 = match fields[2].parse() {
            Ok(v) => v,
            Err(_) => continue,
        };

        let target_date = match NaiveDate::parse_from_str(target_str, "%Y-%m-%d") {
            Ok(d) => d,
            Err(_) => continue,
        };

        let key = (city, target_date);
        predictions
            .entry(key)
            .or_default()
            .push((run_date, run_hour, temp_f));
    }

    for ((city, target), runs) in &predictions {
        if runs.is_empty() {
            continue;
        }

        let values: Vec<f64> = runs.iter().map(|(_, _, v)| *v).collect();
        let n = values.len();

        // Center = latest run (highest run_date + run_hour)
        let latest = runs
            .iter()
            .max_by(|a, b| (&a.0, a.1).cmp(&(&b.0, b.1)))
            .unwrap();
        let center = latest.2;

        // Sigma = std_dev of all runs, floored at 0.5
        let sigma = if n >= 2 {
            let mean = values.iter().sum::<f64>() / n as f64;
            let variance =
                values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
            variance.sqrt().max(0.5)
        } else {
            2.0 // conservative default for single run
        };

        result.insert(
            (city.clone(), *target),
            NomadsData {
                center,
                sigma,
                n_runs: n,
            },
        );
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Write a temp CSV and call load_nomads_data, returning the result map.
    fn load_from_csv_content(content: &str) -> HashMap<(String, NaiveDate), NomadsData> {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("nomads_test_{}.csv", std::process::id()));
        let path_str = path.to_str().unwrap().to_string();
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(content.as_bytes()).unwrap();
        }
        let result = load_nomads_data(&path_str);
        let _ = std::fs::remove_file(&path);
        result
    }

    #[test]
    fn nomads_center_is_latest_run() {
        // 5 runs for miami on 2026-03-31, latest is run_date=2026-03-30 hour=18
        let csv = "\
logged_at,run_date,run_hour,city,station,target_date,daily_max_f
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-03-31,82.0
2026-03-30T06:00:00,2026-03-29,12,miami,KMIA,2026-03-31,83.0
2026-03-30T12:00:00,2026-03-29,18,miami,KMIA,2026-03-31,84.0
2026-03-30T18:00:00,2026-03-30,6,miami,KMIA,2026-03-31,81.5
2026-03-30T21:00:00,2026-03-30,18,miami,KMIA,2026-03-31,85.0";

        let data = load_from_csv_content(csv);
        let key = ("miami".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap());
        let nd = data.get(&key).expect("should have miami data");

        // Center should be the latest run (2026-03-30 18z) = 85.0
        assert!((nd.center - 85.0).abs() < 0.01,
            "center should be 85.0 (latest run), got {}", nd.center);
        assert_eq!(nd.n_runs, 5);
    }

    #[test]
    fn nomads_sigma_computed_correctly() {
        // 5 runs with known values: 82, 83, 84, 81.5, 85
        // mean = (82+83+84+81.5+85)/5 = 83.1
        // sample variance = sum((x-mean)^2)/(n-1) = (1.21+0.01+0.81+2.56+3.61)/4 = 2.05
        // sigma = sqrt(2.05) ≈ 1.432
        let csv = "\
logged_at,run_date,run_hour,city,station,target_date,daily_max_f
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-03-31,82.0
2026-03-30T06:00:00,2026-03-29,12,miami,KMIA,2026-03-31,83.0
2026-03-30T12:00:00,2026-03-29,18,miami,KMIA,2026-03-31,84.0
2026-03-30T18:00:00,2026-03-30,6,miami,KMIA,2026-03-31,81.5
2026-03-30T21:00:00,2026-03-30,18,miami,KMIA,2026-03-31,85.0";

        let data = load_from_csv_content(csv);
        let key = ("miami".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap());
        let nd = data.get(&key).unwrap();

        // Expected sigma ≈ 1.43
        assert!(nd.sigma > 1.3 && nd.sigma < 1.6,
            "sigma should be ~1.43, got {:.3}", nd.sigma);
    }

    #[test]
    fn nomads_sigma_floored_at_half() {
        // Two runs that are very close: sigma would be tiny without floor
        let csv = "\
logged_at,run_date,run_hour,city,station,target_date,daily_max_f
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-03-31,82.0
2026-03-30T06:00:00,2026-03-29,12,miami,KMIA,2026-03-31,82.1";

        let data = load_from_csv_content(csv);
        let key = ("miami".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap());
        let nd = data.get(&key).unwrap();

        // Raw std_dev would be ~0.07, but floored at 0.5
        assert!((nd.sigma - 0.5).abs() < 0.01,
            "sigma should be floored at 0.5, got {}", nd.sigma);
    }

    #[test]
    fn nomads_single_run_default_sigma() {
        // Single run → default sigma = 2.0
        let csv = "\
logged_at,run_date,run_hour,city,station,target_date,daily_max_f
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-03-31,82.0";

        let data = load_from_csv_content(csv);
        let key = ("miami".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap());
        let nd = data.get(&key).unwrap();

        assert!((nd.sigma - 2.0).abs() < 0.01,
            "single run should use default sigma=2.0, got {}", nd.sigma);
        assert_eq!(nd.n_runs, 1);
    }

    #[test]
    fn nomads_multiple_cities_and_dates() {
        let csv = "\
logged_at,run_date,run_hour,city,station,target_date,daily_max_f
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-03-31,82.0
2026-03-30T06:00:00,2026-03-29,12,miami,KMIA,2026-03-31,83.0
2026-03-30T00:00:00,2026-03-29,6,chicago,KORD,2026-03-31,45.0
2026-03-30T06:00:00,2026-03-29,12,chicago,KORD,2026-03-31,47.0
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-04-01,84.0
2026-03-30T06:00:00,2026-03-29,12,miami,KMIA,2026-04-01,86.0";

        let data = load_from_csv_content(csv);

        // Should have 3 entries: miami/3-31, chicago/3-31, miami/4-01
        assert_eq!(data.len(), 3, "should have 3 city-date pairs");

        let miami_31 = data.get(&("miami".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap()));
        let chicago_31 = data.get(&("chicago".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap()));
        let miami_01 = data.get(&("miami".to_string(), NaiveDate::from_ymd_opt(2026, 4, 1).unwrap()));

        assert!(miami_31.is_some(), "should have miami 3/31");
        assert!(chicago_31.is_some(), "should have chicago 3/31");
        assert!(miami_01.is_some(), "should have miami 4/01");

        // Chicago center should be 47.0 (latest run = 12z)
        assert!((chicago_31.unwrap().center - 47.0).abs() < 0.01);
    }

    #[test]
    fn nomads_empty_csv_returns_empty() {
        let csv = "logged_at,run_date,run_hour,city,station,target_date,daily_max_f\n";
        let data = load_from_csv_content(csv);
        assert!(data.is_empty(), "empty CSV should return empty map");
    }

    #[test]
    fn nomads_missing_file_returns_empty() {
        let data = load_nomads_data("/nonexistent/path/hrrr_runs.csv");
        assert!(data.is_empty(), "missing file should return empty map");
    }

    #[test]
    fn nomads_malformed_rows_skipped() {
        // Mix of valid and malformed rows
        let csv = "\
logged_at,run_date,run_hour,city,station,target_date,daily_max_f
2026-03-30T00:00:00,2026-03-29,6,miami,KMIA,2026-03-31,82.0
bad_row_too_short,only,three
2026-03-30T06:00:00,2026-03-29,12,miami,KMIA,2026-03-31,not_a_number
2026-03-30T12:00:00,2026-03-29,18,miami,KMIA,2026-03-31,84.0";

        let data = load_from_csv_content(csv);
        let key = ("miami".to_string(), NaiveDate::from_ymd_opt(2026, 3, 31).unwrap());
        let nd = data.get(&key).unwrap();

        // Only 2 valid rows: 82.0 and 84.0
        assert_eq!(nd.n_runs, 2, "should only count valid rows");
        assert!((nd.center - 84.0).abs() < 0.01, "center should be 84.0 (latest valid run)");
    }
}
